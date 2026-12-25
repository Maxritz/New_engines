#include "engine/qwen35_model.h"
#include "engine/memory_preflight.h"
#include "engine/gguf.h"
#include "engine/ops.h"
#include "engine/qwen35_mixer.h"
#include "engine/tensor.h"
#include "engine/thread_pool.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <unordered_map>
#include <utility>

namespace engine::cpu {
namespace {
const gguf::Metadata* meta(const gguf::Model& m,const std::string& name){for(const auto& x:m.metadata)if(x.key==name)return &x;return nullptr;}
std::size_t number(const gguf::Model& m,const std::string& name,std::size_t def=0){auto* p=meta(m,name);if(!p)return def;if(p->type!=4)throw std::runtime_error("expected uint32: "+name);return std::get<std::uint64_t>(p->typed_value);}
float real(const gguf::Model& m,const std::string& name,float def=0){auto* p=meta(m,name);if(!p)return def;if(p->type!=6)throw std::runtime_error("expected float32: "+name);return std::get<float>(p->typed_value);}
std::size_t mul(std::size_t a,std::size_t b){if(b&&a>std::numeric_limits<std::size_t>::max()/b)throw std::overflow_error("Qwen35 dimension overflow");return a*b;}
float sigmoid(float x){if(x>=0)return 1.f/(1.f+std::exp(-x));float e=std::exp(x);return e/(1.f+e);}
struct Layer {
    std::vector<float> anorm,fnorm,qn,kn;
    std::unique_ptr<Matrix> q,k,v,o,gate,up,down;
    std::unique_ptr<Qwen35LinearMixer> mixer;
    KVCache cache;
    Layer(std::size_t kv,std::size_t ctx):cache(kv,ctx){}
};
}
struct Qwen35Model::Impl {
    bool q8_activations=true;
    std::size_t width=0,hidden=0,heads=0,kvheads=0,dim=0,rdim=0,qwidth=0,kvwidth=0,context=0,vocab=0,pos=0;
    float eps=0,base=0;
    std::unique_ptr<Matrix> embedding,output;
    std::vector<float> outnorm;
    std::vector<Layer> layers;
    MtpHeadInfo mtp_info;
    std::size_t prism_block=0;bool prism_inverse_embedding=false;
    std::unordered_map<std::size_t,std::vector<std::int32_t>> prism_signs;
    std::unordered_set<std::string> prism_names,prism_seen;
    std::unordered_set<const Matrix*> prism_matrices;
    const std::vector<std::int32_t>& signs(std::size_t width) const {static const std::vector<std::int32_t> empty;if(prism_signs.empty())return empty;auto it=prism_signs.find(width);if(it==prism_signs.end())throw std::runtime_error("missing Prism sign width");return it->second;}
    void rotate(std::vector<float>& data,bool inverse) const {const auto& s=signs(data.size());if(!prism_hadamard(data.data(),data.size(),prism_block,s.empty()?nullptr:s.data(),inverse))throw std::runtime_error("invalid Prism transform");}
    std::shared_ptr<const int> identity=std::make_shared<const int>(0);
    std::unique_ptr<ThreadPool> pool;
    std::size_t thread_count=1;
    TensorObserver observer=nullptr;void* observer_user=nullptr;
    void observe(const char* name,std::size_t layer,const std::vector<float>& v){if(observer)observer(observer_user,name,layer,v.data(),v.size());}
    Impl(const std::string& path,std::size_t ctx,std::uint64_t limit,bool q8a):q8_activations(q8a){
        preflight_load(path, limit);
        gguf::TensorFile file(path);const auto& m=file.model();auto* arch=meta(m,"general.architecture");
        if(!arch||arch->type!=8||arch->value!="qwen35")throw std::runtime_error("expected dense qwen35 architecture");
        if(auto* version=meta(m,"prism.hadamard.version")){
            if(version->type!=4)throw std::runtime_error("invalid Prism version");auto ver=number(m,"prism.hadamard.version");if(ver!=1&&ver!=2)throw std::runtime_error("unsupported Prism version");
            const auto* tied=meta(m,"prism.hadamard.tied_output");if(tied&&tied->type!=7)throw std::runtime_error("invalid Prism tied output type");bool is_tied=tied&&std::get<bool>(tied->typed_value);if((ver==2)!=is_tied)throw std::runtime_error("invalid Prism tied output");
            auto text=[&](const char* key){auto* v=meta(m,key);if(!v||v->type!=8)throw std::runtime_error(std::string("missing Prism field: ")+key);return v->value;};
            prism_block=number(m,"prism.hadamard.block_size");if(!prism_block||(prism_block&(prism_block-1))||text("prism.hadamard.transform")!="normalized-sylvester-walsh-hadamard"||text("prism.hadamard.axis")!="input-last-dimension")throw std::runtime_error("unsupported Prism transform");
            auto mode=text("prism.hadamard.sign_mode");if(mode!="explicit"&&mode!="identity")throw std::runtime_error("unsupported Prism sign mode");
            if(mode=="explicit"){auto widths=gguf::read_int32_array(path,"prism.hadamard.sign_widths",1024);auto values=gguf::read_int32_array(path,"prism.hadamard.sign_values",10000000);std::size_t off=0;if(widths.empty())throw std::runtime_error("empty Prism signs");for(auto w:widths){if(w<=0||std::size_t(w)%prism_block||std::size_t(w)>values.size()-off||prism_signs.count(w))throw std::runtime_error("invalid Prism sign widths");auto& vec=prism_signs[w];vec.assign(values.begin()+off,values.begin()+off+w);for(auto v:vec)if(v!=1&&v!=-1)throw std::runtime_error("invalid Prism sign");off+=w;}if(off!=values.size())throw std::runtime_error("invalid Prism sign count");}
            auto names=gguf::read_string_array(path,"prism.hadamard.weight_names",100000,10000000);if(names.empty())throw std::runtime_error("empty Prism weights");
            const std::unordered_set<std::string> allowed={"attn_q.weight","attn_k.weight","attn_v.weight","attn_qkv.weight","attn_gate.weight","attn_output.weight","ffn_gate.weight","ffn_up.weight","ffn_down.weight","ssm_out.weight"};
            for(const auto& n:names){bool ok=n=="output.weight";if(n.rfind("blk.",0)==0){auto end=n.find('.',4);if(end!=std::string::npos&&end>4&&n.find_first_not_of("0123456789",4)==end)ok=allowed.count(n.substr(end+1));}if(!ok||!prism_names.insert(n).second)throw std::runtime_error("unsupported or duplicate Prism weight: "+n);}
            if(meta(m,"prism.hadamard.inverse_weight_names")){auto inverse=gguf::read_string_array(path,"prism.hadamard.inverse_weight_names",100000,10000000);for(const auto& n:inverse){if(n!="token_embd.weight"||prism_inverse_embedding)throw std::runtime_error("unsupported Prism inverse");prism_inverse_embedding=true;}}
            if(is_tied){for(const auto& t:m.tensors)if(t.name=="output.weight")throw std::runtime_error("Prism tied output has output.weight");if(!prism_inverse_embedding||prism_names.count("token_embd.weight"))throw std::runtime_error("invalid Prism tied embedding");prism_names.insert("token_embd.weight");}
            auto* grouped=meta(m,"prism.hadamard.gdn_v_grouped");if(grouped&&(grouped->type!=7||std::get<bool>(grouped->typed_value)))throw std::runtime_error("unsupported Prism grouped GDN ordering");
        }else for(const auto& item:m.metadata)if(item.key.rfind("prism.hadamard.",0)==0)throw std::runtime_error("incomplete Prism metadata");
        const std::string a="qwen35.";
        const std::unordered_set<std::string> supported_meta={"embedding_length","feed_forward_length","attention.head_count","attention.head_count_kv","attention.key_length","attention.value_length","attention.layer_norm_rms_epsilon","block_count","context_length","rope.dimension_count","rope.dimension_sections","rope.freq_base","full_attention_interval","nextn_predict_layers","ssm.state_size","ssm.group_count","ssm.time_step_rank","ssm.inner_size","ssm.conv_kernel"};
        for(const auto& item:m.metadata)if(item.key.rfind(a,0)==0&&!supported_meta.count(item.key.substr(a.size())))throw std::runtime_error("unsupported Qwen35 metadata: "+item.key);
        if(meta(m,a+"attention.recurrent_layers")||meta(m,a+"rope.scaling.type")||meta(m,a+"attention.scale"))throw std::runtime_error("unsupported qwen35 metadata variant");
        width=number(m,a+"embedding_length");hidden=number(m,a+"feed_forward_length");heads=number(m,a+"attention.head_count");kvheads=number(m,a+"attention.head_count_kv");dim=number(m,a+"attention.key_length");rdim=number(m,a+"rope.dimension_count",dim);auto total=number(m,a+"block_count"),mtp=number(m,a+"nextn_predict_layers"),train=number(m,a+"context_length"),interval=number(m,a+"full_attention_interval",4);
        auto sd=number(m,a+"ssm.state_size"),kh=number(m,a+"ssm.group_count"),vh=number(m,a+"ssm.time_step_rank"),kernel=number(m,a+"ssm.conv_kernel");
        eps=real(m,a+"attention.layer_norm_rms_epsilon");base=real(m,a+"rope.freq_base",10000.f);
        if(!width||!hidden||!heads||!kvheads||heads%kvheads||!dim||dim%2||!rdim||rdim%2||rdim>dim||number(m,a+"attention.value_length",dim)!=dim||!total||total>1024||mtp>=total||!interval||!ctx||ctx>train||!sd||!kh||!vh||vh%kh||!kernel||!(eps>0)||!std::isfinite(eps)||!(base>0)||!std::isfinite(base)||number(m,a+"ssm.inner_size")!=mul(sd,vh))throw std::runtime_error("invalid Qwen35 dimensions");
        if(kh>(std::numeric_limits<std::size_t>::max()-vh)/2)throw std::overflow_error("Qwen35 channel overflow");
        qwidth=mul(heads,dim);kvwidth=mul(kvheads,dim);context=ctx;const auto channels=mul(sd,2*kh+vh),val=mul(sd,vh);
        const gguf::Tensor* emb=nullptr;for(const auto& t:m.tensors)if(t.name=="token_embd.weight")emb=&t;
        if(!emb||emb->dimensions.size()!=2||emb->dimensions[0]!=width||!emb->dimensions[1]||emb->dimensions[1]>std::numeric_limits<std::int32_t>::max())throw std::runtime_error("invalid embedding");vocab=emb->dimensions[1];
        std::uint64_t bytes=0;std::unordered_set<std::string> used;
        auto read=[&](const std::string& name,const std::vector<std::uint64_t>& shape){const gguf::Tensor* t=nullptr;for(const auto& x:m.tensors)if(x.name==name){t=&x;break;}if(!t||t->dimensions!=shape||!t->byte_size)throw std::runtime_error("missing or invalid tensor: "+name);if(t->byte_size>limit-bytes)throw std::runtime_error("weight allocation limit exceeded");bytes+=t->byte_size;used.insert(name);return file.read(name,t->byte_size);};
        auto matrix=[&](const std::string& n,std::size_t c,std::size_t r){auto result=std::make_unique<Matrix>(read(n,{c,r}));if(prism_names.count(n)){if(c%prism_block)throw std::runtime_error("invalid Prism matrix width");(void)signs(c);prism_seen.insert(n);prism_matrices.insert(result.get());}return result;};
        auto mixer_matrix=[&](const std::string& n,std::size_t c,std::size_t r){auto ptr=matrix(n,c,r);prism_matrices.erase(ptr.get());return std::move(*ptr);};
        auto vec=[&](const std::string& n,std::size_t count){auto d=read(n,{count});if(d.descriptor.type!=0&&d.descriptor.type!=1)throw std::runtime_error("unsupported vector type: "+n);d.descriptor.dimensions.push_back(1);Matrix mat(std::move(d));std::vector<float> result(count);mat.row(0,result.data());return result;};
        embedding=matrix("token_embd.weight",width,vocab);outnorm=vec("output_norm.weight",width);for(const auto& t:m.tensors)if(t.name=="output.weight")output=matrix("output.weight",width,vocab);
        if(prism_inverse_embedding&&!prism_names.count("token_embd.weight")&&!output)throw std::runtime_error("Prism inverse embedding needs a separate or tied output");
        layers.reserve(total-mtp);
        for(std::size_t i=0;i<total-mtp;++i){auto n="blk."+std::to_string(i)+".";layers.emplace_back(kvwidth,context);auto& l=layers.back();l.anorm=vec(n+"attn_norm.weight",width);l.fnorm=vec(n+"post_attention_norm.weight",width);
            l.gate=matrix(n+"ffn_gate.weight",width,hidden);l.up=matrix(n+"ffn_up.weight",width,hidden);l.down=matrix(n+"ffn_down.weight",hidden,width);
            if((i+1)%interval){auto cm=read(n+"ssm_conv1d.weight",{kernel,channels});if(cm.descriptor.type!=0&&cm.descriptor.type!=1)throw std::runtime_error("unsupported convolution type");Matrix convmat(std::move(cm));std::vector<float> conv(mul(kernel,channels));for(std::size_t r=0;r<channels;++r)convmat.row(r,conv.data()+r*kernel);
                Qwen35LinearMixer::Weights w{mixer_matrix(n+"attn_qkv.weight",width,channels),mixer_matrix(n+"attn_gate.weight",width,val),mixer_matrix(n+"ssm_beta.weight",width,vh),mixer_matrix(n+"ssm_alpha.weight",width,vh),mixer_matrix(n+"ssm_out.weight",val,width),std::move(conv),vec(n+"ssm_dt.bias",vh),vec(n+"ssm_a",vh),vec(n+"ssm_norm.weight",sd)};
                l.mixer=std::make_unique<Qwen35LinearMixer>(width,sd,kh,vh,kernel,eps,std::move(w));l.mixer->set_ggml_q8_activations(q8_activations);
                if(prism_block)l.mixer->set_prism(prism_block,signs(width),signs(val),prism_names.count(n+"attn_qkv.weight"),prism_names.count(n+"attn_gate.weight"),prism_names.count(n+"ssm_beta.weight"),prism_names.count(n+"ssm_alpha.weight"),prism_names.count(n+"ssm_out.weight"));
            }else{l.q=matrix(n+"attn_q.weight",width,mul(2,qwidth));l.k=matrix(n+"attn_k.weight",width,kvwidth);l.v=matrix(n+"attn_v.weight",width,kvwidth);l.o=matrix(n+"attn_output.weight",qwidth,width);l.qn=vec(n+"attn_q_norm.weight",dim);l.kn=vec(n+"attn_k_norm.weight",dim);}
        }
        if(prism_names!=prism_seen)throw std::runtime_error("unsupported or missing Prism folded weight");
        if(prism_inverse_embedding){if(width%prism_block)throw std::runtime_error("invalid Prism embedding width");(void)signs(width);}
        // Record already-present nextn MTP blocks for reuse/inspection; reject unexpected trunk tensors.
        mtp_info.layer_count=mtp;
        mtp_info.first_layer_index=total-mtp;
        for(const auto& t:m.tensors)if(!used.count(t.name)){
            bool is_mtp=false;
            for(std::size_t i=total-mtp;i<total;++i)if(t.name.rfind("blk."+std::to_string(i)+".",0)==0){is_mtp=true;break;}
            if(!is_mtp)throw std::runtime_error("unsupported extra tensor: "+t.name);
            mtp_info.tensor_names.push_back(t.name);
            mtp_info.total_tensor_bytes+=t.byte_size;
        }
    }
    struct Transaction {
        Impl& model;std::size_t position;std::vector<HybridState::Snapshot> saved;bool committed=false;
        explicit Transaction(Impl& m):model(m),position(m.pos){for(auto& l:m.layers)if(l.mixer)saved.push_back(l.mixer->snapshot());}
        ~Transaction(){if(committed)return;std::size_t i=0;for(auto& l:model.layers){if(l.mixer)l.mixer->restore(std::move(saved[i++]));else l.cache.rewind(position);}model.pos=position;}
    };
    void project_batch_raw(const Matrix& m,const float* x,float* y,std::size_t count){
        const std::size_t rows=m.rows(),cols=m.cols();
        const bool use_q8=q8_activations && (m.type()==8 || m.type()==143) && cols%32==0;
        const bool use_pool=pool && pool->size()>1 && rows>=128;
        if(use_q8){
            auto packed=pack_ggml_cpu_q8_activations(x,count,cols);
            if(!use_pool){m.multiply_q8(packed.data(),y,count);return;}
            if(count==1){
                pool->run(rows,[&](std::size_t lo,std::size_t hi){m.multiply_q8_rows(packed.data(),y+lo,1,lo,hi-lo);});
                return;
            }
            pool->run(rows,[&](std::size_t lo,std::size_t hi){
                const std::size_t rc=hi-lo;std::vector<float> tmp(count*rc);
                m.multiply_q8_rows(packed.data(),tmp.data(),count,lo,rc);
                for(std::size_t t=0;t<count;++t)std::copy_n(tmp.data()+t*rc,rc,y+t*rows+lo);
            });
            return;
        }
        if(!use_pool){if(count==1)m.multiply(x,y);else m.multiply_batch(x,y,count);return;}
        if(count==1){
            pool->run(rows,[&](std::size_t lo,std::size_t hi){m.multiply_rows(x,y+lo,lo,hi-lo);});
            return;
        }
        pool->run(rows,[&](std::size_t lo,std::size_t hi){
            const std::size_t rc=hi-lo;std::vector<float> tmp(count*rc);
            m.multiply_batch_rows(x,tmp.data(),count,lo,rc);
            for(std::size_t t=0;t<count;++t)std::copy_n(tmp.data()+t*rc,rc,y+t*rows+lo);
        });
    }
    void project(const Matrix& m,const float* x,float* y){
        std::vector<float> transformed;if(prism_matrices.count(&m)){transformed.assign(x,x+m.cols());rotate(transformed,false);x=transformed.data();}
        project_batch_raw(m,x,y,1);
    }
    void project_batch(const Matrix& m,const float* x,float* y,std::size_t count,const float* pre_rotated=nullptr){
        if(prism_matrices.count(&m)){
            if(pre_rotated){project_batch_raw(m,pre_rotated,y,count);return;}
            std::vector<float> transformed(x,x+mul(count,m.cols()));
            for(std::size_t t=0;t<count;++t){auto& s=signs(m.cols());if(!prism_hadamard(transformed.data()+t*m.cols(),m.cols(),prism_block,s.empty()?nullptr:s.data(),false))throw std::runtime_error("invalid Prism transform");}
            project_batch_raw(m,transformed.data(),y,count);return;
        }
        project_batch_raw(m,x,y,count);
    }
    std::vector<float> prefill_batch(const std::vector<std::int32_t>& tokens){
        const std::size_t T=tokens.size();
        for(auto tok:tokens)if(tok<0||std::size_t(tok)>=vocab)throw std::out_of_range("token out of range");
        std::vector<float> X(mul(T,width)),N(mul(T,width)),Nrot,projected(mul(T,width)),
                           qfull(mul(T,2*qwidth)),q(qwidth),k(mul(T,kvwidth)),v(mul(T,kvwidth)),
                           attn_all(mul(T,qwidth)),g(mul(T,hidden)),up(mul(T,hidden)),down(mul(T,width)),
                           logits(vocab);
        std::vector<double> scores(context+dim);
        for(std::size_t t=0;t<T;++t){
            embedding->row(tokens[t],X.data()+t*width);
            if(prism_inverse_embedding){const auto& s=signs(width);if(!prism_hadamard(X.data()+t*width,width,prism_block,s.empty()?nullptr:s.data(),true))throw std::runtime_error("invalid Prism transform");}
        }
        const auto rotate_rows=[&](const std::vector<float>& src,std::vector<float>& dst,std::size_t cols){
            dst=src;const auto& s=signs(cols);
            for(std::size_t t=0;t<T;++t)if(!prism_hadamard(dst.data()+t*cols,cols,prism_block,s.empty()?nullptr:s.data(),false))throw std::runtime_error("invalid Prism transform");
        };
        const std::size_t start_pos=pos;
        for(std::size_t li=0;li<layers.size();++li){
            auto& l=layers[li];
            for(std::size_t t=0;t<T;++t)rms_norm_ggml(X.data()+t*width,l.anorm.data(),N.data()+t*width,width,eps);
            if(l.mixer){
                l.mixer->set_observer(nullptr,nullptr,li);
                l.mixer->step_batch(N.data(),projected.data(),T);
            }else{
                const bool rot_qkv=prism_matrices.count(l.q.get())||prism_matrices.count(l.k.get())||prism_matrices.count(l.v.get());
                if(rot_qkv)rotate_rows(N,Nrot,width);
                const float* pr=rot_qkv?Nrot.data():nullptr;
                project_batch(*l.q,N.data(),qfull.data(),T,prism_matrices.count(l.q.get())?pr:nullptr);
                project_batch(*l.k,N.data(),k.data(),T,prism_matrices.count(l.k.get())?pr:nullptr);
                project_batch(*l.v,N.data(),v.data(),T,prism_matrices.count(l.v.get())?pr:nullptr);
                for(std::size_t t=0;t<T;++t){
                    const std::size_t tp=start_pos+t;
                    float* qf=qfull.data()+t*2*qwidth;
                    float* kt=k.data()+t*kvwidth;
                    float* vt=v.data()+t*kvwidth;
                    float* at=attn_all.data()+t*qwidth;
                    for(std::size_t h=0;h<heads;++h){rms_norm_ggml(qf+2*h*dim,l.qn.data(),q.data()+h*dim,dim,eps);rope_qwen35_text(q.data()+h*dim,dim,rdim,tp,base,1.f);}
                    for(std::size_t h=0;h<kvheads;++h){rms_norm_ggml(kt+h*dim,l.kn.data(),kt+h*dim,dim,eps);rope_qwen35_text(kt+h*dim,dim,rdim,tp,base,1.f);}
                    if(!l.cache.append(kt,vt))throw std::runtime_error("KV append failed");
                    if(heads>kvheads){
                        const std::size_t group=heads/kvheads;
                        if(scores.size()<group*(tp+1+dim))scores.resize(group*(tp+1+dim));
                        if(!attention_gqa_head_blocked(q.data(),l.cache.keys(),l.cache.values(),at,scores.data(),tp+1,heads,kvheads,dim,qwidth,kvwidth))throw std::runtime_error("attention failed");
                        for(std::size_t h=0;h<heads;++h)for(std::size_t j=0;j<dim;++j)at[h*dim+j]*=sigmoid(qf[(2*h+1)*dim+j]);
                    }else{
                        for(std::size_t h=0;h<heads;++h){const auto kh=h/(heads/kvheads);if(!attention_strided(q.data()+h*dim,l.cache.keys()+kh*dim,l.cache.values()+kh*dim,at+h*dim,scores.data(),tp+1,dim,kvwidth))throw std::runtime_error("attention failed");for(std::size_t j=0;j<dim;++j)at[h*dim+j]*=sigmoid(qf[(2*h+1)*dim+j]);}
                    }
                }
                project_batch(*l.o,attn_all.data(),projected.data(),T);
            }
            for(std::size_t i=0;i<X.size();++i)X[i]+=projected[i];
            for(std::size_t t=0;t<T;++t)rms_norm_ggml(X.data()+t*width,l.fnorm.data(),N.data()+t*width,width,eps);
            const bool rot_gu=prism_matrices.count(l.gate.get())||prism_matrices.count(l.up.get());
            if(rot_gu)rotate_rows(N,Nrot,width);
            const float* pgu=rot_gu?Nrot.data():nullptr;
            project_batch(*l.gate,N.data(),g.data(),T,prism_matrices.count(l.gate.get())?pgu:nullptr);
            project_batch(*l.up,N.data(),up.data(),T,prism_matrices.count(l.up.get())?pgu:nullptr);
            silu_multiply(g.data(),up.data(),g.data(),mul(T,hidden));
            project_batch(*l.down,g.data(),down.data(),T);
            for(std::size_t i=0;i<X.size();++i)X[i]+=down[i];
        }
        // Only compute output_norm + LM head (e.g. 248k-vocab tied embedding) for the final prompt token.
        std::vector<float> last_n(width);
        rms_norm_ggml(X.data()+(T-1)*width,outnorm.data(),last_n.data(),width,eps);
        project(output?*output:*embedding,last_n.data(),logits.data());
        for(float f:logits)if(!std::isfinite(f))throw std::runtime_error("non-finite logits");
        pos+=T;
        return logits;
    }
    std::vector<float> step(std::int32_t token){
        if(token<0||std::size_t(token)>=vocab)throw std::out_of_range("token out of range");if(pos>=context)throw std::out_of_range("context exceeded");
        std::vector<float>x(width),n(width),projected(width),qfull(2*qwidth),q(qwidth),k(kvwidth),v(kvwidth),attn(qwidth),g(hidden),up(hidden),down(width),logits(vocab);std::vector<double> scores(context+dim);
        embedding->row(token,x.data());if(prism_inverse_embedding)rotate(x,true);observe("token_embd",std::size_t(-1),x);
        for(std::size_t li=0;li<layers.size();++li){auto& l=layers[li];rms_norm_ggml(x.data(),l.anorm.data(),n.data(),width,eps);observe("attn_norm",li,n);
            if(l.mixer){l.mixer->set_observer(observer,observer_user,li);l.mixer->step(n.data(),projected.data());}
            else {project(*l.q,n.data(),qfull.data());project(*l.k,n.data(),k.data());project(*l.v,n.data(),v.data());
                for(std::size_t h=0;h<heads;++h){rms_norm_ggml(qfull.data()+2*h*dim,l.qn.data(),q.data()+h*dim,dim,eps);rope_qwen35_text(q.data()+h*dim,dim,rdim,pos,base,1.f);}
                for(std::size_t h=0;h<kvheads;++h){rms_norm_ggml(k.data()+h*dim,l.kn.data(),k.data()+h*dim,dim,eps);rope_qwen35_text(k.data()+h*dim,dim,rdim,pos,base,1.f);}
                observe("Qcur",li,q);observe("Kcur",li,k);observe("Vcur",li,v);if(!l.cache.append(k.data(),v.data()))throw std::runtime_error("KV append failed");
                if(heads>kvheads){
                    const std::size_t group=heads/kvheads;
                    if(scores.size()<group*(pos+1+dim))scores.resize(group*(pos+1+dim));
                    if(!attention_gqa_head_blocked(q.data(),l.cache.keys(),l.cache.values(),attn.data(),scores.data(),pos+1,heads,kvheads,dim,qwidth,kvwidth))throw std::runtime_error("attention failed");
                    for(std::size_t h=0;h<heads;++h)for(std::size_t j=0;j<dim;++j)attn[h*dim+j]*=sigmoid(qfull[(2*h+1)*dim+j]);
                }else{
                    for(std::size_t h=0;h<heads;++h){const auto kh=h/(heads/kvheads);if(!attention_strided(q.data()+h*dim,l.cache.keys()+kh*dim,l.cache.values()+kh*dim,attn.data()+h*dim,scores.data(),pos+1,dim,kvwidth))throw std::runtime_error("attention failed");for(std::size_t j=0;j<dim;++j)attn[h*dim+j]*=sigmoid(qfull[(2*h+1)*dim+j]);}
                }
                project(*l.o,attn.data(),projected.data());
            }
            observe(l.mixer?"linear_attn_out":"attn_output",li,projected);for(std::size_t i=0;i<width;++i)x[i]+=projected[i];observe("attn_residual",li,x);rms_norm_ggml(x.data(),l.fnorm.data(),n.data(),width,eps);observe("attn_post_norm",li,n);project(*l.gate,n.data(),g.data());project(*l.up,n.data(),up.data());silu_multiply(g.data(),up.data(),g.data(),hidden);project(*l.down,g.data(),down.data());for(std::size_t i=0;i<width;++i)x[i]+=down[i];observe("post_ffn",li,x);
        }
        rms_norm_ggml(x.data(),outnorm.data(),n.data(),width,eps);observe("result_norm",std::size_t(-1),n);project(output?*output:*embedding,n.data(),logits.data());for(float f:logits)if(!std::isfinite(f))throw std::runtime_error("non-finite logits");observe("result_output",std::size_t(-1),logits);++pos;return logits;
    }
};
Qwen35Model::Qwen35Model(const std::string& p,std::size_t c,std::uint64_t n,bool q8a):impl_(std::make_unique<Impl>(p,c,n,q8a)){}
Qwen35Model::~Qwen35Model()=default;Qwen35Model::Qwen35Model(Qwen35Model&&) noexcept=default;Qwen35Model& Qwen35Model::operator=(Qwen35Model&&) noexcept=default;
std::size_t Qwen35Model::position()const noexcept{return impl_->pos;}std::size_t Qwen35Model::vocab_size()const noexcept{return impl_->vocab;}
const MtpHeadInfo& Qwen35Model::mtp_head_info()const noexcept{return impl_->mtp_info;}
Qwen35Model::Snapshot Qwen35Model::snapshot() const {Snapshot s;s.owner_=impl_->identity;s.position_=impl_->pos;for(const auto& l:impl_->layers){if(l.mixer){s.recurrent_.push_back(l.mixer->snapshot());s.keys_.emplace_back();s.values_.emplace_back();}else{auto count=l.cache.size()*impl_->kvwidth;s.keys_.emplace_back();s.values_.emplace_back();if(count){s.keys_.back().assign(l.cache.keys(),l.cache.keys()+count);s.values_.back().assign(l.cache.values(),l.cache.values()+count);}}}return s;}
void Qwen35Model::restore(const Snapshot& s){if(s.owner_!=impl_->identity||s.keys_.size()!=impl_->layers.size()||s.values_.size()!=impl_->layers.size()||s.position_>impl_->context)throw std::invalid_argument("foreign or invalid snapshot");
    std::vector<KVCache> caches;std::vector<HybridState::Snapshot> recurrent=s.recurrent_;caches.reserve(impl_->layers.size());std::size_t ri=0;for(std::size_t i=0;i<impl_->layers.size();++i){const auto& l=impl_->layers[i];caches.emplace_back(impl_->kvwidth,impl_->context);if(l.mixer){if(ri>=recurrent.size()||recurrent[ri].position!=s.position_)throw std::invalid_argument("invalid recurrent snapshot");auto current=l.mixer->snapshot();const auto& r=recurrent[ri++];if(r.dimension!=current.dimension||r.key_heads!=current.key_heads||r.value_heads!=current.value_heads||r.channels!=current.channels||r.kernel!=current.kernel||r.recurrent.size()!=current.recurrent.size()||r.convolution.size()!=current.convolution.size())throw std::invalid_argument("invalid recurrent snapshot");}else{auto count=mul(s.position_,impl_->kvwidth);if(s.keys_[i].size()!=count||s.values_[i].size()!=count)throw std::invalid_argument("invalid KV snapshot");for(std::size_t t=0;t<s.position_;++t)caches.back().append(s.keys_[i].data()+t*impl_->kvwidth,s.values_[i].data()+t*impl_->kvwidth);}}
    if(ri!=recurrent.size())throw std::invalid_argument("invalid recurrent snapshot count");ri=0;for(std::size_t i=0;i<impl_->layers.size();++i){auto& l=impl_->layers[i];if(l.mixer)l.mixer->restore(std::move(recurrent[ri++]));else std::swap(l.cache,caches[i]);}impl_->pos=s.position_;
}
std::vector<float> Qwen35Model::decode(std::int32_t token){Impl::Transaction txn(*impl_);auto result=impl_->step(token);txn.committed=true;return result;}
std::vector<float> Qwen35Model::prefill(const std::vector<std::int32_t>& tokens){
    if(tokens.empty()||tokens.size()>impl_->context-impl_->pos)throw std::invalid_argument("invalid prefill length");
    Impl::Transaction txn(*impl_);
    std::vector<float> result;
    if(tokens.size()==1 || impl_->observer){for(auto token:tokens)result=impl_->step(token);}
    else{result=impl_->prefill_batch(tokens);}
    txn.committed=true;
    return result;
}
void Qwen35Model::set_threads(std::size_t threads){
    if(!threads)throw std::invalid_argument("threads must be positive");
    impl_->thread_count=threads;
    if(threads==1)impl_->pool.reset();
    else impl_->pool=std::make_unique<ThreadPool>(threads);
    for(auto& l:impl_->layers)if(l.mixer)l.mixer->set_thread_pool(impl_->pool.get());
}
std::size_t Qwen35Model::threads() const noexcept{return impl_->thread_count;}
void Qwen35Model::reset() noexcept{for(auto& l:impl_->layers){if(l.mixer)l.mixer->reset();else l.cache.reset();}impl_->pos=0;}
void Qwen35Model::set_tensor_observer(TensorObserver o,void* u) noexcept{impl_->observer=o;impl_->observer_user=u;}
}
