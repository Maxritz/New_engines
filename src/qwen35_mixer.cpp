#include "engine/qwen35_mixer.h"
#include "engine/ops.h"
#include "engine/thread_pool.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine::cpu {
namespace {
std::size_t mul(std::size_t a,std::size_t b){if(b && a>std::numeric_limits<std::size_t>::max()/b)throw std::overflow_error("Qwen35 dimensions overflow");return a*b;}
std::size_t channels(std::size_t d,std::size_t k,std::size_t v){auto a=mul(mul(d,k),2),b=mul(d,v);if(a>std::numeric_limits<std::size_t>::max()-b)throw std::overflow_error("Qwen35 channel overflow");return a+b;}
bool shape(const Matrix& m,std::size_t cols,std::size_t rows){return m.cols()==cols&&m.rows()==rows;}
void finite(const float* p,std::size_t n){for(std::size_t i=0;i<n;++i)if(!std::isfinite(p[i]))throw std::runtime_error("non-finite Qwen35 mixer value");}
float sigmoid(float x){if(x>=0)return 1.f/(1.f+std::exp(-x));auto e=std::exp(x);return e/(1.f+e);}
float softplus(float x){return x>20.f?x:std::log1p(std::exp(x));}
void mat_project_batch(const Matrix& m, const float* x, float* y, std::size_t count, bool q8_enabled, ThreadPool* pool) {
    const std::size_t rows = m.rows(), cols = m.cols();
    const bool use_q8 = q8_enabled && (m.type() == 8 || m.type() == 143) && cols % 32 == 0;
    const bool use_pool = pool && pool->size() > 1 && rows >= 128;
    if (use_q8) {
        auto packed = pack_ggml_cpu_q8_activations(x, count, cols);
        if (!use_pool) { m.multiply_q8(packed.data(), y, count); return; }
        if (count == 1) {
            pool->run(rows, [&](std::size_t lo, std::size_t hi) {
                m.multiply_q8_rows(packed.data(), y + lo, 1, lo, hi - lo);
            });
            return;
        }
        pool->run(rows, [&](std::size_t lo, std::size_t hi) {
            const std::size_t rc = hi - lo;
            std::vector<float> tmp(count * rc);
            m.multiply_q8_rows(packed.data(), tmp.data(), count, lo, rc);
            for (std::size_t t = 0; t < count; ++t) {
                std::copy_n(tmp.data() + t * rc, rc, y + t * rows + lo);
            }
        });
        return;
    }
    if (!use_pool) {
        if (count == 1) m.multiply(x, y);
        else m.multiply_batch(x, y, count);
        return;
    }
    if (count == 1) {
        pool->run(rows, [&](std::size_t lo, std::size_t hi) {
            m.multiply_rows(x, y + lo, lo, hi - lo);
        });
        return;
    }
    pool->run(rows, [&](std::size_t lo, std::size_t hi) {
        const std::size_t rc = hi - lo;
        std::vector<float> tmp(count * rc);
        m.multiply_batch_rows(x, tmp.data(), count, lo, rc);
        for (std::size_t t = 0; t < count; ++t) {
            std::copy_n(tmp.data() + t * rc, rc, y + t * rows + lo);
        }
    });
}
}
Qwen35LinearMixer::Qwen35LinearMixer(std::size_t width,std::size_t dim,std::size_t kh,std::size_t vh,std::size_t kernel,float eps,Weights weights)
 :width_(width),dim_(dim),kh_(kh),vh_(vh),channels_(channels(dim,kh,vh)),kernel_(kernel),epsilon_(eps),weights_(std::move(weights)),state_(dim,kh,vh,channels_,kernel) {
    const auto val=mul(dim,vh);
    if(!width || !(eps>0) || !std::isfinite(eps) || !shape(weights_.qkv,width,channels_) || !shape(weights_.z,width,val) ||
       !shape(weights_.beta,width,vh) || !shape(weights_.alpha,width,vh) || !shape(weights_.output,val,width) ||
       weights_.conv.size()!=mul(channels_,kernel) || weights_.dt_bias.size()!=vh || weights_.a.size()!=vh || weights_.norm.size()!=dim)
        throw std::invalid_argument("invalid Qwen35 linear mixer weights");
}
void Qwen35LinearMixer::set_prism(std::size_t block,std::vector<std::int32_t> input,std::vector<std::int32_t> output,bool qkv,bool z,bool beta,bool alpha,bool out){
    if(!block||(block&(block-1))||width_%block||(dim_*vh_)%block||(!input.empty()&&input.size()!=width_)||(!output.empty()&&output.size()!=dim_*vh_))throw std::invalid_argument("invalid mixer Prism transform");
    for(auto v:input)if(v!=1&&v!=-1)throw std::invalid_argument("invalid mixer signs");for(auto v:output)if(v!=1&&v!=-1)throw std::invalid_argument("invalid mixer signs");
    prism_block_=block;prism_input_=std::move(input);prism_output_=std::move(output);prism_qkv_=qkv;prism_z_=z;prism_beta_=beta;prism_alpha_=alpha;prism_out_=out;
}
void Qwen35LinearMixer::step(const float* input,float* output) {
    if(!input||!output)throw std::invalid_argument("null Qwen35 mixer input/output");
    finite(input,width_);
    const auto kv=mul(dim_,kh_),vals=mul(dim_,vh_);
    std::vector<float> mixed(channels_),conv(channels_),z(vals),beta(vh_),gate(vh_),core(vals),norm(vals),result(width_);
    const auto project=[&](const Matrix& m,const float* x,float* y,bool rotate,const std::vector<std::int32_t>& signs){
        std::vector<float> transformed;if(rotate){transformed.assign(x,x+m.cols());if(!prism_hadamard(transformed.data(),m.cols(),prism_block_,signs.empty()?nullptr:signs.data(),false))throw std::runtime_error("invalid mixer Prism transform");x=transformed.data();}
        mat_project_batch(m, x, y, 1, ggml_q8_, pool_);
    };
    // All projections and buffer allocations precede the transaction.
    project(weights_.qkv,input,mixed.data(),prism_qkv_,prism_input_);project(weights_.z,input,z.data(),prism_z_,prism_input_);project(weights_.beta,input,beta.data(),prism_beta_,prism_input_);project(weights_.alpha,input,gate.data(),prism_alpha_,prism_input_);
    if(observer_){observer_(user_,"linear_attn_qkv_mixed",layer_,mixed.data(),mixed.size());observer_(user_,"z",layer_,z.data(),z.size());observer_(user_,"beta",layer_,beta.data(),beta.size());observer_(user_,"alpha",layer_,gate.data(),gate.size());}
    finite(mixed.data(),mixed.size());finite(z.data(),z.size());finite(beta.data(),beta.size());finite(gate.data(),gate.size());
    for(std::size_t h=0;h<vh_;++h){beta[h]=sigmoid(beta[h]);gate[h]=softplus(gate[h]+weights_.dt_bias[h])*weights_.a[h];}
    finite(beta.data(),beta.size());finite(gate.data(),gate.size());
    auto old=state_.snapshot();
    try {
        state_.convolution_step(mixed.data(),weights_.conv.data(),conv.data());
        if(observer_)observer_(user_,"conv_output_raw",layer_,conv.data(),conv.size());
        finite(conv.data(),conv.size());
        for(auto& x:conv)x*=sigmoid(x);
        for(std::size_t part=0;part<2;++part)for(std::size_t h=0;h<kh_;++h){auto* x=conv.data()+part*kv+h*dim_;float sum=0;for(std::size_t i=0;i<dim_;++i)sum+=x[i]*x[i];const auto scale=1.f/std::sqrt(sum+epsilon_);for(std::size_t i=0;i<dim_;++i)x[i]*=scale;}
        state_.delta_step(conv.data(),conv.data()+kv,conv.data()+2*kv,gate.data(),beta.data(),core.data());
        finite(core.data(),core.size());
        for(std::size_t h=0;h<vh_;++h){if(!rms_norm_ggml(core.data()+h*dim_,weights_.norm.data(),norm.data()+h*dim_,dim_,epsilon_))throw std::runtime_error("invalid Qwen35 RMS normalization");
            for(std::size_t i=0;i<dim_;++i){auto idx=h*dim_+i;norm[idx]*=z[idx]*sigmoid(z[idx]);}}
        if(observer_)observer_(user_,"final_output",layer_,norm.data(),norm.size());
        finite(norm.data(),norm.size());project(weights_.output,norm.data(),result.data(),prism_out_,prism_output_);finite(result.data(),result.size());
    } catch(...) {state_.restore(std::move(old));throw;}
    for(std::size_t i=0;i<width_;++i)output[i]=result[i];
}
void Qwen35LinearMixer::step_batch(const float* input, float* output, std::size_t count) {
    if (!input || !output) throw std::invalid_argument("null Qwen35 mixer batch input/output");
    if (!count) return;
    if (count == 1 || observer_) {
        for (std::size_t t = 0; t < count; ++t) step(input + t * width_, output + t * width_);
        return;
    }
    finite(input, mul(count, width_));
    const auto kv = mul(dim_, kh_), vals = mul(dim_, vh_);
    const bool any_in_prism = prism_block_ && (prism_qkv_ || prism_z_ || prism_beta_ || prism_alpha_);
    std::vector<float> rotated_in;
    if (any_in_prism) {
        rotated_in.assign(input, input + mul(count, width_));
        for (std::size_t t = 0; t < count; ++t) {
            if (!prism_hadamard(rotated_in.data() + t * width_, width_, prism_block_,
                                prism_input_.empty() ? nullptr : prism_input_.data(), false))
                throw std::runtime_error("invalid mixer Prism transform");
        }
    }
    const auto proj_in = [&](const Matrix& m, bool rot, float* y) {
        mat_project_batch(m, rot ? rotated_in.data() : input, y, count, ggml_q8_, pool_);
    };
    std::vector<float> mixed(mul(count, channels_)), z(mul(count, vals)),
                       beta(mul(count, vh_)), gate(mul(count, vh_)),
                       conv(channels_), core(vals), norm_all(mul(count, vals));
    proj_in(weights_.qkv, prism_qkv_, mixed.data());
    proj_in(weights_.z, prism_z_, z.data());
    proj_in(weights_.beta, prism_beta_, beta.data());
    proj_in(weights_.alpha, prism_alpha_, gate.data());
    finite(mixed.data(), mixed.size());
    finite(z.data(), z.size());
    finite(beta.data(), beta.size());
    finite(gate.data(), gate.size());
    auto old = state_.snapshot();
    try {
        for (std::size_t t = 0; t < count; ++t) {
            const float* m_t = mixed.data() + t * channels_;
            const float* z_t = z.data() + t * vals;
            float* b_t = beta.data() + t * vh_;
            float* g_t = gate.data() + t * vh_;
            float* n_t = norm_all.data() + t * vals;
            for (std::size_t h = 0; h < vh_; ++h) {
                b_t[h] = sigmoid(b_t[h]);
                g_t[h] = softplus(g_t[h] + weights_.dt_bias[h]) * weights_.a[h];
            }
            finite(b_t, vh_);
            finite(g_t, vh_);
            state_.convolution_step(m_t, weights_.conv.data(), conv.data());
            finite(conv.data(), channels_);
            for (auto& x : conv) x *= sigmoid(x);
            for (std::size_t part = 0; part < 2; ++part)
                for (std::size_t h = 0; h < kh_; ++h) {
                    auto* x = conv.data() + part * kv + h * dim_;
                    float sum = 0;
                    for (std::size_t i = 0; i < dim_; ++i) sum += x[i] * x[i];
                    const auto scale = 1.f / std::sqrt(sum + epsilon_);
                    for (std::size_t i = 0; i < dim_; ++i) x[i] *= scale;
                }
            state_.delta_step(conv.data(), conv.data() + kv, conv.data() + 2 * kv, g_t, b_t, core.data());
            finite(core.data(), vals);
            for (std::size_t h = 0; h < vh_; ++h) {
                if (!rms_norm_ggml(core.data() + h * dim_, weights_.norm.data(), n_t + h * dim_, dim_, epsilon_))
                    throw std::runtime_error("invalid Qwen35 RMS normalization");
                for (std::size_t i = 0; i < dim_; ++i) {
                    auto idx = h * dim_ + i;
                    n_t[idx] *= z_t[idx] * sigmoid(z_t[idx]);
                }
            }
            if (prism_out_) {
                if (!prism_hadamard(n_t, vals, prism_block_,
                                    prism_output_.empty() ? nullptr : prism_output_.data(), false))
                    throw std::runtime_error("invalid mixer Prism transform");
            }
        }
        finite(norm_all.data(), norm_all.size());
        mat_project_batch(weights_.output, norm_all.data(), output, count, ggml_q8_, pool_);
        finite(output, mul(count, width_));
    } catch (...) {
        state_.restore(std::move(old));
        throw;
    }
}
}
