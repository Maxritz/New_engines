#include "engine/tokenizer.h"
#include "engine/gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>

namespace engine {
namespace {
constexpr const char* space="\xe2\x96\x81";
struct Symbol { std::size_t start, size; int prev, next; };
struct Pair { int left,right; std::size_t size; float score; };
struct Compare { bool operator()(const Pair& a,const Pair& b) const { return a.score<b.score || (a.score==b.score && a.left>b.left); } };
const gguf::Metadata* metadata(const gguf::Model& model,const std::string& key) {
    for (const auto& m:model.metadata) if (m.key==key) return &m;
    return nullptr;
}
bool flag(const gguf::Model& m,const char* key,bool fallback) {
    const auto* p=metadata(m,key); if (!p) return fallback;
    if(p->type!=7) throw std::runtime_error(std::string("expected bool metadata: ")+key);
    return std::get<bool>(p->typed_value);
}
std::int32_t id(const gguf::Model& m,const char* key,std::int32_t fallback) {
    const auto* p=metadata(m,key); if(!p) return fallback;
    if(p->type!=4) throw std::runtime_error(std::string("expected uint32 metadata: ")+key);
    auto n=std::get<std::uint64_t>(p->typed_value); if(n>std::uint64_t(std::numeric_limits<std::int32_t>::max())) throw std::runtime_error("token ID out of range");
    return static_cast<std::int32_t>(n);
}
}
SpmTokenizer::SpmTokenizer(std::vector<std::string> tokens,std::vector<float> scores,
    std::vector<std::int32_t> types,bool prefix,bool bos,std::int32_t bos_id,bool eos,std::int32_t eos_id)
    : tokens_(std::move(tokens)),scores_(std::move(scores)),types_(std::move(types)),prefix_(prefix),bos_(bos),eos_(eos),bos_id_(bos_id),eos_id_(eos_id) {
    if(tokens_.empty() || tokens_.size()!=scores_.size() || tokens_.size()!=types_.size() || tokens_.size()>std::size_t(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("inconsistent tokenizer vocabulary");
    if ((bos_ && (bos_id_<0 || std::size_t(bos_id_)>=tokens_.size())) || (eos_ && (eos_id_<0 || std::size_t(eos_id_)>=tokens_.size())))
        throw std::invalid_argument("invalid BOS/EOS ID");
    std::fill(std::begin(bytes_),std::end(bytes_),-1);
    for(std::size_t i=0;i<tokens_.size();++i) {
        if(!std::isfinite(scores_[i])) throw std::invalid_argument("non-finite token score");
        if(types_[i]==1 || types_[i]==4) {
            if(!tokens_[i].empty() && !ids_.emplace(tokens_[i],static_cast<std::int32_t>(i)).second) throw std::invalid_argument("duplicate text token");
        } else if(types_[i]==6) {
            const auto& t=tokens_[i]; unsigned value=0;
            if(t.size()!=6 || t[0]!='<' || t[1]!='0' || t[2]!='x' || t[5]!='>') throw std::invalid_argument("invalid byte token");
            for(int j=3;j<5;++j) { char c=t[j]; value<<=4; if(c>='0'&&c<='9') value+=c-'0'; else if(c>='A'&&c<='F') value+=c-'A'+10; else if(c>='a'&&c<='f') value+=c-'a'+10; else throw std::invalid_argument("invalid byte token"); }
            if(bytes_[value]!=-1) throw std::invalid_argument("duplicate byte token");
            bytes_[value]=static_cast<std::int32_t>(i);
        }
    }
}
SpmTokenizer SpmTokenizer::from_gguf(const std::string& path) {
    const auto model=gguf::inspect(path); auto* kind=metadata(model,"tokenizer.ggml.model");
    if(!kind || kind->type!=8 || kind->value!="llama") throw std::runtime_error("only Llama SPM tokenizer is supported");
    const auto* pre=metadata(model,"tokenizer.ggml.pre");
    if (pre && (pre->type!=8 || pre->value!="default")) throw std::runtime_error("unsupported SPM pre-tokenizer");
    if (flag(model,"tokenizer.ggml.remove_extra_whitespaces",false)) throw std::runtime_error("whitespace normalization is unsupported");
    constexpr std::uint64_t max_tokens=1000000, max_bytes=256*1024*1024;
    return SpmTokenizer(gguf::read_string_array(path,"tokenizer.ggml.tokens",max_tokens,max_bytes),
        gguf::read_float_array(path,"tokenizer.ggml.scores",max_tokens),
        gguf::read_int32_array(path,"tokenizer.ggml.token_type",max_tokens),
        flag(model,"tokenizer.ggml.add_space_prefix",true),flag(model,"tokenizer.ggml.add_bos_token",true),
        id(model,"tokenizer.ggml.bos_token_id",1),flag(model,"tokenizer.ggml.add_eos_token",false),id(model,"tokenizer.ggml.eos_token_id",2));
}
std::vector<std::int32_t> SpmTokenizer::encode(const std::string& text,bool special) const {
    std::vector<std::int32_t> output;
    if(special && bos_) output.push_back(bos_id_);
    if(!text.empty()) {
        std::string normalized; if(prefix_) normalized+=space;
        for(char c:text) { if(c==' ') normalized+=space; else normalized+=c; }
        std::vector<Symbol> symbols;
        for(std::size_t pos=0;pos<normalized.size();) {
            unsigned char c=static_cast<unsigned char>(normalized[pos]);
            std::size_t n = c<0x80?1:(c>=0xc2 && c<=0xdf?2:(c>=0xe0 && c<=0xef?3:(c>=0xf0 && c<=0xf4?4:0)));
            if(!n || n>normalized.size()-pos) throw std::invalid_argument("invalid UTF-8 input");
            for(std::size_t j=1;j<n;++j) if((static_cast<unsigned char>(normalized[pos+j])&0xc0)!=0x80) throw std::invalid_argument("invalid UTF-8 input");
            if(n>=3) { auto c1=static_cast<unsigned char>(normalized[pos+1]); if((c==0xe0 && c1<0xa0)||(c==0xed && c1>=0xa0)||(c==0xf0 && c1<0x90)||(c==0xf4 && c1>=0x90)) throw std::invalid_argument("invalid UTF-8 input"); }
            if(symbols.size()>=std::size_t(std::numeric_limits<int>::max())) throw std::length_error("input too long");
            int idx=static_cast<int>(symbols.size()); symbols.push_back({pos,n,idx-1,-1}); if(idx) symbols[idx-1].next=idx; pos+=n;
        }
        std::priority_queue<Pair,std::vector<Pair>,Compare> queue;
        auto add=[&](int a,int b) {
            if(a<0 || b<0) return;
            const auto& l=symbols[a]; const auto& r=symbols[b];
            auto found=ids_.find(normalized.substr(l.start,l.size+r.size));
            if(found!=ids_.end()) queue.push({a,b,l.size+r.size,scores_[found->second]});
        };
        for(std::size_t i=1;i<symbols.size();++i) add(static_cast<int>(i-1),static_cast<int>(i));
        while(!queue.empty()) {
            const auto p=queue.top(); queue.pop(); auto& a=symbols[p.left]; auto& b=symbols[p.right];
            if(!a.size || !b.size || a.next!=p.right || a.size+b.size!=p.size) continue;
            a.size+=b.size; b.size=0; a.next=b.next; if(b.next>=0) symbols[b.next].prev=p.left;
            add(a.prev,p.left); add(p.left,a.next);
        }
        if(!symbols.empty()) for(int i=0;i>=0;i=symbols[i].next) {
            auto& s=symbols[i]; auto found=ids_.find(normalized.substr(s.start,s.size));
            if(found!=ids_.end()) output.push_back(found->second);
            else for(std::size_t j=0;j<s.size;++j) {
                int byte=static_cast<unsigned char>(normalized[s.start+j]);
                if(bytes_[byte]<0) throw std::runtime_error("vocabulary missing byte fallback");
                output.push_back(bytes_[byte]);
            }
        }
    }
    if(special && eos_) output.push_back(eos_id_);
    return output;
}
std::string SpmTokenizer::decode(const std::vector<std::int32_t>& ids,bool remove_prefix) const {
    std::string raw;
    for(auto i:ids) {
        if(i<0 || std::size_t(i)>=tokens_.size()) throw std::out_of_range("token ID out of range");
        if(types_[i]==1 || types_[i]==4) raw+=tokens_[i];
        else if(types_[i]==6) { for(int b=0;b<256;++b) if(bytes_[b]==i) { raw+=static_cast<char>(b); break; } }
    }
    std::string out;
    for(std::size_t i=0;i<raw.size();) {
        if(raw.compare(i,3,space)==0) { out+=' '; i+=3; } else out+=raw[i++];
    }
    if(remove_prefix && prefix_ && !out.empty() && out[0]==' ') out.erase(0,1);
    return out;
}
}
