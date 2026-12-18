#include "engine/llama_cpp_tokenizer.h"
#include "llama.h"
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine {
struct LlamaCppTokenizer::Impl {
    llama_model* model=nullptr;
    const llama_vocab* vocab=nullptr;
    ~Impl(){if(model)llama_model_free(model);}
};
LlamaCppTokenizer::LlamaCppTokenizer(const std::string& path):impl_(new Impl) {
    auto params=llama_model_default_params();params.vocab_only=true;params.n_gpu_layers=0;
    impl_->model=llama_model_load_from_file(path.c_str(),params);
    if(!impl_->model)throw std::runtime_error("llama.cpp vocabulary load failed");
    impl_->vocab=llama_model_get_vocab(impl_->model);
    if(!impl_->vocab || llama_vocab_n_tokens(impl_->vocab)<=0)throw std::runtime_error("invalid vocabulary");
}
LlamaCppTokenizer::~LlamaCppTokenizer()=default;
LlamaCppTokenizer::LlamaCppTokenizer(LlamaCppTokenizer&&) noexcept=default;
LlamaCppTokenizer& LlamaCppTokenizer::operator=(LlamaCppTokenizer&&) noexcept=default;
std::size_t LlamaCppTokenizer::vocab_size() const {return static_cast<std::size_t>(llama_vocab_n_tokens(impl_->vocab));}
std::vector<std::int32_t> LlamaCppTokenizer::encode(const std::string& text,bool add,bool special) const {
    if(text.size()>static_cast<std::size_t>(INT32_MAX))throw std::length_error("text too long");
    int32_t n=llama_tokenize(impl_->vocab,text.data(),static_cast<int32_t>(text.size()),nullptr,0,add,special);
    if(n==INT32_MIN)throw std::length_error("token count overflow");
    if(n>0)throw std::runtime_error("unexpected tokenizer sizing result");
    std::vector<std::int32_t> out(static_cast<std::size_t>(-n));
    if(!out.empty()) {int32_t got=llama_tokenize(impl_->vocab,text.data(),static_cast<int32_t>(text.size()),out.data(),static_cast<int32_t>(out.size()),add,special);if(got<0 || static_cast<std::size_t>(got)!=out.size())throw std::runtime_error("tokenization failed");}
    return out;
}
std::string LlamaCppTokenizer::decode(const std::vector<std::int32_t>& ids,bool remove,bool special) const {
    if(ids.size()>static_cast<std::size_t>(INT32_MAX))throw std::length_error("too many tokens");
    for(auto id:ids)if(id<0 || static_cast<std::size_t>(id)>=vocab_size())throw std::out_of_range("invalid token id");
    if(ids.empty())return {};
    int32_t n=llama_detokenize(impl_->vocab,ids.data(),static_cast<int32_t>(ids.size()),nullptr,0,remove,special);
    if(n==INT32_MIN)throw std::length_error("detokenized text too long");
    if(n>0)throw std::runtime_error("unexpected detokenizer sizing result");
    std::string out(static_cast<std::size_t>(-n),'\0');
    if(!out.empty()){int32_t got=llama_detokenize(impl_->vocab,ids.data(),static_cast<int32_t>(ids.size()),&out[0],static_cast<int32_t>(out.size()),remove,special);if(got<0 || static_cast<std::size_t>(got)!=out.size())throw std::runtime_error("detokenization failed");}
    return out;
}
bool LlamaCppTokenizer::is_end_of_generation(std::int32_t token) const {
    if(token<0 || static_cast<std::size_t>(token)>=vocab_size())throw std::out_of_range("invalid token id");
    return llama_vocab_is_eog(impl_->vocab,token);
}
std::vector<std::int32_t> LlamaCppTokenizer::qwen_single_user_prompt(const std::string& text) const {
    auto start=encode("<|im_start|>",false,true),end=encode("<|im_end|>",false,true);
    if(start.size()!=1 || end.size()!=1 || start==end || encode("<|im_start|>",false,false)==start || encode("<|im_end|>",false,false)==end)
        throw std::runtime_error("incompatible ChatML vocabulary");
    auto result=start;
    auto append=[&](const std::vector<std::int32_t>& v){result.insert(result.end(),v.begin(),v.end());};
    append(encode("user\n"+text,false,false));append(end);append(encode("\n",false,false));append(start);append(encode("assistant\n",false,false));
    return result;
}
}
