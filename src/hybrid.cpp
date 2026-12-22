#include "engine/hybrid.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace engine::cpu {
namespace {
std::size_t product(std::size_t a,std::size_t b) {
    if(b && a>std::numeric_limits<std::size_t>::max()/b)throw std::overflow_error("hybrid state dimensions overflow");
    return a*b;
}
}
HybridState::HybridState(std::size_t d,std::size_t kh,std::size_t vh,std::size_t c,std::size_t k)
 :dim_(d),kh_(kh),vh_(vh),channels_(c),kernel_(k) {
    if(!d||!kh||!vh||vh%kh||!c||!k)throw std::invalid_argument("invalid hybrid state dimensions");
    (void)product(c,k);
    state_.resize(product(product(d,d),vh));conv_.resize(product(c,k-1));delta_.resize(d);
}
void HybridState::reset() noexcept {std::fill(state_.begin(),state_.end(),0.f);std::fill(conv_.begin(),conv_.end(),0.f);position_=0;}
HybridState::Snapshot HybridState::snapshot() const {return {dim_,kh_,vh_,channels_,kernel_,position_,state_,conv_};}
void HybridState::restore(const Snapshot& s) {
    if(s.dimension!=dim_||s.key_heads!=kh_||s.value_heads!=vh_||s.channels!=channels_||s.kernel!=kernel_||s.recurrent.size()!=state_.size()||s.convolution.size()!=conv_.size())throw std::invalid_argument("incompatible hybrid snapshot");
    // Allocation and copies finish before either live buffer is changed.
    auto state=s.recurrent,conv=s.convolution;state_.swap(state);conv_.swap(conv);position_=s.position;
}
void HybridState::restore(Snapshot&& s) {
    if(s.dimension!=dim_||s.key_heads!=kh_||s.value_heads!=vh_||s.channels!=channels_||s.kernel!=kernel_||s.recurrent.size()!=state_.size()||s.convolution.size()!=conv_.size())throw std::invalid_argument("incompatible hybrid snapshot");
    state_.swap(s.recurrent);conv_.swap(s.convolution);position_=s.position;
}
void HybridState::convolution_step(const float* input,const float* weights,float* output) {
    if(!input||!weights||!output)throw std::invalid_argument("null convolution argument");
    for(std::size_t c=0;c<channels_;++c){float sum=0;for(std::size_t t=0;t+1<kernel_;++t)sum+=conv_[t*channels_+c]*weights[c*kernel_+t];sum+=input[c]*weights[c*kernel_+kernel_-1];output[c]=sum;}
    if(kernel_>1){std::move(conv_.begin()+channels_,conv_.end(),conv_.begin());std::copy_n(input,channels_,conv_.end()-channels_);}
}
void HybridState::delta_step(const float* q,const float* k,const float* v,const float* log_decay,const float* beta,float* out) {
    if(!q||!k||!v||!log_decay||!beta||!out)throw std::invalid_argument("null DeltaNet argument");
    if(position_==std::numeric_limits<std::size_t>::max())throw std::overflow_error("hybrid position overflow");
    const float scale=1.f/std::sqrt(float(dim_));
    for(std::size_t h=0;h<vh_;++h){const auto* query=q+(h%kh_)*dim_;const auto* key=k+(h%kh_)*dim_;const auto* value=v+h*dim_;auto* state=state_.data()+h*dim_*dim_;const float decay=std::exp(log_decay[h]);
        for(std::size_t i=0;i<dim_*dim_;++i)state[i]*=decay;
        for(std::size_t j=0;j<dim_;++j){float dot=0;for(std::size_t i=0;i<dim_;++i)dot+=state[j*dim_+i]*key[i];delta_[j]=(value[j]-dot)*beta[h];}
        for(std::size_t j=0;j<dim_;++j){float dot=0;for(std::size_t i=0;i<dim_;++i){state[j*dim_+i]+=delta_[j]*key[i];dot+=state[j*dim_+i]*query[i];}out[h*dim_+j]=dot*scale;}
    }
    ++position_;
}
}
