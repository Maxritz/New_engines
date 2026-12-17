#include "engine/tensor.h"
#include "engine/quant.h"
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <algorithm>
#if !defined(ENGINE_DISABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ENGINE_TENSOR_X86 1
#endif

namespace engine::cpu {
#ifdef ENGINE_BATCH_AUDIT
static thread_local BatchDispatchAudit* batch_audit = nullptr;
void set_batch_dispatch_audit(BatchDispatchAudit* audit) { batch_audit=audit; }
#endif
namespace {
float f32(const std::uint8_t* p) {
    const std::uint32_t bits = std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
                               (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
    float result; std::memcpy(&result,&bits,4); return result;
}
}
Matrix::Matrix(gguf::TensorData data) : data_(std::move(data)) {
    const auto& d = data_.descriptor;
    if (d.dimensions.size() != 2 || !d.dimensions[0] || !d.dimensions[1] ||
        d.dimensions[0] > std::numeric_limits<std::size_t>::max() ||
        d.dimensions[1] > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("matrix must have two nonzero representable dimensions");
    cols_=std::size_t(d.dimensions[0]); rows_=std::size_t(d.dimensions[1]);
    std::size_t block=1, bytes=0;
    switch(d.type) { case 0: bytes=4; break; case 1: bytes=2; break;
        case 2: case 20: block=32; bytes=18; break; case 6: block=32; bytes=22; break;
        case 7: block=32; bytes=24; break; case 8: block=32; bytes=34; break;
        case 11: block=256; bytes=110; break;
        case 12: block=256; bytes=144; break; case 13: block=256; bytes=176; break;
        case 14: block=256; bytes=210; break;
        default: throw std::invalid_argument("unsupported matrix tensor type"); }
    if (cols_ % block || cols_/block > std::numeric_limits<std::size_t>::max()/bytes)
        throw std::invalid_argument("invalid matrix row size");
    row_bytes_=cols_/block*bytes;
    if (rows_ > std::numeric_limits<std::size_t>::max()/row_bytes_ ||
        data_.bytes.size() != rows_*row_bytes_ || d.byte_size != data_.bytes.size())
        throw std::invalid_argument("tensor byte size does not match shape");
}
bool Matrix::prepare_q8_fp32_rows8() {
#ifdef ENGINE_TENSOR_X86
    __builtin_cpu_init();
    if(type()!=8 || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma"))return false;
    if(!rows8_.empty())return true;
    const auto groups=rows_/8+(rows_%8!=0),blocks=cols_/32;
    if(groups>std::numeric_limits<std::size_t>::max()/blocks || groups*blocks>std::numeric_limits<std::size_t>::max()/sizeof(Rows8Block))throw std::overflow_error("packed head size overflow");
    std::vector<Rows8Block> result(groups*blocks);
    for(std::size_t r=0;r<rows_;++r)for(std::size_t b=0;b<blocks;++b){
        const auto* p=data_.bytes.data()+r*row_bytes_+b*34;auto& dst=result[(r/8)*blocks+b];std::memcpy(&dst.scale[r%8],p,2);
        for(int k=0;k<32;++k)std::memcpy(&dst.weights[k][r%8],p+2+k,1);
    }
    rows8_=std::move(result);return true;
#else
    return false;
#endif
}
bool Matrix::prepare_q8_integer_rows8() {
#ifdef ENGINE_TENSOR_X86
    __builtin_cpu_init();if((type()!=8 && type()!=20 && type()!=6) || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c"))return false;
    if(!q8_rows8_.empty())return true;
    static_assert(sizeof(IntegerRows8Block)==272,"unexpected Q8 packed block size");
    const auto groups=rows_/8+(rows_%8!=0),blocks=cols_/32;
    if(groups>std::numeric_limits<std::size_t>::max()/blocks || groups*blocks>std::numeric_limits<std::size_t>::max()/sizeof(IntegerRows8Block))throw std::overflow_error("integer packed size overflow");
    std::vector<IntegerRows8Block> result(groups*blocks);
    for(std::size_t r=0;r<rows_;++r)for(std::size_t b=0;b<blocks;++b){
        const auto* src=data_.bytes.data()+r*row_bytes_+b*(type()==8?34:type()==6?22:18);auto& dst=result[(r/8)*blocks+b];std::memcpy(&dst.scale[r%8],src,2);
        if(type()==8)for(int k=0;k<32;++k)std::memcpy(&dst.weights[k/4][r%8][k%4],src+2+k,1);
        else if(type()==6) {
            for(int k=0;k<32;++k){const int nibble=k<16?src[6+k]&15:src[6+k-16]>>4;const int hi=(src[2+k/8]>>(k%8))&1;dst.weights[k/4][r%8][k%4]=std::int8_t((nibble|(hi<<4))-16);}
        } else {constexpr std::int8_t lut[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
            for(int k=0;k<32;++k){auto byte=src[2+(k%16)];dst.weights[k/4][r%8][k%4]=lut[k<16?byte&15:byte>>4];}}

    }
    q8_rows8_=std::move(result);return true;
#else
    return false;
#endif
}
void Matrix::clear_q8_integer_rows8(){std::vector<IntegerRows8Block>().swap(q8_rows8_);}
std::size_t Matrix::q8_integer_rows8_bytes() const{return q8_rows8_.size()*sizeof(IntegerRows8Block);}
void Matrix::clear_q8_fp32_rows8(){std::vector<Rows8Block>().swap(rows8_);}
std::size_t Matrix::q8_fp32_rows8_bytes() const{return rows8_.size()*sizeof(Rows8Block);}
#ifdef ENGINE_TENSOR_X86
// Template keeps the private packed block type local to Matrix.
template<class Block>
__attribute__((target("avx2,fma")))
static void rows8_multiply(const Block* data,const float* x,float* y,std::size_t first,std::size_t count,std::size_t cols) {
    const auto blocks=cols/32,end=first+count;
    for(std::size_t group=first/8;group<end/8+(end%8!=0);++group) {
        auto sum=_mm256_setzero_ps();
        for(std::size_t b=0;b<blocks;++b){const auto& p=data[group*blocks+b];auto dot=_mm256_setzero_ps();
            for(int k=0;k<32;++k){const auto bytes=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k]));
                const auto values=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                dot=_mm256_fmadd_ps(values,_mm256_set1_ps(x[b*32+k]),dot);}
            alignas(32) float scales[8];
            for(int i=0;i<8;++i) scales[i]=fp16_to_fp32(reinterpret_cast<const std::uint8_t*>(&p.scale[i]));
            sum=_mm256_fmadd_ps(dot,_mm256_load_ps(scales),sum);
        }
        alignas(32)float tmp[8];_mm256_store_ps(tmp,sum);
        const auto begin=std::max(first,group*8),last=std::min(end,group*8+8);
        for(auto r=begin;r<last;++r)y[r-first]=tmp[r-group*8];
    }
}
template<class Block>
__attribute__((target("avx2,fma,f16c")))
static void rows8_multiply_f16c(const Block* data,const float* x,float* y,std::size_t first,std::size_t count,std::size_t cols) {
    const auto blocks=cols/32,end=first+count;
    for(std::size_t group=first/8;group<end/8+(end%8!=0);++group) {
        auto sum=_mm256_setzero_ps();
        for(std::size_t b=0;b<blocks;++b){const auto& p=data[group*blocks+b];auto dot=_mm256_setzero_ps();
            for(int k=0;k<32;++k){const auto bytes=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k]));
                const auto values=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                dot=_mm256_fmadd_ps(values,_mm256_set1_ps(x[b*32+k]),dot);}
            const auto half=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p.scale));
            sum=_mm256_fmadd_ps(dot,_mm256_cvtph_ps(half),sum);
        }
        alignas(32)float tmp[8];_mm256_store_ps(tmp,sum);
        const auto begin=std::max(first,group*8),last=std::min(end,group*8+8);
        for(auto r=begin;r<last;++r)y[r-first]=tmp[r-group*8];
    }
}
// Four independent dot chains hide FMA latency; reduction changes rounding.
template<class Block>
__attribute__((target("avx2,fma,f16c")))
static void rows8_multiply_four(const Block* data,const float* x,float* y,std::size_t first,std::size_t count,std::size_t cols) {
    const auto blocks=cols/32,end=first+count;
    for(std::size_t group=first/8;group<end/8+(end%8!=0);++group) {
        auto sum=_mm256_setzero_ps();
        for(std::size_t b=0;b<blocks;++b) {
            const auto& p=data[group*blocks+b];
            __m256 d0=_mm256_setzero_ps(),d1=d0,d2=d0,d3=d0;
            for(int k=0;k<32;k+=4) {
                d0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k+0])))),_mm256_set1_ps(x[b*32+k]),d0);
                d1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k+1])))),_mm256_set1_ps(x[b*32+k+1]),d1);
                d2=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k+2])))),_mm256_set1_ps(x[b*32+k+2]),d2);
                d3=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k+3])))),_mm256_set1_ps(x[b*32+k+3]),d3);
            }
            auto dot=_mm256_add_ps(_mm256_add_ps(d0,d1),_mm256_add_ps(d2,d3));
            sum=_mm256_fmadd_ps(dot,_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p.scale))),sum);
        }
        alignas(32) float tmp[8];_mm256_store_ps(tmp,sum);
        const auto begin=std::max(first,group*8),last=std::min(end,group*8+8);
        for(auto r=begin;r<last;++r)y[r-first]=tmp[r-group*8];
    }
}
// Eight rows in SIMD lanes; four adjacent quantized columns per lane.
// Activation values must be in [-127,127], including for -128 weights.
template<int N,class Block>
__attribute__((target("avx2,fma,f16c")))
static void integer_rows8_tile(const Block* data,const Q8ActivationBlock* x,float* y,
                               std::size_t first,std::size_t rows,std::size_t cols) {
    const auto blocks=cols/32,end=first+rows;const auto ones=_mm256_set1_epi16(1);
    for(std::size_t group=first/8;group<end/8+(end%8!=0);++group){
        __m256 total[N];for(int t=0;t<N;++t)total[t]=_mm256_setzero_ps();
        for(std::size_t b=0;b<blocks;++b){const auto& p=data[group*blocks+b];__m256i dot[N];for(int t=0;t<N;++t)dot[t]=_mm256_setzero_si256();
            for(int k=0;k<8;++k){const auto w=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.weights[k]));const auto aw=_mm256_abs_epi8(w);
                for(int t=0;t<N;++t){std::int32_t bits;std::memcpy(&bits,x[t*blocks+b].values+k*4,4);
                    const auto v=_mm256_set1_epi32(bits);
                    const auto pairs=_mm256_maddubs_epi16(aw,_mm256_sign_epi8(v,w));
                    dot[t]=_mm256_add_epi32(dot[t],_mm256_madd_epi16(pairs,ones));
                }
            }
            const auto scales=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p.scale)));
            for(int t=0;t<N;++t)total[t]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(dot[t]),_mm256_mul_ps(scales,_mm256_set1_ps(x[t*blocks+b].scale)),total[t]);
        }
        const auto begin=std::max(first,group*8),last=std::min(end,group*8+8);
        for(int t=0;t<N;++t){alignas(32)float tmp[8];_mm256_store_ps(tmp,total[t]);for(auto r=begin;r<last;++r)y[t*rows+r-first]=tmp[r-group*8];}
    }
}
// Match the original IQ4 integer kernel's eight lane accumulators and its
// sequential horizontal sum, avoiding quantization-boundary amplification.
template<int N,class Block>
__attribute__((target("avx2,fma,f16c")))
static void integer_rows8_exact_tile(const Block* data,const Q8ActivationBlock* x,float* y,
                                     std::size_t first,std::size_t rows,std::size_t cols) {
    const auto blocks=cols/32,end=first+rows;const auto ones=_mm256_set1_epi16(1);
    for(std::size_t group=first/8;group<end/8+(end%8!=0);++group){
        __m256 total[N][8];for(int t=0;t<N;++t)for(int k=0;k<8;++k)total[t][k]=_mm256_setzero_ps();
        for(std::size_t b=0;b<blocks;++b){const auto& p=data[group*blocks+b];
            const auto scale=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p.scale)));
            __m256 sc[N];for(int t=0;t<N;++t)sc[t]=_mm256_mul_ps(_mm256_set1_ps(x[t*blocks+b].scale),scale);
            for(int k=0;k<8;++k){const auto w=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.weights[k]));const auto aw=_mm256_abs_epi8(w);
                for(int t=0;t<N;++t){std::int32_t bits;std::memcpy(&bits,x[t*blocks+b].values+k*4,4);
                    const auto pairs=_mm256_maddubs_epi16(aw,_mm256_sign_epi8(_mm256_set1_epi32(bits),w));
                    const auto dot=_mm256_madd_epi16(pairs,ones);
                    total[t][k]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(dot),sc[t],total[t][k]);}
            }
        }
        const auto begin=std::max(first,group*8),last=std::min(end,group*8+8);
        for(int t=0;t<N;++t){auto sum=_mm256_setzero_ps();for(int k=0;k<8;++k)sum=_mm256_add_ps(sum,total[t][k]);
            alignas(32)float tmp[8];_mm256_store_ps(tmp,sum);for(auto r=begin;r<last;++r)y[t*rows+r-first]=tmp[r-group*8];}
    }
}
template<class Block>
__attribute__((target("avx2,fma,f16c")))
static void integer_rows8_exact(const Block* data,const Q8ActivationBlock* x,float* y,std::size_t first,std::size_t rows,std::size_t cols,std::size_t count){
    std::size_t t=0,blocks=cols/32;for(;count-t>=2;t+=2)integer_rows8_exact_tile<2>(data,x+t*blocks,y+t*rows,first,rows,cols);
    if(count-t)integer_rows8_exact_tile<1>(data,x+t*blocks,y+t*rows,first,rows,cols);
}
template<class Block>
__attribute__((target("avx2,fma,f16c")))
static void integer_rows8(const Block* data,const Q8ActivationBlock* x,float* y,std::size_t first,std::size_t rows,std::size_t cols,std::size_t count){
    std::size_t t=0,blocks=cols/32;for(;count-t>=8;t+=8)integer_rows8_tile<8>(data,x+t*blocks,y+t*rows,first,rows,cols);
    if(count-t>=4){integer_rows8_tile<4>(data,x+t*blocks,y+t*rows,first,rows,cols);t+=4;}
    if(count-t>=2){integer_rows8_tile<2>(data,x+t*blocks,y+t*rows,first,rows,cols);t+=2;}
    if(count-t)integer_rows8_tile<1>(data,x+t*blocks,y+t*rows,first,rows,cols);
}
#endif
void Matrix::multiply(const float* input, float* output) const { multiply_rows(input,output,0,rows_); }
void Matrix::multiply_rows_iq4_rows2(const float* input,float* output,std::size_t first,std::size_t count,bool f16c) const {
    if(type()!=20){multiply_rows(input,output,first,count,f16c);return;}
    if(first>rows_ || count>rows_-first)throw std::out_of_range("invalid matrix row range");
    if(!input || !output)throw std::invalid_argument("null matrix vector");
    if(!gemv_iq4_nl_rows2(data_.bytes.data()+first*row_bytes_,input,output,count,cols_))throw std::runtime_error("invalid IQ4 GEMV");
}
void Matrix::multiply_rows(const float* input,float* output,std::size_t first,std::size_t count,bool f16c) const {
    if(first>rows_ || count>rows_-first) throw std::out_of_range("invalid matrix row range");
    if (!input || !output) throw std::invalid_argument("null matrix vector");
#ifdef ENGINE_TENSOR_X86
    if(!rows8_.empty()){if(count){
        static const bool f16c=[](){__builtin_cpu_init();return bool(__builtin_cpu_supports("f16c"));}();
        if(f16c && rows8_f16c_ && rows8_four_)rows8_multiply_four(rows8_.data(),input,output,first,count,cols_);
        else if(f16c && rows8_f16c_)rows8_multiply_f16c(rows8_.data(),input,output,first,count,cols_);
        else rows8_multiply(rows8_.data(),input,output,first,count,cols_);
    }return;}
#endif
    const auto* p=data_.bytes.data()+first*row_bytes_;
    if(f16c && (type()==20 || type()==12 || type()==6 || type()==7)) {
        if(!gemv_fp32_f16c(type(),p,input,output,count,cols_))throw std::runtime_error("invalid f16c GEMV");
        return;
    }
    switch(data_.descriptor.type) {
    case 2: gemv_q4_0(p,input,output,count,cols_); return;
    case 8: gemv_q8_0(p,input,output,count,cols_); return;
    case 11: gemv_q3_k_scalar(p,input,output,count,cols_); return;
    case 20: gemv_iq4_nl(p,input,output,count,cols_); return;
    case 6: gemv_q5_0(p,input,output,count,cols_); return;
    case 7: gemv_q5_1(p,input,output,count,cols_); return;
    case 12: gemv_q4_k(p,input,output,count,cols_); return;
    case 13: gemv_q5_k(p,input,output,count,cols_); return;
    case 14: gemv_q6_k(p,input,output,count,cols_); return;
    default:
        const bool is_f32=data_.descriptor.type==0; const std::size_t elem=is_f32?4:2;
        for (std::size_t r=0;r<count;++r) {
            float sum=0;
            for (std::size_t c=0;c<cols_;++c) {
                const auto* v=p+r*row_bytes_+c*elem;
                sum += (is_f32?f32(v):fp16_to_fp32(v))*input[c];
            }
            output[r]=sum;
        }
    }
}
void Matrix::multiply_batch(const float* input,float* output,std::size_t count,bool rows2,bool f16c) const {
    if(!input || !output) throw std::invalid_argument("null matrix batch");
    if(count>std::numeric_limits<std::size_t>::max()/cols_ || count>std::numeric_limits<std::size_t>::max()/rows_)
        throw std::overflow_error("matrix batch too large");
    std::size_t t=0;
#ifdef ENGINE_BATCH_AUDIT
    BatchDispatchCounts* audit=(batch_audit && type()<32)?&batch_audit->by_type[type()]:nullptr;
    if(audit)++audit->calls;
#endif
    if(rows2 && (type()==20 || type()==12)) for(;t+3<count;t+=4) {
#ifdef ENGINE_BATCH_AUDIT
        if(audit)audit->n4+=4;
#endif
        if(!gemm4_fp32_rows2(type(),data_.bytes.data(),input+t*cols_,output+t*rows_,rows_,cols_)) throw std::runtime_error("invalid rows2 GEMM");
    }
    if(data_.descriptor.type==20 || data_.descriptor.type==12 || data_.descriptor.type==6 || data_.descriptor.type==7) for(;t+7<count;t+=8) {
#ifdef ENGINE_BATCH_AUDIT
        if(audit)audit->n8+=8;
#endif
        auto fn=data_.descriptor.type==20?gemm8_iq4_nl:data_.descriptor.type==12?gemm8_q4_k:data_.descriptor.type==6?gemm8_q5_0:gemm8_q5_1;
        if(!(f16c ? gemm8_fp32_f16c(type(),data_.bytes.data(),input+t*cols_,output+t*rows_,rows_,cols_) : fn(data_.bytes.data(),input+t*cols_,output+t*rows_,rows_,cols_))) throw std::runtime_error("invalid quantized GEMM8");
    }
    if(data_.descriptor.type==20 || data_.descriptor.type==12 || data_.descriptor.type==6 || data_.descriptor.type==7) for(;t+3<count;t+=4) {
#ifdef ENGINE_BATCH_AUDIT
        if(audit)audit->n4+=4;
#endif
        auto fn=data_.descriptor.type==20?gemm4_iq4_nl:data_.descriptor.type==12?gemm4_q4_k:data_.descriptor.type==6?gemm4_q5_0:gemm4_q5_1;
        if(!fn(data_.bytes.data(),input+t*cols_,output+t*rows_,rows_,cols_)) throw std::runtime_error("invalid quantized GEMM");
    }
    if(data_.descriptor.type==20 || data_.descriptor.type==12 || data_.descriptor.type==6 || data_.descriptor.type==7) for(;t+1<count;t+=2) {
#ifdef ENGINE_BATCH_AUDIT
        if(audit)audit->n2+=2;
#endif
        auto fn=data_.descriptor.type==20 ? gemv2_iq4_nl : data_.descriptor.type==12 ? gemv2_q4_k : data_.descriptor.type==6 ? gemv2_q5_0 : gemv2_q5_1;
        if(!fn(data_.bytes.data(),input+t*cols_,output+t*rows_,rows_,cols_)) throw std::runtime_error("invalid quantized batch");
    }
#ifdef ENGINE_BATCH_AUDIT
    if(audit)audit->n1+=count-t;
#endif
    for(;t<count;++t) multiply(input+t*cols_,output+t*rows_);
}
void Matrix::multiply_q8(const Q8ActivationBlock* packed,float* output,std::size_t count) const {
    multiply_q8_rows(packed,output,count,0,rows_);
}
void Matrix::multiply_q8_rows(const Q8ActivationBlock* packed,float* output,std::size_t count,std::size_t first_row,std::size_t row_count) const {
    if(first_row>rows_ || row_count>rows_-first_row || !supports_q8_activations()) throw std::invalid_argument("invalid Q8 row range");
#ifdef ENGINE_TENSOR_X86
    if(!q8_rows8_.empty()) {
        if((count && cols_ && !packed) || (count && row_count && !output) || (row_count && count>std::numeric_limits<std::size_t>::max()/row_count) || (cols_/32 && count>std::numeric_limits<std::size_t>::max()/(cols_/32)))throw std::invalid_argument("invalid packed Q8 GEMM");
        if(count && row_count){if(type()==20 || type()==6)integer_rows8_exact(q8_rows8_.data(),packed,output,first_row,row_count,cols_,count);
            else integer_rows8(q8_rows8_.data(),packed,output,first_row,row_count,cols_,count);}
        return;
    }
#endif
    const auto rowbytes=rows_?data_.bytes.size()/rows_:0;
    if(!gemm_q8_activations(type(),data_.bytes.data()+first_row*rowbytes,packed,output,row_count,cols_,count,q4k_scale_cache_))
        throw std::invalid_argument("unsupported or invalid Q8 activation GEMM");
}
void Matrix::row(std::size_t index, float* output) const {
    if (index>=rows_ || !output) throw std::out_of_range("invalid tensor row");
    const auto* p=data_.bytes.data()+index*row_bytes_;
    const auto type=data_.descriptor.type;
    if (type==0 || type==1) {
        const auto elem=type==0?4u:2u;
        for (std::size_t i=0;i<cols_;++i) output[i]=type==0?f32(p+i*elem):fp16_to_fp32(p+i*elem);
    } else if (type==8) {
        for (std::size_t b=0;b<cols_/32;++b) {
            const auto* q=p+b*34; const auto scale=fp16_to_fp32(q);
            for (std::size_t j=0;j<32;++j) output[b*32+j]=scale*(q[j+2]<128?int(q[j+2]):int(q[j+2])-256);
        }
    } else if (type==2) {
        for (std::size_t b=0;b<cols_/32;++b) {
            const auto* q=p+b*18; const auto scale=fp16_to_fp32(q);
            for (std::size_t j=0;j<16;++j) {
                output[b*32+j]=scale*(int(q[j+2]&15)-8);
                output[b*32+j+16]=scale*(int(q[j+2]>>4)-8);
            }
        }
    } else if (type==6 || type==7 || type==20) {
        const auto bytes=type==6?22u:type==7?24u:18u;
        for (std::size_t b=0;b<cols_/32;++b) dequant_32_block(type,p+b*bytes,output+b*32);
    } else if (type==12 || type==13 || type==14) {
        const auto bytes=type==12?144u:type==13?176u:210u;
        for (std::size_t b=0;b<cols_/256;++b) dequant_k_block(type,p+b*bytes,output+b*256);
    } else {
        for (std::size_t b=0;b<cols_/256;++b) {
            const auto* q=p+b*110; const auto* scales=q+96; const float d=fp16_to_fp32(q+108);
            for (std::size_t j=0;j<256;++j) {
                const auto group=j/16;
                const int scale=int(((scales[group%8]>>(group<8?0:4))&15) | (((scales[8+group%4]>>(2*(group/4)))&3)<<4))-32;
                const auto half=j/128, local=j%128, chunk=local/32, lane=local%32;
                const int v=int((q[32+half*32+lane]>>(2*chunk))&3) - ((q[lane]&(1u<<(half*4+chunk)))?0:4);
                output[b*256+j]=d*scale*v;
            }
        }
    }
}
}
