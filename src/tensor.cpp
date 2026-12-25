#include "engine/tensor.h"
#include "engine/cpu.h"
#include "engine/quant.h"
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <algorithm>
#include <mutex>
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
Matrix::Matrix(gguf::TensorData data) : Matrix(std::move(data),nullptr,0) {}
Matrix::Matrix(gguf::TensorData data,std::shared_ptr<ExpertFileCache> cache,std::uint64_t absolute_offset)
    :data_(std::move(data)),file_cache_(std::move(cache)),file_offset_(absolute_offset) {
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
        case 11: block=256; bytes=110; break; case 23: block=256; bytes=136; break;
        case 12: block=256; bytes=144; break; case 13: block=256; bytes=176; break;
        case 14: block=256; bytes=210; break; case 143: block=128; bytes=28; break;
        default: throw std::invalid_argument("unsupported matrix tensor type"); }
    if (cols_ % block || cols_/block > std::numeric_limits<std::size_t>::max()/bytes)
        throw std::invalid_argument("invalid matrix row size");
    row_bytes_=cols_/block*bytes;
    if(file_cache_ && d.byte_size>std::numeric_limits<std::uint64_t>::max()-file_offset_)
        throw std::invalid_argument("file-backed matrix offset overflow");
    if (rows_ > std::numeric_limits<std::size_t>::max()/row_bytes_ ||
        d.byte_size != rows_*row_bytes_ ||
        (file_cache_ ? !data_.bytes.empty() : data_.bytes.size() != rows_*row_bytes_))
        throw std::invalid_argument("tensor byte size does not match shape");
}
bool Matrix::prefetch_rows(std::size_t first,std::size_t count,bool priority) const {
    if(first>rows_ || count>rows_-first || !count)throw std::out_of_range("invalid prefetch row range");
    return file_cache_ && file_cache_->prefetch(file_offset_+first*row_bytes_,count*row_bytes_,priority);
}
std::size_t Matrix::column_block() const {
    const auto t=type();return t==143?128:((t>=11 && t<=14) || t==23)?256:(t==2 || t==6 || t==7 || t==8 || t==20)?32:1;
}
void Matrix::prefetch_column_rows(std::size_t first,std::size_t rows,std::size_t col,std::size_t columns,bool priority) const {
    const auto block=column_block();
    if(first>rows_ || rows>rows_-first || !rows || col>cols_ || columns>cols_-col || !columns || col%block || columns%block)
        throw std::out_of_range("invalid matrix column prefetch");
    if(!file_cache_)return;
    const auto block_bytes=row_bytes_/(cols_/block),slice_bytes=columns/block*block_bytes,start=col/block*block_bytes;
    for(std::size_t r=0;r<rows;++r)file_cache_->prefetch(file_offset_+(first+r)*row_bytes_+start,slice_bytes,priority);
}
void Matrix::multiply_batch_column_rows(const float* input,float* output,std::size_t batch,
    std::size_t first,std::size_t rows,std::size_t col,std::size_t columns,bool priority) const {
    const auto block=column_block();
    if(first>rows_ || rows>rows_-first || !rows || col>cols_ || columns>cols_-col || !columns || col%block || columns%block)
        throw std::out_of_range("invalid matrix column slice");
    if(!input || !output)throw std::invalid_argument("null matrix column slice");
    const auto block_bytes=row_bytes_/(cols_/block),slice_bytes=columns/block*block_bytes,start_bytes=col/block*block_bytes;
    if(rows>std::numeric_limits<std::size_t>::max()/slice_bytes)throw std::overflow_error("matrix slice overflow");
    gguf::TensorData slice;slice.descriptor=data_.descriptor;slice.descriptor.dimensions={columns,rows};slice.descriptor.byte_size=rows*slice_bytes;
    slice.bytes.resize(rows*slice_bytes);
    for(std::size_t r=0;r<rows;++r){
        const auto off=(first+r)*row_bytes_+start_bytes;
        if(file_cache_)file_cache_->read_into(file_offset_+off,slice_bytes,slice.bytes.data()+r*slice_bytes,priority);
        else std::copy_n(data_.bytes.data()+off,slice_bytes,slice.bytes.data()+r*slice_bytes);
    }
    Matrix part(std::move(slice));part.set_q4k_scale_cache(q4k_scale_cache_);part.multiply_batch(input,output,batch);
}
void Matrix::multiply_q8_column_rows(const Q8ActivationBlock* input,float* output,std::size_t batch,
    std::size_t first,std::size_t rows,std::size_t col,std::size_t columns,bool priority) const {
    const auto block=column_block();
    if(!supports_q8_activations() || first>rows_ || rows>rows_-first || !rows || col>cols_ ||
       columns>cols_-col || !columns || col%block || columns%block)
        throw std::out_of_range("invalid Q8 matrix column slice");
    if(!input || !output)throw std::invalid_argument("null Q8 matrix column slice");
    const auto block_bytes=row_bytes_/(cols_/block),slice_bytes=columns/block*block_bytes,start_bytes=col/block*block_bytes;
    if(rows>std::numeric_limits<std::size_t>::max()/slice_bytes)throw std::overflow_error("Q8 matrix slice overflow");
    gguf::TensorData slice;slice.descriptor=data_.descriptor;slice.descriptor.dimensions={columns,rows};slice.descriptor.byte_size=rows*slice_bytes;
    slice.bytes.resize(rows*slice_bytes);
    for(std::size_t r=0;r<rows;++r){const auto off=(first+r)*row_bytes_+start_bytes;
        if(file_cache_)file_cache_->read_into(file_offset_+off,slice_bytes,slice.bytes.data()+r*slice_bytes,priority);
        else std::copy_n(data_.bytes.data()+off,slice_bytes,slice.bytes.data()+r*slice_bytes);
    }
    Matrix part(std::move(slice));part.set_q4k_scale_cache(q4k_scale_cache_);part.multiply_q8(input,output,batch);
}
void Matrix::multiply_q8_split_rows(const Q8ActivationBlock* input,float* output,std::size_t batch,
    std::size_t first,std::size_t rows,std::size_t split) const {
    const auto block=column_block();
    if(!supports_q8_activations() || first>rows_ || rows>rows_-first || !rows ||
       !split || split>=cols_ || split%block)
        throw std::out_of_range("invalid Q8 split matrix rows");
    if((batch && !input) || (batch && !output) || batch>std::numeric_limits<std::size_t>::max()/rows ||
       (cols_/32 && batch>std::numeric_limits<std::size_t>::max()/(cols_/32)))
        throw std::invalid_argument("invalid Q8 split input");
    if(!batch)return;
    constexpr std::size_t tile_limit=64;
    const auto block_bytes=row_bytes_/(cols_/block),top_bytes=(split/block)*block_bytes,bottom_bytes=row_bytes_-top_bytes;
    for(std::size_t begin=0;begin<rows;begin+=tile_limit){const auto nr=std::min(tile_limit,rows-begin);
        if(nr>std::numeric_limits<std::size_t>::max()/row_bytes_)throw std::overflow_error("Q8 split tile overflow");
        gguf::TensorData tile;tile.descriptor=data_.descriptor;tile.descriptor.dimensions={cols_,nr};
        tile.descriptor.byte_size=nr*row_bytes_;tile.bytes.resize(nr*row_bytes_);
        for(std::size_t r=0;r<nr;++r){const auto off=(first+begin+r)*row_bytes_;auto* dst=tile.bytes.data()+r*row_bytes_;
            if(file_cache_){file_cache_->read_into(file_offset_+off,top_bytes,dst,true);
                file_cache_->read_into(file_offset_+off+top_bytes,bottom_bytes,dst+top_bytes,false,false);}
            else std::copy_n(data_.bytes.data()+off,row_bytes_,dst);
        }
        Matrix part(std::move(tile));part.set_q4k_scale_cache(q4k_scale_cache_);
        std::vector<float> tmp(batch*nr);part.multiply_q8(input,tmp.data(),batch);
        for(std::size_t t=0;t<batch;++t)std::copy_n(tmp.data()+t*nr,nr,output+t*rows+begin);
    }
}
bool Matrix::prepare_q8_fp32_rows8() {
    if(file_cache_)return false;
#ifdef ENGINE_TENSOR_X86
    if(type()!=8 || !cpu_features().avx2 || !cpu_features().fma)return false;
    if(rows8_)return true;
    const auto groups=rows_/8+(rows_%8!=0),blocks=cols_/32;
    if(groups>std::numeric_limits<std::size_t>::max()/blocks || groups*blocks>std::numeric_limits<std::size_t>::max()/sizeof(Rows8Block))throw std::overflow_error("packed head size overflow");
    // Only live matrices retain a layout. Weak entries avoid a process-wide
    // memory cache and are swept on every preparation. Full byte verification
    // prevents stale data and hash collisions; layout is process-local.
    struct Entry { std::size_t rows,cols; std::weak_ptr<const std::vector<Rows8Block>> value; };
    static std::mutex mutex;
    static std::vector<Entry> entries;
    std::lock_guard<std::mutex> lock(mutex);
    for(auto it=entries.begin();it!=entries.end();) {
        auto candidate=it->value.lock();
        if(!candidate){it=entries.erase(it);continue;}
        if(it->rows==rows_ && it->cols==cols_) {
            bool equal=true;
            for(std::size_t r=0;r<rows_ && equal;++r)for(std::size_t b=0;b<blocks && equal;++b) {
                const auto* p=data_.bytes.data()+r*row_bytes_+b*34;
                const auto& block=(*candidate)[(r/8)*blocks+b];
                if(std::memcmp(&block.scale[r%8],p,2)!=0){equal=false;break;}
                for(std::size_t k=0;k<32;++k)if(std::memcmp(&block.weights[k][r%8],p+2+k,1)!=0){equal=false;break;}
            }
            if(equal){rows8_=std::move(candidate);return true;}
        }
        ++it;
    }
    auto result=std::make_shared<std::vector<Rows8Block>>(groups*blocks);
    for(std::size_t r=0;r<rows_;++r)for(std::size_t b=0;b<blocks;++b){
        const auto* p=data_.bytes.data()+r*row_bytes_+b*34;auto& dst=(*result)[(r/8)*blocks+b];std::memcpy(&dst.scale[r%8],p,2);
        for(int k=0;k<32;++k)std::memcpy(&dst.weights[k][r%8],p+2+k,1);
    }
    entries.push_back({rows_,cols_,result});rows8_=std::move(result);return true;
#else
    return false;
#endif
}
bool Matrix::prepare_q8_integer_rows8() {
    if(file_cache_)return false;
#ifdef ENGINE_TENSOR_X86
    if((type()!=8 && type()!=20 && type()!=6) || !cpu_features().avx2 || !cpu_features().fma || !cpu_features().f16c)return false;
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
void Matrix::clear_q8_fp32_rows8(){rows8_.reset();}
std::size_t Matrix::q8_fp32_rows8_bytes() const{return rows8_?rows8_->size()*sizeof(Rows8Block):0;}
#ifdef ENGINE_TENSOR_X86
// Keep reduction order and conversion policy explicit while sharing loop and
// slicing logic. F16C is isolated in a separately targeted helper so the
// software-conversion instantiation remains safe on AVX2 CPUs without F16C.
__attribute__((target("avx2,f16c")))
static __m256 rows8_scale_f16c(const std::uint16_t* scale){
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(scale)));
}
template<bool F16C,bool FOUR,class Block>
__attribute__((target("avx2,fma")))
static void rows8_multiply(const Block* data,const float* x,float* y,std::size_t first,std::size_t count,std::size_t cols) {
    const auto blocks=cols/32,end=first+count;
    for(std::size_t group=first/8;group<end/8+(end%8!=0);++group){
        auto sum=_mm256_setzero_ps();
        for(std::size_t b=0;b<blocks;++b){const auto& p=data[group*blocks+b];auto dot=_mm256_setzero_ps();
            if constexpr(FOUR){__m256 d0=dot,d1=dot,d2=dot,d3=dot;
                for(int k=0;k<32;k+=4){
                    d0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k])))),_mm256_set1_ps(x[b*32+k]),d0);
                    d1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k+1])))),_mm256_set1_ps(x[b*32+k+1]),d1);
                    d2=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k+2])))),_mm256_set1_ps(x[b*32+k+2]),d2);
                    d3=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k+3])))),_mm256_set1_ps(x[b*32+k+3]),d3);
                }dot=_mm256_add_ps(_mm256_add_ps(d0,d1),_mm256_add_ps(d2,d3));
            }else for(int k=0;k<32;++k){const auto bytes=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k]));
                dot=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)),_mm256_set1_ps(x[b*32+k]),dot);}
            __m256 scales;
            if constexpr(F16C)scales=rows8_scale_f16c(p.scale);
            else {alignas(32) float temp[8];for(int i=0;i<8;++i)temp[i]=fp16_to_fp32(reinterpret_cast<const std::uint8_t*>(&p.scale[i]));scales=_mm256_load_ps(temp);}
            sum=_mm256_fmadd_ps(dot,scales,sum);
        }
        alignas(32)float tmp[8];_mm256_store_ps(tmp,sum);
        const auto begin=std::max(first,group*8),last=std::min(end,group*8+8);
        for(auto r=begin;r<last;++r)y[r-first]=tmp[r-group*8];
    }
}
// Four token vectors against the existing eight-row FP32 Q8 layout.
template<class Block>
__attribute__((target("avx2,fma,f16c")))
static void rows8_batch4(const Block* data,const float* x,float* const y[4],std::size_t first,std::size_t count,std::size_t cols) {
    const auto blocks=cols/32,end=first+count;
    for(std::size_t group=first/8;group<end/8+(end%8!=0);++group) {
        __m256 total[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(std::size_t b=0;b<blocks;++b) {
            const auto& p=data[group*blocks+b];
            __m256 dot[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
            for(int k=0;k<32;++k) {
                const auto q=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k]))));
                for(int t=0;t<4;++t)dot[t]=_mm256_fmadd_ps(q,_mm256_set1_ps(x[t*cols+b*32+k]),dot[t]);
            }
            const auto scale=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p.scale)));
            for(int t=0;t<4;++t)total[t]=_mm256_fmadd_ps(dot[t],scale,total[t]);
        }
        const auto begin=std::max(first,group*8),last=std::min(end,group*8+8);
        for(int t=0;t<4;++t){alignas(32) float tmp[8];_mm256_store_ps(tmp,total[t]);for(auto r=begin;r<last;++r)y[t][r-first]=tmp[r-group*8];}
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
#ifdef ENGINE_TENSOR_X86
__attribute__((target("avx2,fma")))
static void f32_gemv(const std::uint8_t* weights,const float* input,float* output,std::size_t rows,std::size_t cols){
    for(std::size_t r=0;r<rows;++r){__m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;std::size_t c=0;
        for(;cols-c>=32;c+=32){__m256 w0,w1,w2,w3;const auto* p=weights+(r*cols+c)*4;
            std::memcpy(&w0,p,32);std::memcpy(&w1,p+32,32);std::memcpy(&w2,p+64,32);std::memcpy(&w3,p+96,32);
            s0=_mm256_fmadd_ps(w0,_mm256_loadu_ps(input+c),s0);s1=_mm256_fmadd_ps(w1,_mm256_loadu_ps(input+c+8),s1);
            s2=_mm256_fmadd_ps(w2,_mm256_loadu_ps(input+c+16),s2);s3=_mm256_fmadd_ps(w3,_mm256_loadu_ps(input+c+24),s3);
        }
        s0=_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3));alignas(32) float lanes[8];_mm256_store_ps(lanes,s0);float sum=0;for(float lane:lanes)sum+=lane;
        for(;c<cols;++c)sum+=f32(weights+(r*cols+c)*4)*input[c];output[r]=sum;
    }
}
__attribute__((target("avx2,fma,f16c")))
static void f16_gemv_f16c(const std::uint8_t* weights, const float* input, float* output,
                          std::size_t rows, std::size_t cols) {
    // Zen 3 baseline: 4 independent YMM accumulators hide the 4-cycle FMA latency
    // and saturate dual 256-bit FMA + F16C units (32 FP16 weights per iteration).
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* row = weights + r * cols * 2;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        std::size_t c = 0;
        for (; c + 32 <= cols; c += 32) {
            const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + c * 2)));
            const __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + (c + 8) * 2)));
            const __m256 w2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + (c + 16) * 2)));
            const __m256 w3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + (c + 24) * 2)));
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(input + c), a0);
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(input + c + 8), a1);
            a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(input + c + 16), a2);
            a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(input + c + 24), a3);
        }
        a0 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        for (; c + 8 <= cols; c += 8) {
            const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + c * 2)));
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(input + c), a0);
        }
        const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
        const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        float sum = _mm_cvtss_f32(s1);
        for (; c < cols; ++c) sum += fp16_to_fp32(row + c * 2) * input[c];
        output[r] = sum;
    }
}
__attribute__((target("avx2,fma,f16c")))
static void f16_gemm4_f16c(const std::uint8_t* weights, const float* input, float* output,
                           std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* row = weights + r * cols * 2;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        std::size_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256 w = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + c * 2)));
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(input + c), a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(input + cols + c), a1);
            a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(input + 2 * cols + c), a2);
            a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(input + 3 * cols + c), a3);
        }
        const __m256 accs[4] = {a0, a1, a2, a3};
        for (std::size_t t = 0; t < 4; ++t) {
            const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(accs[t]), _mm256_extractf128_ps(accs[t], 1));
            const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            float sum = _mm_cvtss_f32(s1);
            for (std::size_t j = c; j < cols; ++j) sum += fp16_to_fp32(row + j * 2) * input[t * cols + j];
            output[t * rows + r] = sum;
        }
    }
}
static bool can_f32_avx(){return cpu_features().avx2 && cpu_features().fma;}
static bool can_f16_f16c(){return cpu_features().avx2 && cpu_features().fma && cpu_features().f16c;}
#endif
void Matrix::multiply(const float* input, float* output) const { multiply_rows(input,output,0,rows_); }
void Matrix::multiply_rows(const float* input,float* output,std::size_t first,std::size_t count,bool f16c) const {
    if(file_cache_){
        if(first>rows_ || count>rows_-first)throw std::out_of_range("invalid matrix row range");
        if(!input || !output)throw std::invalid_argument("null matrix vector");
        if(count)multiply_batch_rows(input,output,1,first,count,f16c?BatchConversion::F16C:BatchConversion::Default);return;
    }
    if(first>rows_ || count>rows_-first) throw std::out_of_range("invalid matrix row range");
    if (!input || !output) throw std::invalid_argument("null matrix vector");
#ifdef ENGINE_TENSOR_X86
    if(bool(rows8_)){if(count){
        const bool f16c=cpu_features().f16c;
        if(f16c && rows8_four_)rows8_multiply<true,true>(rows8_->data(),input,output,first,count,cols_);
        else if(f16c)rows8_multiply<true,false>(rows8_->data(),input,output,first,count,cols_);
        else rows8_multiply<false,false>(rows8_->data(),input,output,first,count,cols_);
    }return;}
#endif
    const auto* p=data_.bytes.data()+first*row_bytes_;
#ifdef ENGINE_TENSOR_X86
    if(type()==0 && cols_>=32 && can_f32_avx()){f32_gemv(p,input,output,count,cols_);return;}
    if(type()==1 && cols_>=8 && can_f16_f16c()){f16_gemv_f16c(p,input,output,count,cols_);return;}
#endif
    // Q5 projection scales are converted for every block. On F16C CPUs use
    // the existing FP32-activation kernel with hardware half conversion;
    // unsupported CPUs retain the ordinary AVX2/scalar dispatch below.
    if((f16c || ((type()==6 || type()==7) && cpu_features().f16c)) &&
       (type()==20 || type()==12 || type()==6 || type()==7)) {
        if(!gemv_fp32_f16c(type(),p,input,output,count,cols_))throw std::runtime_error("invalid f16c GEMV");
        return;
    }
    switch(data_.descriptor.type) {
    case 2: gemv_q4_0(p,input,output,count,cols_); return;
    case 8: gemv_q8_0(p,input,output,count,cols_); return;
    case 11: gemv_q3_k(p,input,output,count,cols_); return;
    case 23: gemv_iq4_xs(p,input,output,count,cols_); return;
    case 20: gemv_iq4_nl(p,input,output,count,cols_); return;
    case 6: gemv_q5_0(p,input,output,count,cols_); return;
    case 7: gemv_q5_1(p,input,output,count,cols_); return;
    case 12: gemv_q4_k(p,input,output,count,cols_); return;
    case 13: gemv_q5_k(p,input,output,count,cols_); return;
    case 14: gemv_q6_k(p,input,output,count,cols_); return;
    case 143: if(!gemv_ptq1_0(p,input,output,count,cols_))throw std::runtime_error("invalid PTQ1_0 GEMV"); return;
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
#ifdef ENGINE_TENSOR_X86
// Four independent token dots reuse each loaded weight vector; no packed copy.
// GGUF F32 is little-endian and x86 is little-endian. memcpy avoids aliasing
// and alignment assumptions for the byte-backed weight storage.
__attribute__((target("avx2,fma")))
static void f32_gemm4(const std::uint8_t* weights,const float* input,float* output,std::size_t rows,std::size_t cols) {
    for(std::size_t r=0;r<rows;++r){
        __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0;std::size_t c=0;
        for(;cols-c>=8;c+=8){__m256 w;std::memcpy(&w,weights+(r*cols+c)*4,32);
            a0=_mm256_fmadd_ps(w,_mm256_loadu_ps(input+c),a0);
            a1=_mm256_fmadd_ps(w,_mm256_loadu_ps(input+cols+c),a1);
            a2=_mm256_fmadd_ps(w,_mm256_loadu_ps(input+2*cols+c),a2);
            a3=_mm256_fmadd_ps(w,_mm256_loadu_ps(input+3*cols+c),a3);
        }
        alignas(32) float lanes[4][8];_mm256_store_ps(lanes[0],a0);_mm256_store_ps(lanes[1],a1);_mm256_store_ps(lanes[2],a2);_mm256_store_ps(lanes[3],a3);
        for(std::size_t t=0;t<4;++t){float sum=0;for(float x:lanes[t])sum+=x;for(std::size_t j=c;j<cols;++j)sum+=f32(weights+(r*cols+j)*4)*input[t*cols+j];output[t*rows+r]=sum;}
    }
}
// Four FP32 token dots share Q8_0 signed-byte conversion and scale loads.
__attribute__((target("avx2,fma")))
static void q8_f32_gemm4(const std::uint8_t* weights,const float* input,float* output,std::size_t rows,std::size_t cols,std::size_t stride) {
    const auto blocks=cols/32;
    for(std::size_t r=0;r<rows;++r) {
        __m256 sums[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=weights+(r*blocks+b)*34;const __m256 scale=_mm256_set1_ps(fp16_to_fp32(p));
            for(std::size_t g=0;g<4;++g) {
                const auto bytes=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p+2+g*8));
                const auto w=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)),scale);
                for(std::size_t t=0;t<4;++t)sums[t]=_mm256_fmadd_ps(w,_mm256_loadu_ps(input+t*cols+b*32+g*8),sums[t]);
            }
        }
        alignas(32) float lanes[8];for(std::size_t t=0;t<4;++t) {
            _mm256_store_ps(lanes,sums[t]);float sum=0;for(float v:lanes)sum+=v;output[t*stride+r]=sum;
        }
    }
}
// Two rows share four activation loads. F16C is dispatched only on supported CPUs.
__attribute__((target("avx2,fma,f16c")))
static void q8_f32_gemm4_f16c(const std::uint8_t* weights,const float* input,float* output,std::size_t rows,std::size_t cols,std::size_t stride) {
    const auto blocks=cols/32,rowbytes=blocks*34;std::size_t r=0;
    for(;r+1<rows;r+=2) {
        __m256 s0[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        __m256 s1[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=weights+r*rowbytes+b*34;const auto* q=p+rowbytes;
            std::uint16_t ph,qh;std::memcpy(&ph,p,2);std::memcpy(&qh,q,2);
            const auto ps=_mm256_set1_ps(_cvtsh_ss(ph)),qs=_mm256_set1_ps(_cvtsh_ss(qh));
            for(std::size_t g=0;g<4;++g) {
                const auto a=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p+2+g*8));
                const auto bq=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q+2+g*8));
                const auto w0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a)),ps);
                const auto w1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bq)),qs);
                for(std::size_t t=0;t<4;++t) {
                    const auto x=_mm256_loadu_ps(input+t*cols+b*32+g*8);
                    s0[t]=_mm256_fmadd_ps(w0,x,s0[t]);s1[t]=_mm256_fmadd_ps(w1,x,s1[t]);
                }
            }
        }
        alignas(32) float lanes[8];for(std::size_t t=0;t<4;++t) {
            _mm256_store_ps(lanes,s0[t]);float a=0;for(float v:lanes)a+=v;
            _mm256_store_ps(lanes,s1[t]);float b=0;for(float v:lanes)b+=v;
            output[t*stride+r]=a;output[t*stride+r+1]=b;
        }
    }
    if(r<rows)q8_f32_gemm4(weights+r*rowbytes,input,output+r,1,cols,stride);
}
// Q6_K nibble/high-bit expansion is shared across four FP32 token dots.
__attribute__((target("avx2,fma")))
static void q6_f32_gemm4(const std::uint8_t* weights,const float* input,float* output,std::size_t rows,std::size_t cols,std::size_t stride) {
    const auto blocks=cols/256;const auto mask15=_mm256_set1_epi8(15),mask3=_mm256_set1_epi8(3);
    for(std::size_t r=0;r<rows;++r) {
        __m256 sums[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=weights+(r*blocks+b)*210;const float d=fp16_to_fp32(p+208);
            for(std::size_t g=0;g<8;++g) {
                const auto half=g/4,part=g%4;
                auto lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+half*64+(part%2)*32));
                if(part>=2)lo=_mm256_srli_epi16(lo,4);
                lo=_mm256_and_si256(lo,mask15);
                auto hi=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+128+half*32));
                hi=_mm256_and_si256(_mm256_srlv_epi32(hi,_mm256_set1_epi32(int(2*part))),mask3);
                const auto q=_mm256_sub_epi8(_mm256_or_si256(lo,_mm256_slli_epi16(hi,4)),_mm256_set1_epi8(32));
                const auto* scales=p+192+half*8+part*2;
                const int s0=scales[0]<128?scales[0]:int(scales[0])-256,s1=scales[1]<128?scales[1]:int(scales[1])-256;
                const auto low=_mm256_castsi256_si128(q),high=_mm256_extracti128_si256(q,1);
                for(int k=0;k<4;++k) {
                    auto lane=k<2?low:high;if(k%2)lane=_mm_srli_si128(lane,8);
                    const auto w=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lane)),_mm256_set1_ps(d*(k<2?s0:s1)));
                    const auto base=b*256+g*32+8*k;
                    for(std::size_t t=0;t<4;++t)sums[t]=_mm256_fmadd_ps(w,_mm256_loadu_ps(input+t*cols+base),sums[t]);
                }
            }
        }
        alignas(32) float lanes[8];for(std::size_t t=0;t<4;++t) {
            _mm256_store_ps(lanes,sums[t]);float sum=0;for(float v:lanes)sum+=v;output[t*stride+r]=sum;
        }
    }
}
// Q6_K nibble/high-bit expansion is shared across four FP32 token dots (F16C scale).
__attribute__((target("avx2,fma,f16c")))
static void q6_f32_gemm4_f16c(const std::uint8_t* weights,const float* input,float* output,std::size_t rows,std::size_t cols,std::size_t stride) {
    const auto blocks=cols/256;const auto mask15=_mm256_set1_epi8(15),mask3=_mm256_set1_epi8(3);
    for(std::size_t r=0;r<rows;++r) {
        __m256 sums[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=weights+(r*blocks+b)*210;
            std::uint16_t dh;std::memcpy(&dh,p+208,2);const float d=_cvtsh_ss(dh);
            for(std::size_t g=0;g<8;++g) {
                const auto half=g/4,part=g%4;
                auto lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+half*64+(part%2)*32));
                if(part>=2)lo=_mm256_srli_epi16(lo,4);
                lo=_mm256_and_si256(lo,mask15);
                auto hi=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+128+half*32));
                hi=_mm256_and_si256(_mm256_srlv_epi32(hi,_mm256_set1_epi32(int(2*part))),mask3);
                const auto q=_mm256_sub_epi8(_mm256_or_si256(lo,_mm256_slli_epi16(hi,4)),_mm256_set1_epi8(32));
                const auto* scales=p+192+half*8+part*2;
                const int s0=scales[0]<128?scales[0]:int(scales[0])-256,s1=scales[1]<128?scales[1]:int(scales[1])-256;
                const auto low=_mm256_castsi256_si128(q),high=_mm256_extracti128_si256(q,1);
                for(int k=0;k<4;++k) {
                    auto lane=k<2?low:high;if(k%2)lane=_mm_srli_si128(lane,8);
                    const auto w=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lane)),_mm256_set1_ps(d*(k<2?s0:s1)));
                    const auto base=b*256+g*32+8*k;
                    for(std::size_t t=0;t<4;++t)sums[t]=_mm256_fmadd_ps(w,_mm256_loadu_ps(input+t*cols+base),sums[t]);
                }
            }
        }
        alignas(32) float lanes[8];for(std::size_t t=0;t<4;++t) {
            _mm256_store_ps(lanes,sums[t]);float sum=0;for(float v:lanes)sum+=v;output[t*stride+r]=sum;
        }
    }
}
#endif
bool Matrix::multiply_batch4_q8_rows_strided(const float* input,float* output,std::size_t first,std::size_t count,std::size_t stride) const {
    if(file_cache_)return false;
    if(first>rows_ || count>rows_-first || stride<count)throw std::out_of_range("invalid strided batch row range");
    if(!input || !output)throw std::invalid_argument("null strided batch");
    if(cols_>std::numeric_limits<std::size_t>::max()/4 || stride>(std::numeric_limits<std::size_t>::max()-count)/3)throw std::overflow_error("strided batch too large");
#ifdef ENGINE_TENSOR_X86
    if(type()==8 && can_f32_avx()) {
        if(count) {
            if(cpu_features().f16c)q8_f32_gemm4_f16c(data_.bytes.data()+first*row_bytes_,input,output,count,cols_,stride);
            else q8_f32_gemm4(data_.bytes.data()+first*row_bytes_,input,output,count,cols_,stride);
        }
        return true;
    }
#endif
    return false;
}
bool Matrix::multiply_batch4_q6_rows_strided(const float* input,float* output,std::size_t first,std::size_t count,std::size_t stride) const {
    if(file_cache_)return false;
    if(first>rows_ || count>rows_-first || stride<count)throw std::out_of_range("invalid Q6 strided batch row range");
    if(!input || !output)throw std::invalid_argument("null Q6 strided batch");
    if(cols_>std::numeric_limits<std::size_t>::max()/4 || stride>(std::numeric_limits<std::size_t>::max()-count)/3)throw std::overflow_error("Q6 strided batch too large");
#ifdef ENGINE_TENSOR_X86
    if(type()==14 && can_f32_avx()) {
        if(count) {
            if(cpu_features().f16c)q6_f32_gemm4_f16c(data_.bytes.data()+first*row_bytes_,input,output,count,cols_,stride);
            else q6_f32_gemm4(data_.bytes.data()+first*row_bytes_,input,output,count,cols_,stride);
        }
        return true;
    }
#endif
    return false;
}
bool Matrix::multiply_batch4_q8_packed_rows_strided(const float* input,float* output,std::size_t first,std::size_t count,std::size_t stride) const {
    if(file_cache_)return false;
    if(first>rows_ || count>rows_-first || stride<count)throw std::out_of_range("invalid packed batch row range");
    if(!input || !output)throw std::invalid_argument("null packed batch");
    if(cols_>std::numeric_limits<std::size_t>::max()/4 || stride>(std::numeric_limits<std::size_t>::max()-count)/3)throw std::overflow_error("packed batch too large");
#ifdef ENGINE_TENSOR_X86
    if(type()==8 && bool(rows8_) && can_f32_avx() && cpu_features().f16c){if(count){float* out[4]={output,output+stride,output+2*stride,output+3*stride};rows8_batch4(rows8_->data(),input,out,first,count,cols_);}return true;}
#endif
    return false;
}
bool Matrix::multiply_batch4_q8_packed_rows_scattered(const float* input,float* const output[4],std::size_t first,std::size_t count) const {
    if(file_cache_)return false;
    if(first>rows_ || count>rows_-first)throw std::out_of_range("invalid packed batch row range");
    if(!input || !output || !output[0] || !output[1] || !output[2] || !output[3])throw std::invalid_argument("null packed batch");
    if(cols_>std::numeric_limits<std::size_t>::max()/4)throw std::overflow_error("packed batch too large");
#ifdef ENGINE_TENSOR_X86
    if(type()==8 && rows8_ && can_f32_avx() && cpu_features().f16c){if(count)rows8_batch4(rows8_->data(),input,output,first,count,cols_);return true;}
#endif
    return false;
}
void Matrix::multiply_batch(const float* input,float* output,std::size_t count,BatchConversion conversion) const {
    multiply_batch_rows(input,output,count,0,rows_,conversion);
}
void Matrix::multiply_batch_rows(const float* input,float* output,std::size_t count,std::size_t first_row,std::size_t row_count,BatchConversion conversion,bool priority) const {
    if(conversion!=BatchConversion::Default && conversion!=BatchConversion::F16C)throw std::invalid_argument("invalid batch conversion");
    const bool f16c=conversion==BatchConversion::F16C;
    if(first_row>rows_ || row_count>rows_-first_row || !row_count) throw std::out_of_range("invalid batch row range");
    if(count>std::numeric_limits<std::size_t>::max()/cols_ || count>std::numeric_limits<std::size_t>::max()/row_count)
        throw std::overflow_error("matrix batch too large");
    if(file_cache_) {
        if(!input || !output)throw std::invalid_argument("null matrix batch");
        gguf::TensorData slice; slice.descriptor=data_.descriptor;
        slice.descriptor.dimensions={cols_,row_count};slice.descriptor.byte_size=row_count*row_bytes_;
        slice.bytes.resize(row_count*row_bytes_);
        file_cache_->read_into(file_offset_+first_row*row_bytes_,row_count*row_bytes_,slice.bytes.data(),priority);
        Matrix resident(std::move(slice));resident.set_q4k_scale_cache(q4k_scale_cache_);
        resident.multiply_batch_rows(input,output,count,0,row_count,conversion);return;
    }
    const auto* weights=data_.bytes.data()+first_row*row_bytes_;
    if(!input || !output) throw std::invalid_argument("null matrix batch");
    std::size_t t=0;
#ifdef ENGINE_BATCH_AUDIT
    BatchDispatchCounts* audit=(batch_audit && type()<32)?&batch_audit->by_type[type()]:nullptr;
    if(audit)++audit->calls;
#endif
#ifdef ENGINE_TENSOR_X86
    if(type()==0 && can_f32_avx() && cols_>=8)for(;count-t>=4;t+=4){
#ifdef ENGINE_BATCH_AUDIT
        if(audit)audit->n4+=4;
#endif
        f32_gemm4(weights,input+t*cols_,output+t*row_count,row_count,cols_);
    }
    if(type()==1 && can_f16_f16c() && cols_>=8)for(;count-t>=4;t+=4){
#ifdef ENGINE_BATCH_AUDIT
        if(audit)audit->n4+=4;
#endif
        f16_gemm4_f16c(weights,input+t*cols_,output+t*row_count,row_count,cols_);
    }
    if((type()==8 || type()==14) && can_f32_avx()) {
        static const bool use_f16c=cpu_features().f16c;
        for(;count-t>=4;t+=4) {
#ifdef ENGINE_BATCH_AUDIT
            if(audit)audit->n4+=4;
#endif
            if(type()==8) {
                if(use_f16c)q8_f32_gemm4_f16c(weights,input+t*cols_,output+t*row_count,row_count,cols_,row_count);
                else q8_f32_gemm4(weights,input+t*cols_,output+t*row_count,row_count,cols_,row_count);
            } else {
                if(use_f16c)q6_f32_gemm4_f16c(weights,input+t*cols_,output+t*row_count,row_count,cols_,row_count);
                else q6_f32_gemm4(weights,input+t*cols_,output+t*row_count,row_count,cols_,row_count);
            }
        }
    }
#endif
    if(data_.descriptor.type==20 || data_.descriptor.type==12 || data_.descriptor.type==6 || data_.descriptor.type==7) for(;t+7<count;t+=8) {
#ifdef ENGINE_BATCH_AUDIT
        if(audit)audit->n8+=8;
#endif
        auto fn=data_.descriptor.type==20?gemm8_iq4_nl:data_.descriptor.type==12?gemm8_q4_k:data_.descriptor.type==6?gemm8_q5_0:gemm8_q5_1;
        // Match the existing four-token dispatch: use hardware half-scale
        // conversion when available, otherwise retain AVX2/scalar fallback.
        if(!((f16c || cpu_features().f16c) ? gemm8_fp32_f16c(type(),weights,input+t*cols_,output+t*row_count,row_count,cols_) : fn(weights,input+t*cols_,output+t*row_count,row_count,cols_))) throw std::runtime_error("invalid quantized GEMM8");
    }
    if(data_.descriptor.type==20 || data_.descriptor.type==12 || data_.descriptor.type==6 || data_.descriptor.type==7) for(;t+3<count;t+=4) {
#ifdef ENGINE_BATCH_AUDIT
        if(audit)audit->n4+=4;
#endif
        auto fn=data_.descriptor.type==20?gemm4_iq4_nl:data_.descriptor.type==12?gemm4_q4_k:data_.descriptor.type==6?gemm4_q5_0:gemm4_q5_1;
        if(!fn(weights,input+t*cols_,output+t*row_count,row_count,cols_)) throw std::runtime_error("invalid quantized GEMM");
    }
    if(data_.descriptor.type==20 || data_.descriptor.type==12 || data_.descriptor.type==6 || data_.descriptor.type==7) for(;t+1<count;t+=2) {
#ifdef ENGINE_BATCH_AUDIT
        if(audit)audit->n2+=2;
#endif
        auto fn=data_.descriptor.type==20 ? gemv2_iq4_nl : data_.descriptor.type==12 ? gemv2_q4_k : data_.descriptor.type==6 ? gemv2_q5_0 : gemv2_q5_1;
        if(!fn(weights,input+t*cols_,output+t*row_count,row_count,cols_)) throw std::runtime_error("invalid quantized batch");
    }
#ifdef ENGINE_BATCH_AUDIT
    if(audit)audit->n1+=count-t;
#endif
    for(;t<count;++t) multiply_rows(input+t*cols_,output+t*row_count,first_row,row_count);
}
void Matrix::multiply_q8(const Q8ActivationBlock* packed,float* output,std::size_t count) const {
    multiply_q8_rows(packed,output,count,0,rows_);
}
void Matrix::multiply_q8_rows(const Q8ActivationBlock* packed,float* output,std::size_t count,std::size_t first_row,std::size_t row_count,bool priority) const {
    if(first_row>rows_ || row_count>rows_-first_row || !supports_q8_activations()) throw std::invalid_argument("invalid Q8 row range");
    if(file_cache_) {
        if((count && cols_ && !packed) || (count && row_count && !output) ||
           (row_count && count>std::numeric_limits<std::size_t>::max()/row_count) ||
           (cols_/32 && count>std::numeric_limits<std::size_t>::max()/(cols_/32)))
            throw std::invalid_argument("invalid file-backed Q8 GEMM");
        if(!count || !row_count)return;
        gguf::TensorData slice; slice.descriptor=data_.descriptor;
        slice.descriptor.dimensions={cols_,row_count};slice.descriptor.byte_size=row_count*row_bytes_;
        slice.bytes.resize(row_count*row_bytes_);
        file_cache_->read_into(file_offset_+first_row*row_bytes_,row_count*row_bytes_,slice.bytes.data(),priority);
        Matrix resident(std::move(slice));resident.set_q4k_scale_cache(q4k_scale_cache_);
        resident.multiply_q8_rows(packed,output,count,0,row_count);return;
    }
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
    if(file_cache_)throw std::logic_error("operation unsupported for file-backed matrix");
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
    } else if (type==143) {
        for(std::size_t b=0;b<cols_/128;++b) dequant_ptq1_0_block(p+b*28,output+b*128);
    } else if (type==12 || type==13 || type==14 || type==23) {
        const auto bytes=type==12?144u:type==13?176u:type==14?210u:136u;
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
