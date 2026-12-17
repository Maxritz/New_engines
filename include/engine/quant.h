#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::cpu {
// Experimental symmetric block-Q8 activations. Approximate; not ggml Q8_K.
// Legacy pack uses 32 signed values in [-127,127] and an FP32 scale.
// Adapted Q8_K may contain -128 and is only valid for Q4_K unsigned codes.
// affine_sum is the scaled activation sum used by affine weight formats.
struct Q8ActivationBlock { float scale; std::int32_t sum; std::int8_t values[32]; float affine_sum; };
// Internal adapted ggml Q8_0 / Q8_K blocks; Q8_K may contain -128 and
// must only be used with non-negative Q4_K weight codes.
std::vector<Q8ActivationBlock> pack_ggml_q8_1_activations(const float* x,std::size_t count,std::size_t cols);
std::vector<Q8ActivationBlock> pack_ggml_q8_activations(const float* x,std::size_t count,std::size_t cols,bool k_format);
std::vector<Q8ActivationBlock> pack_q8_activations(const float* x,std::size_t count,std::size_t cols);
// Experimental Q4_K two-output-row / one-token Q8_K dot. Uses the same
// per-row accumulation order as the AVX2 cached-scale reference path.
// Returns false on unsupported ISA or invalid arguments.
bool gemv_q4k_q8_rows2_experimental(const std::uint8_t* weights,const Q8ActivationBlock* x,float* y,std::size_t rows,std::size_t cols);
// IQ4_NL (20), Q4_K (12), Q5_0 (6), Q5_1 (7), or Q8_0 (8),
// output batch-major [count,rows]. No overlap.
// Signed-weight types 6, 7, 8 and 20 require values in [-127,127].
// x must contain count*(cols/32) appropriately formatted blocks, and weights
// and y must have the corresponding matrix/output sizes. Returns false for
// unsupported type/dimensions before writing output.
bool gemm_q8_activations(std::uint32_t type,const std::uint8_t* weights,const Q8ActivationBlock* x,float* y,
                         std::size_t rows,std::size_t cols,std::size_t count,bool cache_q4k_scales=false);
// Convert a little-endian IEEE binary16 representation.
float fp16_to_fp32(const std::uint8_t* bytes);
// Decode one 256-element GGUF Q4_K/Q5_K/Q6_K block. Caller supplies
// 144/176/210 bytes respectively and 256 output floats. Returns false for
// other types, without modifying output.
bool dequant_k_block(std::uint32_t type, const std::uint8_t* bytes, float* output);
// Decode a 32-value Q5_0, Q5_1 or IQ4_NL GGUF block.
bool dequant_32_block(std::uint32_t type, const std::uint8_t* bytes, float* output);
// GGUF Q4_0/Q8_0 blocks are little-endian. Each row has cols divisible by 32.
// Matrix, x and y must not overlap. Returns false on unsupported column count.
// Buffers must contain rows*(cols/32)*(18 or 34), cols, and rows elements.
// Q3_K uses 256-element blocks of 110 bytes; cols must be divisible by 256.
bool gemv_q3_k_scalar(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
// Runtime-dispatched versions; AVX2/FMA on supported GCC/Clang x86,
// otherwise scalar. Same buffer and column constraints as scalar variants.
bool gemv_q4_0(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
bool gemv_q8_0(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
// Q5_0/Q5_1 rows require cols divisible by 32.
bool gemv2_q5_0(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemv2_q5_1(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemv_q5_0(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemv_q5_1(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemv_q5_0_scalar(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemv_q5_1_scalar(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
// Q4_K/Q5_K/Q6_K rows require cols divisible by 256.
bool gemv_q5_k(const std::uint8_t*,const float*,float*,std::size_t rows,std::size_t cols);
bool gemv_q6_k(const std::uint8_t*,const float*,float*,std::size_t rows,std::size_t cols);
bool gemv_q5_k_scalar(const std::uint8_t*,const float*,float*,std::size_t rows,std::size_t cols);
bool gemv_q6_k_scalar(const std::uint8_t*,const float*,float*,std::size_t rows,std::size_t cols);
bool gemv2_q4_k(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemv_q4_k(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
bool gemv_q4_k_scalar(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
// Experimental two-row IQ4 GEMV; identical layout and fallback to ordinary GEMV.
bool gemv_iq4_nl_rows2(const std::uint8_t*,const float*,float*,std::size_t rows,std::size_t cols);
// Experimental FP32 GEMV with F16C weight scale conversion.
bool gemv_fp32_f16c(std::uint32_t type,const std::uint8_t*,const float*,float*,std::size_t rows,std::size_t cols);
// Experimental FP32-activation GEMM8 with F16C weight scale conversion.
bool gemm8_fp32_f16c(std::uint32_t type,const std::uint8_t*,const float*,float*,std::size_t rows,std::size_t cols);
// Experimental 2-row x 4-token FP32-activation IQ4_NL/Q4_K tile.
bool gemm4_fp32_rows2(std::uint32_t type,const std::uint8_t*,const float*,float*,std::size_t rows,std::size_t cols);
// Four contiguous input/output vectors; SIMD with scalar fallback.
// Eight contiguous input/output vectors; SIMD with scalar fallback.
bool gemm8_q5_0(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemm8_q5_1(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemm8_iq4_nl(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemm8_q4_k(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemm4_q5_0(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemm4_q5_1(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemm4_iq4_nl(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemm4_q4_k(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
// Two vectors, contiguous input/output batches; same validity constraints as IQ4 GEMV.
bool gemv2_iq4_nl(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemv_iq4_nl(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
bool gemv_iq4_nl_scalar(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
const char* quant_backend_name();
bool gemv_q4_0_scalar(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
bool gemv_q8_0_scalar(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
}
