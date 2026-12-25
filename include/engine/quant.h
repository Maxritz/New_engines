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
// Match ggml's x86 AVX quantize_row_q8_0 (nearest-even and 127/max),
// falling back to its scalar reference rounding on other CPUs.
std::vector<Q8ActivationBlock> pack_ggml_cpu_q8_activations(const float* x,std::size_t count,std::size_t cols);
std::vector<Q8ActivationBlock> pack_ggml_q8_activations(const float* x,std::size_t count,std::size_t cols,bool k_format);
std::vector<Q8ActivationBlock> pack_q8_activations(const float* x,std::size_t count,std::size_t cols);
// Q2_K (10), Q3_K (11), IQ4_NL (20), Q4_K (12), Q6_K (14), Q5_0 (6), Q5_1 (7), Q8_0 (8), or PTQ1_0 (143),
// output batch-major [count,rows]. No overlap.
// Signed-weight types 6, 7, 8 and 20 require values in [-127,127].
// Q2_K/Q3_K/Q4_K/Q6_K use unsigned weight planes directly with VPMADDUBSW (AVX2)
// and VPDPBUSD (AVX-VNNI VEX or AVX-512-VNNI EVEX, strictly separated at runtime)
// with zero +128 bias correction.
// PTQ1_0 requires cols divisible by 128 and four Q8 blocks per weight block.
// Q6_K requires Q8_K packing with a shared scale for each 256 elements.
// x must contain count*(cols/32) appropriately formatted blocks, and weights
// and y must have the corresponding matrix/output sizes. Returns false for
// unsupported type/dimensions before writing output.
bool gemm_q8_activations(std::uint32_t type,const std::uint8_t* weights,const Q8ActivationBlock* x,float* y,
                         std::size_t rows,std::size_t cols,std::size_t count,bool cache_q4k_scales=false);
// Runtime ISA rung selected for K-quant int8 dot kernels:
// "avx512-vnni" (EVEX) -> "avx-vnni" (VEX) -> "avx2-maddubs" -> "scalar".
const char* quant_int8_backend_name();
// Convert a little-endian IEEE binary16 representation.
float fp16_to_fp32(const std::uint8_t* bytes);
// Round an f32 through an IEEE-754 binary16 (round-to-nearest-even) and
// return the result as an f32. Used by the opt-in head screen copy.
float fp32_to_fp16(float v);
// Raw binary16 bits (little-endian) of the round-to-nearest-even binary16
// value. Used by the opt-in head screen copy.
std::uint16_t fp32_to_fp16_bits(float v);
// Decode one PTQ1_0 block (128 weights, 28 bytes).
bool dequant_ptq1_0_block(const std::uint8_t* block, float* output);
bool gemv_ptq1_0(const std::uint8_t* weights, const float* input, float* output, std::size_t rows, std::size_t cols);
// Decode one 256-element GGUF Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS block. Caller supplies
// 84/110/144/176/210/136 bytes respectively and 256 output floats. Returns false for
// other types, without modifying output.
bool dequant_k_block(std::uint32_t type, const std::uint8_t* bytes, float* output);
// Decode a 32-value Q5_0, Q5_1 or IQ4_NL GGUF block.
bool dequant_32_block(std::uint32_t type, const std::uint8_t* bytes, float* output);
// GGUF Q4_0/Q8_0 blocks are little-endian. Each row has cols divisible by 32.
// Matrix, x and y must not overlap. Returns false on unsupported column count.
// Buffers must contain rows*(cols/32)*(18 or 34), cols, and rows elements.
// Q2_K uses 256-element blocks of 84 bytes; Q3_K uses 110 bytes; cols % 256 == 0.
bool gemv_q2_k(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
bool gemv_q2_k_scalar(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
bool gemv_iq4_xs(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
bool gemv_iq4_xs_scalar(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
bool gemv_q3_k(const std::uint8_t* matrix, const float* x, float* y, std::size_t rows, std::size_t cols);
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
// Experimental FP32 GEMV with F16C weight scale conversion.
bool gemv_fp32_f16c(std::uint32_t type,const std::uint8_t*,const float*,float*,std::size_t rows,std::size_t cols);
// Experimental FP32-activation GEMM8 with F16C weight scale conversion.
bool gemm8_fp32_f16c(std::uint32_t type,const std::uint8_t*,const float*,float*,std::size_t rows,std::size_t cols);
// Eight contiguous input/output vectors; SIMD with scalar fallback.
bool gemm8_q5_0(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemm8_q5_1(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemm8_iq4_nl(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
bool gemm8_q4_k(const std::uint8_t*, const float*, float*, std::size_t rows, std::size_t cols);
// Actual runtime implementation selected for Q5_0/Q5_1 FP32 GEMM4 calls;
// this does not imply a model execution necessarily invokes GEMM4.
const char* q5_batch4_backend_name();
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
