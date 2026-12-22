#pragma once
#include "engine/gguf.h"
#include "engine/expert_file_cache.h"
#include "engine/quant.h"
#include <cstddef>
#include <memory>
#include <vector>

namespace engine::cpu {
#ifdef ENGINE_BATCH_AUDIT
// Diagnostic counters for multiply_batch on the current thread only.
// n8/n4 are selected tiles, not proof of SIMD hardware execution.
struct BatchDispatchCounts { std::size_t calls=0,n8=0,n4=0,n2=0,n1=0; };
struct BatchDispatchAudit { BatchDispatchCounts by_type[32]{}; };
void set_batch_dispatch_audit(BatchDispatchAudit* audit);
#endif
enum class BatchConversion { Default, F16C };
// A checked view over a GGUF tensor held in host memory. Owns its bytes.
// Supported formats: F32, F16, Q4_0, Q5_0, Q5_1, Q8_0, IQ4_NL, IQ4_XS, Q3_K, Q4_K, Q5_K, Q6_K. No implicit dequantization
// of the entire tensor. GGUF dimensions are [columns, rows].
class Matrix {
public:
    explicit Matrix(gguf::TensorData data);
    // File-backed matrix: bytes must be empty; absolute_offset addresses the
    // validated immutable GGUF payload. Batch-row calls load exact row slices.
    Matrix(gguf::TensorData data, std::shared_ptr<ExpertFileCache> cache, std::uint64_t absolute_offset);
    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    std::size_t byte_size() const { return static_cast<std::size_t>(data_.descriptor.byte_size); }
    std::uint32_t type() const { return data_.descriptor.type; }
    // Synchronous advisory prefetch for file-backed row slices.
    bool prefetch_rows(std::size_t first,std::size_t count,bool priority=false) const;
    // Quantization-block-aligned column slice of selected rows. Inputs are
    // packed [batch, column_count]; output is [batch, row_count].
    std::size_t column_block() const;
    void prefetch_column_rows(std::size_t first_row,std::size_t row_count,
                              std::size_t first_column,std::size_t column_count,bool priority=false) const;
    void multiply_batch_column_rows(const float* input,float* output,std::size_t batch,
        std::size_t first_row,std::size_t row_count,std::size_t first_column,std::size_t column_count,bool priority=false) const;
    // Same column slice with activations packed for the slice width.
    void multiply_q8_column_rows(const Q8ActivationBlock* input,float* output,std::size_t batch,
        std::size_t first_row,std::size_t row_count,std::size_t first_column,std::size_t column_count,bool priority=false) const;
    // Read top/bottom column slices separately but reconstruct bounded row
    // tiles before the dot, preserving the full-row Q8 reduction order.
    void multiply_q8_split_rows(const Q8ActivationBlock* input,float* output,std::size_t batch,
        std::size_t first_row,std::size_t row_count,std::size_t split_column) const;
    // Optional duplicate eight-row packed Q8_0 storage for FP32 GEMV.
    // Returns false on unsupported format/CPU. Allocation failure throws.
    bool prepare_q8_fp32_rows8();
    void clear_q8_fp32_rows8();
    std::size_t q8_fp32_rows8_bytes() const;
    // Optional interleaved Q8_0 or expanded IQ4_NL/Q5_0 weights for integer Q8 dots.
    bool prepare_q8_integer_rows8();
    void clear_q8_integer_rows8();
    std::size_t q8_integer_rows8_bytes() const;
    // Experimental independent accumulation chains for packed F16C head.
    void set_q8_rows8_four(bool enabled) { rows8_four_=enabled; }
    // Buffers must be exactly cols() and rows(), respectively, and nonoverlapping.
    void multiply(const float* input, float* output) const;
    // Output contains exactly count rows starting at first; input/output do not overlap.
    void multiply_rows(const float* input, float* output, std::size_t first, std::size_t count, bool f16c=false) const;
    // Batch-major contiguous vectors; input/output must not overlap.
    void multiply_batch(const float* input, float* output, std::size_t count, BatchConversion conversion=BatchConversion::Default) const;
    // Same layout, but only [first_row, first_row+row_count) per input.
    void multiply_batch_rows(const float* input, float* output, std::size_t count, std::size_t first_row, std::size_t row_count, BatchConversion conversion=BatchConversion::Default, bool priority=false) const;
    // Four FP32 inputs, Q8_0 rows [first,first+count), writing each
    // token at output+t*stride. Returns false without writing when unsupported.
    bool multiply_batch4_q8_rows_strided(const float* input,float* output,std::size_t first,std::size_t count,std::size_t stride) const;
    // Q6_K equivalent; returns false without writing on unsupported CPUs/types.
    bool multiply_batch4_q6_rows_strided(const float* input,float* output,std::size_t first,std::size_t count,std::size_t stride) const;
    // Optional FP32-activation packed-head batch; returns false if unsupported.
    bool multiply_batch4_q8_packed_rows_strided(const float* input,float* output,std::size_t first,std::size_t count,std::size_t stride) const;
    // Packed FP32 Q8 four-token projection into four nonoverlapping slices.
    // Each output points to count writable floats and is offset to first row.
    bool multiply_batch4_q8_packed_rows_scattered(const float* input,float* const output[4],std::size_t first,std::size_t count) const;
    bool supports_q8_activations() const { return data_.descriptor.type==20 || data_.descriptor.type==12 || data_.descriptor.type==14 || data_.descriptor.type==6 || data_.descriptor.type==7 || data_.descriptor.type==8 || data_.descriptor.type==143; }
    void set_q4k_scale_cache(bool enabled) { q4k_scale_cache_=enabled; }
    // Experimental quantized activations; packed has count*(cols/32) blocks.
    // Q6_K requires ggml Q8_K packing (one shared scale per eight blocks).
    // Signed-weight integer dots (Q8_0, Q5_0, IQ4_NL) require activations in
    // [-127,127], including for Q8_0 weights of -128. Q8_K may contain -128
    // when paired with Q4_K or Q6_K weights.
    void multiply_q8(const Q8ActivationBlock* packed,float* output,std::size_t count) const;
    // Output is contiguous [count,row_count].
    void multiply_q8_rows(const Q8ActivationBlock* packed,float* output,std::size_t count,std::size_t first_row,std::size_t row_count,bool priority=false) const;
    // Dequantizes one row, e.g. an embedding vector.
    void row(std::size_t index, float* output) const;
private:
    struct Rows8Block { std::uint16_t scale[8]; std::int8_t weights[32][8]; };
    struct IntegerRows8Block { std::uint16_t scale[8]; std::int8_t weights[8][8][4]; };
    gguf::TensorData data_;
    std::shared_ptr<ExpertFileCache> file_cache_;
    std::uint64_t file_offset_=0;
    std::shared_ptr<const std::vector<Rows8Block>> rows8_;
    std::vector<IntegerRows8Block> q8_rows8_;
    bool q4k_scale_cache_=false;
    bool rows8_four_=false;
    std::size_t rows_, cols_, row_bytes_;
};
}
