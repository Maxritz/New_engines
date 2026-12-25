#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <variant>

namespace engine::gguf {
struct Metadata {
    std::string key;
    std::uint32_t type;
    // Scalars are rendered for inspection. Arrays are summarized, not materialized.
    std::string value; // legacy printable representation
    // Scalars keep their original value; arrays are not materialized.
    std::variant<std::monostate,std::uint64_t,std::int64_t,float,double,bool,std::string> typed_value;
    std::uint32_t array_type = 0;
    std::uint64_t array_count = 0;
    std::uint64_t array_offset = 0; // start of encoded elements
};
struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    std::uint32_t type;
    std::uint64_t offset; // relative to data_offset
    std::uint64_t byte_size; // zero means unknown type / unvalidated extent
};
struct Model {
    std::uint32_t version;
    std::uint64_t file_size;
    std::uint64_t data_offset;
    std::vector<Metadata> metadata;
    std::vector<Tensor> tensors;
};
// Parses GGUF v2/v3 little-endian files. Throws std::runtime_error on invalid,
// unsupported, or truncated input. This inspects descriptors, not tensor data.
Model inspect(const std::string& path);
// Parses header, metadata, and tensor descriptors without requiring tensor data
// bytes to reside in this single file (useful for split part 1 inspection).
Model inspect_header(const std::string& path);
// Discovers contiguous split GGUF parts matching either:
//   - "<name>.gguf.001", "<name>.gguf.002", ...
//   - "<name>-00001-of-NNNNN.gguf", "<name>-00002-of-NNNNN.gguf", ...
// Returns {path} if path is not a recognized multi-part file.
std::vector<std::string> discover_split_parts(const std::string& path);
// Inspects a single or multi-part GGUF file across all discovered sibling parts.
Model inspect_split(const std::string& path);
struct TensorData {
    Tensor descriptor;
    std::vector<std::uint8_t> bytes; // original GGUF little-endian representation
};
// Validated, reusable tensor source. Inspects once, rejects any unknown tensor
// extents, and keeps a single read stream. The caller MUST keep the path and
// file content immutable for this object's lifetime; size checks do not detect
// same-size mutation. Returned tensors own their bytes. Not thread-safe.
class TensorFile {
public:
    explicit TensorFile(const std::string& path);
    ~TensorFile();
    TensorFile(const TensorFile&) = delete;
    TensorFile& operator=(const TensorFile&) = delete;
    const Model& model() const;
    TensorData read(const std::string& name, std::uint64_t max_bytes);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// Re-inspects the file on every call and reads only a fully validated known-type
// tensor. max_bytes is an explicit caller allocation limit. Rejects files with
// unknown tensor extents, since their overlaps cannot be checked. The caller
// must keep the file immutable for the duration of inspection and reading.
TensorData read_tensor(const std::string& path, const std::string& name, std::uint64_t max_bytes);
// Bounded array access for tokenizer metadata. The file must remain immutable
// during the call. Wrong element type, missing key or exceeded limits throws.
std::vector<std::string> read_string_array(const std::string& path, const std::string& key,
                                           std::uint64_t max_elements, std::uint64_t max_payload_bytes);
std::vector<float> read_float_array(const std::string& path, const std::string& key, std::uint64_t max_elements);
std::vector<std::int32_t> read_int32_array(const std::string& path, const std::string& key, std::uint64_t max_elements);
const char* tensor_type_name(std::uint32_t type);
}
