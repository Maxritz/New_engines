#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine {
// Llama-style SPM BPE, plain UTF-8 text only. No special-token parsing,
// chat templates, Unicode normalization, or other tokenizer families.
class SpmTokenizer {
public:
    SpmTokenizer(std::vector<std::string> tokens, std::vector<float> scores,
                 std::vector<std::int32_t> types, bool add_space_prefix,
                 bool add_bos, std::int32_t bos_id, bool add_eos, std::int32_t eos_id);
    static SpmTokenizer from_gguf(const std::string& path);
    std::vector<std::int32_t> encode(const std::string& text, bool add_special = true) const;
    // Reconstructs text from normal and byte tokens; strips one leading
    // synthetic space if add_space_prefix was enabled. Special IDs are skipped.
    std::string decode(const std::vector<std::int32_t>& ids, bool remove_prefix = true) const;
private:
    std::vector<std::string> tokens_;
    std::vector<float> scores_;
    std::vector<std::int32_t> types_;
    std::unordered_map<std::string,std::int32_t> ids_;
    std::int32_t bytes_[256];
    bool prefix_, bos_, eos_;
    std::int32_t bos_id_, eos_id_;
};
}
