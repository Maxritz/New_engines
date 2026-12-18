#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine {
// Optional adapter around the separately built, pinned llama.cpp tokenizer.
// Link engine_llama_cpp_tokenizer and its llama.cpp dependencies. The caller
// must initialize llama_backend_init() before constructing this object and
// call llama_backend_free() only after destroying all llama.cpp objects.
// This loads a GGUF vocabulary only; it does not load the model weights.
// Unlike SpmTokenizer, it supports the tokenizer families implemented by the
// linked llama.cpp version (including Qwen GPT-2 byte-level BPE).
class LlamaCppTokenizer {
public:
    explicit LlamaCppTokenizer(const std::string& model_path);
    ~LlamaCppTokenizer();
    LlamaCppTokenizer(LlamaCppTokenizer&&) noexcept;
    LlamaCppTokenizer& operator=(LlamaCppTokenizer&&) noexcept;
    LlamaCppTokenizer(const LlamaCppTokenizer&)=delete;
    LlamaCppTokenizer& operator=(const LlamaCppTokenizer&)=delete;
    // parse_special=true interprets literal special-token strings; keep false
    // for untrusted plain user text. add_special follows model BOS/EOS metadata.
    std::vector<std::int32_t> encode(const std::string& text,bool add_special,bool parse_special) const;
    // Unlike a per-token stream, detokenize handles whitespace/special tokens
    // as a complete sequence. Invalid IDs throw before entering llama.cpp.
    std::string decode(const std::vector<std::int32_t>& ids,bool remove_special,bool unparse_special) const;
    bool is_end_of_generation(std::int32_t token) const;
    std::size_t vocab_size() const;
    // Explicit Qwen ChatML single-user prompt, with an assistant generation
    // prefix and thinking enabled. Not a general GGUF template evaluator; the
    // caller must select it only for a compatible Qwen template. User content
    // is encoded as ordinary text, so literal control-token strings cannot
    // escape the user message. Tools, history, and thinking-disabled templates
    // are not supported here.
    std::vector<std::int32_t> qwen_single_user_prompt(const std::string& text) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
