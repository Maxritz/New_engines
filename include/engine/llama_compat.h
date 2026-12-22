#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine {
// Explicit optional llama.cpp backend. Not the native LlamaModel and does not
// implement its sequence, offload, trace, speculative or sampling APIs.
struct LlamaCompatOptions {
    std::uint32_t context = 256;
    std::uint32_t batch = 256;
    int threads = 1;
    int gpu_layers = 0; // 0 = CPU only; requires a GPU-enabled llama.cpp otherwise.
    bool flash_attention = false; // delegates to llama.cpp; hardware dependent.
};
class LlamaCompat {
public:
    LlamaCompat(const std::string& path, LlamaCompatOptions options = {});
    ~LlamaCompat();
    LlamaCompat(const LlamaCompat&) = delete;
    LlamaCompat& operator=(const LlamaCompat&) = delete;
    std::size_t vocab_size() const;
    std::size_t position() const;
    std::vector<float> decode(std::int32_t token);
    // Chunk length is limited by configured batch and context. Returns only the
    // final token's next-token logits. Text token IDs are supplied by the caller.
    std::vector<float> prefill(const std::vector<std::int32_t>& tokens);
    // Clears both attention cache and recurrent/hybrid state.
    void reset();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
