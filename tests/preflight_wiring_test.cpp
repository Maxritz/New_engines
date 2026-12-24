// Wiring test: the model-loading ctors (LlamaModel / FalconH1Model / Qwen35Model)
// must run the conservative memory preflight and refuse the load fail-closed
// — before any file is opened — when the documented budget exceeds available RAM.
// No real model file is needed: preflight runs first, so we can assert on the
// exception type and message without a fixture.
#include "engine/llama_model.h"
#include "engine/falcon_h1_model.h"
#include "engine/qwen35_model.h"
#include "engine/memory_preflight.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#define check(x) do { if(!(x)) throw std::runtime_error("preflight wiring test failed at line " + std::to_string(__LINE__)); } while(0)

static void check_refused(const char* path, std::uint64_t limit, const char* model) {
    bool threw = false;
    std::string what;
    try {
        // Odd path + oversized limit: preflight refuses before reading.
        (void)model;
        if (std::string(model) == "llama") engine::cpu::LlamaModel m(path, 8, limit);
        else if (std::string(model) == "falcon") engine::cpu::FalconH1Model m(path, 8, limit);
        else engine::cpu::Qwen35Model m(path, 8, limit);
    } catch (const engine::cpu::PreflightRefused& e) {
        threw = true;
        what = e.what();
    } catch (const std::exception&) {
        // Another exception type here would mean preflight did NOT run first.
    }
    check(threw);
    check(!what.empty());
}

int main() {
    try {
        // 8 GiB weight cap exceeds ~3.7 GiB available RAM on this host.
        check_refused("does-not-exist.gguf", 8ull << 30, "llama");
        check_refused("does-not-exist.gguf", 8ull << 30, "falcon");
        check_refused("does-not-exist.gguf", 8ull << 30, "qwen35");
        std::cout << "preflight wiring test passed (all three model ctors refuse oversized load)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
