// Fixed-workload continuous-decode probe. Logits can be dumped for cross-build comparison.
#include "engine/cpu.h"
#include "engine/gguf.h"
#include "engine/llama_model.h"
#include "engine/quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) { try {
    if (argc < 3 || argc > 4) { std::cerr << "usage: continuous_probe MODEL BATCH_SIZE [LOGITS.bin]\n"; return 2; }
    char* end = nullptr; const auto parsed = std::strtoul(argv[2], &end, 10);
    if (!end || *end || parsed < 1 || parsed > 64) throw std::invalid_argument("batch size must be 1..64");
    const std::size_t n = parsed;
    auto meta=engine::gguf::inspect(argv[1]);
    auto f=engine::cpu::cpu_features();
    std::cout << "batch=" << n << " ticks=32 threads=2 context=256 activation=FP32 kv=FP32"
              << " generic_gemv=" << engine::cpu::backend_name()
              << " q5_gemm4_dispatch=" << engine::cpu::q5_batch4_backend_name()
              << " avx2=" << f.avx2 << " fma=" << f.fma << " f16c=" << f.f16c << '\n';
    // Formats plus enabled CPU features describe eligibility, not a complete
    // instrumentation of every runtime matrix dispatch or nested worker path.
    for (const auto& t:meta.tensors)
        if (t.name=="blk.0.ffn_gate.weight" || t.name=="blk.0.ffn_up.weight" || t.name=="output.weight")
            std::cout << "tensor=" << t.name << " type=" << engine::gguf::tensor_type_name(t.type) << "\n";
    engine::cpu::LlamaModel model(argv[1],256,512ull<<20); model.set_threads(2);
    for (std::size_t i=0;i<n;++i) model.create_sequence(i);
    std::vector<double> times; std::vector<float> dumped; double checksum=0;
    for (int round=0;round<9;++round) {
        for (std::size_t i=0;i<n;++i) model.reset_sequence(i);
        auto start=Clock::now();
        for (int tick=0;tick<32;++tick) {
            std::vector<engine::cpu::SequenceToken> batch; batch.reserve(n);
            for (std::size_t i=0;i<n;++i) batch.push_back({i,std::int32_t(1+(tick*131+i*71+17)%(model.vocab_size()-1))});
            auto out=model.decode_sequences(batch); checksum+=out.back()[0];
            if (argc==4 && round==0) for (const auto& row:out) dumped.insert(dumped.end(),row.begin(),row.end());
        }
        auto stop=Clock::now(); if(round>=2)times.push_back(std::chrono::duration<double,std::milli>(stop-start).count());
    }
    if(argc==4) { std::ofstream out(argv[3],std::ios::binary); out.write(reinterpret_cast<const char*>(dumped.data()),dumped.size()*sizeof(float)); if(!out)throw std::runtime_error("cannot write logits"); }
    auto sorted=times; std::sort(sorted.begin(),sorted.end());
    std::cout << "median_ms=" << sorted[sorted.size()/2] << " checksum=" << checksum << " samples_ms=";
    for(double ms:times)std::cout << ms << ','; std::cout << '\n';
    return 0;
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; } }
