#include "engine/cpu.h"
#include "engine/drafter_artifact.h"
#include "engine/ops.h"
#include "engine/quant.h"
#include "engine/qwen35_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<unsigned char>;

namespace {

void check(bool ok, const char* msg) {
    if (!ok) {
        throw std::runtime_error(std::string("kraken_p3_test failed: ") + msg);
    }
}

void put(Bytes& b, std::uint64_t x, int n) {
    for (int i = 0; i < n; ++i) b.push_back(static_cast<unsigned char>((x >> (8 * i)) & 0xff));
}

void gguf_str(Bytes& b, const std::string& x) {
    put(b, x.size(), 8);
    b.insert(b.end(), x.begin(), x.end());
}

void kv_str(Bytes& b, const std::string& k, const std::string& v) {
    gguf_str(b, k);
    put(b, 8, 4);
    gguf_str(b, v);
}

void kv_u32(Bytes& b, const std::string& k, std::uint32_t v) {
    gguf_str(b, k);
    put(b, 4, 4);
    put(b, v, 4);
}

void kv_f32(Bytes& b, const std::string& k, float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    gguf_str(b, k);
    put(b, 6, 4);
    put(b, bits, 4);
}

void write_bytes(const std::string& path, const Bytes& b) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    check(static_cast<bool>(f), "write synthetic gguf");
}

void write_dflash_gguf(const std::string& path,
                       const std::string& arch,
                       std::uint32_t block_count,
                       std::uint32_t heads,
                       std::uint32_t kv_heads,
                       const std::vector<std::string>& tensor_names) {
    Bytes b{'G', 'G', 'U', 'F'};
    put(b, 3, 4);
    put(b, tensor_names.size(), 8);
    put(b, 8, 8);
    kv_str(b, "general.architecture", arch);
    kv_u32(b, "dflash.block_count", block_count);
    kv_u32(b, "dflash.embedding_length", 16);
    kv_u32(b, "dflash.attention.head_count", heads);
    kv_u32(b, "dflash.attention.head_count_kv", kv_heads);
    kv_u32(b, "dflash.attention.key_length", 4);
    kv_u32(b, "dflash.context_length", 128);
    kv_u32(b, "dflash.target_layer_count", 28);

    std::uint64_t offset = 0;
    constexpr std::uint64_t kBytes = 128 * 4;
    for (const auto& name : tensor_names) {
        gguf_str(b, name);
        put(b, 1, 4);
        put(b, 128, 8);
        put(b, 0, 4);
        put(b, offset, 8);
        offset += kBytes;
    }
    while (b.size() % 32) b.push_back(0);
    b.resize(b.size() + static_cast<std::size_t>(offset), 0);
    write_bytes(path, b);
}

void write_qwen35_gguf(const std::string& path, bool include_mtp_layer) {
    struct T {
        std::string name;
        std::vector<std::uint64_t> dims;
        Bytes data;
    };
    std::vector<T> ts;
    auto add = [&](const std::string& name, std::vector<std::uint64_t> dims, bool norm = false) {
        T t{name, std::move(dims), {}};
        std::size_t count = 1;
        for (auto d : t.dims) count *= static_cast<std::size_t>(d);
        for (std::size_t i = 0; i < count; ++i) {
            float v = norm ? 1.f : float(int((i * 17 + ts.size() * 7) % 31) - 15) / 43.f;
            std::uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            put(t.data, bits, 4);
        }
        ts.push_back(std::move(t));
    };

    add("token_embd.weight", {4, 8});
    add("output_norm.weight", {4}, true);
    for (int i = 0; i < 2; ++i) {
        const std::string n = "blk." + std::to_string(i) + ".";
        add(n + "attn_norm.weight", {4}, true);
        add(n + "post_attention_norm.weight", {4}, true);
        add(n + "ffn_gate.weight", {4, 8});
        add(n + "ffn_up.weight", {4, 8});
        add(n + "ffn_down.weight", {8, 4});
        if (i == 0) {
            add(n + "attn_qkv.weight", {4, 12});
            add(n + "attn_gate.weight", {4, 4});
            add(n + "ssm_beta.weight", {4, 1});
            add(n + "ssm_alpha.weight", {4, 1});
            add(n + "ssm_out.weight", {4, 4});
            add(n + "ssm_conv1d.weight", {2, 12});
            add(n + "ssm_dt.bias", {1});
            add(n + "ssm_a", {1});
            add(n + "ssm_norm.weight", {4}, true);
        } else {
            add(n + "attn_q.weight", {4, 8});
            add(n + "attn_k.weight", {4, 4});
            add(n + "attn_v.weight", {4, 4});
            add(n + "attn_output.weight", {4, 4});
            add(n + "attn_q_norm.weight", {4}, true);
            add(n + "attn_k_norm.weight", {4}, true);
        }
    }
    if (include_mtp_layer) {
        add("blk.2.nextn.enorm.weight", {4}, true);
        add("blk.2.nextn.hnorm.weight", {4}, true);
        add("blk.2.nextn.eh_proj.weight", {8, 4});
    }

    Bytes b{'G', 'G', 'U', 'F'};
    put(b, 3, 4);
    put(b, ts.size(), 8);
    put(b, 23 + (include_mtp_layer ? 1 : 0), 8);
    kv_str(b, "general.architecture", "qwen35");
    if (include_mtp_layer) {
        kv_u32(b, "qwen35.nextn_predict_layers", 1);
    }
    kv_str(b, "tokenizer.ggml.model", "llama");
    gguf_str(b, "tokenizer.ggml.tokens");
    put(b, 9, 4); put(b, 8, 4); put(b, 8, 8);
    for (int i = 0; i < 8; ++i) gguf_str(b, i == 0 ? "<unk>" : i == 1 ? "<s>" : i == 2 ? "</s>" : "t" + std::to_string(i));
    gguf_str(b, "tokenizer.ggml.scores");
    put(b, 9, 4); put(b, 6, 4); put(b, 8, 8);
    for (int i = 0; i < 8; ++i) put(b, 0, 4);
    gguf_str(b, "tokenizer.ggml.token_type");
    put(b, 9, 4); put(b, 5, 4); put(b, 8, 8);
    for (int i = 0; i < 8; ++i) put(b, i == 0 ? 2 : i < 3 ? 3 : 1, 4);
    gguf_str(b, "qwen35.rope.dimension_sections");
    put(b, 9, 4); put(b, 5, 4); put(b, 4, 8);
    put(b, 1, 4); put(b, 1, 4); put(b, 0, 4); put(b, 0, 4);
    kv_u32(b, "qwen35.embedding_length", 4);
    kv_u32(b, "qwen35.feed_forward_length", 8);
    kv_u32(b, "qwen35.attention.head_count", 1);
    kv_u32(b, "qwen35.attention.head_count_kv", 1);
    kv_u32(b, "qwen35.attention.key_length", 4);
    kv_u32(b, "qwen35.attention.value_length", 4);
    kv_u32(b, "qwen35.block_count", include_mtp_layer ? 3 : 2);
    kv_u32(b, "qwen35.context_length", 8);
    kv_u32(b, "qwen35.rope.dimension_count", 4);
    kv_u32(b, "qwen35.full_attention_interval", 2);
    kv_u32(b, "qwen35.ssm.state_size", 4);
    kv_u32(b, "qwen35.ssm.group_count", 1);
    kv_u32(b, "qwen35.ssm.time_step_rank", 1);
    kv_u32(b, "qwen35.ssm.inner_size", 4);
    kv_u32(b, "qwen35.ssm.conv_kernel", 2);
    kv_f32(b, "qwen35.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_f32(b, "qwen35.rope.freq_base", 10000.f);

    std::size_t offset = 0;
    for (const auto& t : ts) {
        gguf_str(b, t.name);
        put(b, t.dims.size(), 4);
        for (auto d : t.dims) put(b, d, 8);
        put(b, 0, 4);
        put(b, offset, 8);
        offset = (offset + t.data.size() + 31) / 32 * 32;
    }
    while (b.size() % 32) b.push_back(0);
    const std::size_t start = b.size();
    offset = 0;
    for (const auto& t : ts) {
        b.resize(start + offset);
        b.insert(b.end(), t.data.begin(), t.data.end());
        offset = (offset + t.data.size() + 31) / 32 * 32;
    }
    write_bytes(path, b);
}

void test_gqa_head_blocked() {
    struct Shape { std::size_t qh, kvh, d, len; };
    const Shape shapes[] = {
        {4, 4, 16, 64},
        {8, 4, 32, 64},
        {12, 2, 64, 128},
        {16, 4, 64, 128},
    };
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (const auto& s : shapes) {
        const std::size_t kvw = s.kvh * s.d;
        const std::size_t group = s.qh / s.kvh;
        std::vector<float> q(s.qh * s.d), k(s.len * kvw), v(s.len * kvw);
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        std::vector<float> ref(s.qh * s.d), got(s.qh * s.d);
        std::vector<double> scores_ref(s.len + s.d), scores_gqa(group * (s.len + s.d));
        for (std::size_t h = 0; h < s.qh; ++h) {
            const std::size_t kh = h / group;
            check(engine::cpu::attention_strided(
                q.data() + h * s.d,
                k.data() + kh * s.d,
                v.data() + kh * s.d,
                ref.data() + h * s.d,
                scores_ref.data(),
                s.len, s.d, kvw), "attention_strided");
        }
        check(engine::cpu::attention_gqa_head_blocked(
            q.data(), k.data(), v.data(), got.data(),
            scores_gqa.data(), s.len, s.qh, s.kvh, s.d, s.qh * s.d, kvw), "attention_gqa_head_blocked");
        float max_abs = 0.f;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
        }
        check(max_abs == 0.f, "attention_gqa_head_blocked must match attention_strided bit-identically");
    }
}

void test_int8_kquant_parity() {
    using namespace engine::cpu;
    const std::size_t rows = 16, cols = 512, blocks = cols / 256, xb = cols / 32;
    const std::size_t count = 10; // exercises both full 8-row tile and 2-row tail
    std::mt19937 rng(2026);

    auto make_qact = [&](bool include_neg128) {
        std::vector<Q8ActivationBlock> x(count * xb);
        for (std::size_t t = 0; t < count; ++t) {
            for (std::size_t b = 0; b < blocks; ++b) {
                const float sb_scale = 0.01f * float(1 + ((t * blocks + b) % 7));
                for (std::size_t g = 0; g < 8; ++g) {
                    auto& blk = x[t * xb + b * 8 + g];
                    blk.scale = sb_scale;
                    int sum = 0;
                    for (int j = 0; j < 32; ++j) {
                        int v = int(rng() % 256) - 128;
                        if (include_neg128 && j == 0) v = -128;
                        blk.values[j] = static_cast<std::int8_t>(v);
                        sum += v;
                    }
                    blk.sum = sum;
                }
            }
        }
        return x;
    };

    const struct { std::uint32_t type; std::size_t block_bytes; int d_off; int m_off; } cases[] = {
        {10, 84, 80, 82},  // Q2_K
        {11, 110, 108, -1}, // Q3_K
        {12, 144, 0, 2},   // Q4_K
        {14, 210, 208, -1}, // Q6_K
    };

    const auto qact = make_qact(true);
    std::vector<float> y(count * rows);
    for (const auto& c : cases) {
        std::vector<std::uint8_t> w(rows * blocks * c.block_bytes);
        for (auto& byte : w) byte = static_cast<std::uint8_t>(rng() & 0xff);
        for (std::size_t i = 0; i < rows * blocks; ++i) {
            std::uint16_t d = 0x2c00, m = 0x2800;
            std::memcpy(&w[i * c.block_bytes + c.d_off], &d, 2);
            if (c.m_off >= 0) std::memcpy(&w[i * c.block_bytes + c.m_off], &m, 2);
        }
        gemm_q8_activations(c.type, w.data(), qact.data(), y.data(), rows, cols, count);
        float max_rel = 0.f;
        for (std::size_t t = 0; t < count; ++t) {
            for (std::size_t r = 0; r < rows; ++r) {
                double ref = 0.0, gross = 0.0;
                for (std::size_t b = 0; b < blocks; ++b) {
                    float dec[256];
                    check(dequant_k_block(c.type, w.data() + (r * blocks + b) * c.block_bytes, dec), "dequant_k_block");
                    for (std::size_t j = 0; j < 256; ++j) {
                        const auto& ab = qact[t * xb + b * 8 + j / 32];
                        const double term = double(dec[j]) * double(ab.scale) * double(ab.values[j % 32]);
                        ref += term;
                        gross += std::fabs(term);
                    }
                }
                const float rel = static_cast<float>(std::fabs(double(y[t * rows + r]) - ref) / std::max(gross, 1.0));
                max_rel = std::max(max_rel, rel);
            }
        }
        if (max_rel >= 1e-6f) {
            std::cerr << "FAIL type=" << c.type << " max_rel=" << max_rel << '\n';
        }
        check(max_rel < 1e-6f, "int8 k-quant dot parity vs FP64 reference");
    }
}

void test_gemv_q2_k_simd() {
    using namespace engine::cpu;
    const std::size_t rows = 32, cols = 1024, blocks = cols / 256;
    std::mt19937 rng(777);
    std::vector<std::uint8_t> w(rows * blocks * 84);
    for (auto& byte : w) byte = static_cast<std::uint8_t>(rng() & 0xff);
    for (std::size_t i = 0; i < rows * blocks; ++i) {
        std::uint16_t d = 0x2c00, m = 0x2800;
        std::memcpy(&w[i * 84 + 80], &d, 2);
        std::memcpy(&w[i * 84 + 82], &m, 2);
    }
    std::vector<float> x(cols), ref(rows), got(rows);
    for (auto& v : x) v = float(int(rng() % 2001) - 1000) / 500.f;

    check(!gemv_q2_k(nullptr, x.data(), got.data(), rows, cols), "gemv_q2_k null weights");
    check(!gemv_q2_k(w.data(), x.data(), got.data(), rows, 128), "gemv_q2_k bad cols");
    check(gemv_q2_k_scalar(w.data(), x.data(), ref.data(), rows, cols), "gemv_q2_k_scalar");
    check(gemv_q2_k(w.data(), x.data(), got.data(), rows, cols), "gemv_q2_k");

    float max_rel_to_gross = 0.f;
    for (std::size_t r = 0; r < rows; ++r) {
        double oracle = 0.0, gross = 0.0;
        for (std::size_t b = 0; b < blocks; ++b) {
            float dec[256];
            check(dequant_k_block(10, w.data() + (r * blocks + b) * 84, dec), "dequant_k_block Q2_K");
            for (std::size_t j = 0; j < 256; ++j) {
                const double term = double(dec[j]) * double(x[b * 256 + j]);
                oracle += term;
                gross += std::fabs(term);
            }
        }
        const float rel = static_cast<float>(std::fabs(double(got[r]) - oracle) / std::max(gross, 1.0));
        max_rel_to_gross = std::max(max_rel_to_gross, rel);
        check(std::fabs(got[r] - ref[r]) < 1e-4f, "gemv_q2_k SIMD abs diff vs scalar");
    }
    check(max_rel_to_gross < 1e-6f, "gemv_q2_k SIMD parity vs FP64 oracle");
}

void test_dflash_schema() {
    const std::string valid = "kraken_p3_dflash_valid.gguf";
    const std::string bad_arch = "kraken_p3_dflash_bad_arch.gguf";
    const std::string bad_blk = "kraken_p3_dflash_bad_blk.gguf";
    const std::string bad_gqa = "kraken_p3_dflash_bad_gqa.gguf";

    try {
        write_dflash_gguf(valid, "dflash", 5, 8, 2, {
            "blk.0.attn_q.weight", "blk.1.attn_q.weight", "blk.2.attn_q.weight",
            "blk.3.attn_q.weight", "blk.4.attn_q.weight"
        });
        const auto info = engine::cpu::inspect_dflash_gguf(valid);
        check(info.architecture == "dflash", "dflash arch");
        check(info.block_count == 5, "dflash block_count");
        check(info.head_count == 8 && info.head_count_kv == 2, "dflash head counts");
        check(info.total_tensor_bytes == 5 * 512, "dflash total_tensor_bytes");

        write_dflash_gguf(bad_arch, "dflash2", 5, 8, 2, {
            "blk.0.w", "blk.1.w", "blk.2.w", "blk.3.w", "blk.4.w"
        });
        bool threw = false;
        try { (void)engine::cpu::inspect_dflash_gguf(bad_arch); } catch (const std::exception&) { threw = true; }
        check(threw, "dflash must reject wrong architecture");

        write_dflash_gguf(bad_blk, "dflash", 5, 8, 2, {
            "blk.0.w", "blk.1.w", "blk.2.w", "blk.3.w", "blk.5.w"
        });
        threw = false;
        try { (void)engine::cpu::inspect_dflash_gguf(bad_blk); } catch (const std::exception&) { threw = true; }
        check(threw, "dflash must reject out-of-range block index");

        write_dflash_gguf(bad_gqa, "dflash", 2, 7, 2, {"blk.0.w", "blk.1.w"});
        threw = false;
        try { (void)engine::cpu::inspect_dflash_gguf(bad_gqa); } catch (const std::exception&) { threw = true; }
        check(threw, "dflash must reject indivisible head_count/head_count_kv");

        for (const auto& p : {valid, bad_arch, bad_blk, bad_gqa}) std::remove(p.c_str());
    } catch (...) {
        for (const auto& p : {valid, bad_arch, bad_blk, bad_gqa}) std::remove(p.c_str());
        throw;
    }
}

void test_qwen35_mtp_head_info() {
    const std::string without_mtp = "kraken_p3_qwen35_no_mtp.gguf";
    const std::string with_mtp = "kraken_p3_qwen35_mtp.gguf";
    try {
        write_qwen35_gguf(without_mtp, false);
        engine::cpu::Qwen35Model base(without_mtp, 8, 1 << 20);
        check(base.mtp_head_info().layer_count == 0, "base qwen35 should have 0 MTP layers");
        check(base.mtp_head_info().tensor_names.empty(), "base qwen35 should have no MTP tensors");

        write_qwen35_gguf(with_mtp, true);
        engine::cpu::Qwen35Model mtp(with_mtp, 8, 1 << 20);
        const auto info = mtp.mtp_head_info();
        check(info.layer_count == 1, "mtp layer_count");
        check(info.first_layer_index == 2, "mtp first_layer_index");
        check(info.tensor_names.size() == 3, "mtp tensor count");
        check(info.total_tensor_bytes == (4 + 4 + 32) * 4, "mtp tensor bytes");

        std::remove(without_mtp.c_str());
        std::remove(with_mtp.c_str());
    } catch (...) {
        std::remove(without_mtp.c_str());
        std::remove(with_mtp.c_str());
        throw;
    }
}

} // namespace

int main() {
    const auto& f = engine::cpu::cpu_features();
    std::cout << "int8_backend=" << engine::cpu::quant_int8_backend_name()
              << " avx_vnni=" << f.avx_vnni
              << " avx512vnni=" << f.avx512vnni << '\n';
    test_gqa_head_blocked();
    test_int8_kquant_parity();
    test_gemv_q2_k_simd();
    test_dflash_schema();
    test_qwen35_mtp_head_info();
    std::cout << "kraken_p3_test passed\n";
    return 0;
}
