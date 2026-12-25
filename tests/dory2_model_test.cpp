#include "engine/dory2_model.h"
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

namespace {

void write_u32(std::ostream& o, std::uint32_t v) { o.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ostream& o, std::uint64_t v) { o.write(reinterpret_cast<const char*>(&v), 8); }
void write_f32(std::ostream& o, float v) { o.write(reinterpret_cast<const char*>(&v), 4); }
void write_str(std::ostream& o, const std::string& s) {
    write_u64(o, s.size());
    o.write(s.data(), static_cast<std::streamsize>(s.size()));
}
void kv_u32(std::ostream& o, const std::string& k, std::uint32_t v) { write_str(o, k); write_u32(o, 4); write_u32(o, v); }
void kv_f32(std::ostream& o, const std::string& k, float v) { write_str(o, k); write_u32(o, 6); write_f32(o, v); }
void kv_str(std::ostream& o, const std::string& k, const std::string& v) { write_str(o, k); write_u32(o, 8); write_str(o, v); }

struct TensorEntry {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::vector<float> data;
};

void write_dory2_fixture(const std::string& path, const std::string& pattern = "M-*M-*") {
    constexpr std::uint64_t D = 32, FFN = 64, H = 4, HKV = 2, HD = 8;
    constexpr std::uint64_t VOCAB = 16, CTX = 32, IN_L = 3, REC_L = 2, OUT_L = 1;
    constexpr std::uint64_t LOOPS = 2, RANK = 8, CH = 8, CIN = 16;
    constexpr std::uint64_t K = 4, G = 2, HH = 3, S = 4, R = 4, INNER = 16;
    const std::uint64_t q_dim = G * S, k_dim = HH * q_dim, v_dim = HH * INNER, conv_ch = q_dim + k_dim + v_dim;
    const std::uint64_t beta_dim = HH * R, qwidth = H * HD, kvwidth = HKV * HD;

    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<TensorEntry> tensors;
    auto add = [&](const std::string& name, std::vector<std::uint64_t> dims, float fill = 999.0f) {
        std::size_t n = 1;
        for (auto d : dims) n *= static_cast<std::size_t>(d);
        TensorEntry t{name, std::move(dims), std::vector<float>(n)};
        for (auto& v : t.data) v = (fill == 999.0f) ? dist(rng) : fill;
        tensors.push_back(std::move(t));
    };

    add("token_embd.weight", {D, VOCAB});
    add("output.weight", {D, VOCAB});
    add("output_norm.weight", {D}, 1.0f);
    add("loop_cond_up.weight", {CIN, CH});
    add("loop_cond_up.bias", {CH}, 0.0f);
    add("loop_cond_down.weight", {CH, CH});
    add("loop_cond_down.bias", {CH}, 0.0f);
    add("loop_entry_norm.weight", {D}, 1.0f);
    add("loop_entry_gamma.weight", {CH, D});
    add("loop_entry_gamma.bias", {D}, 0.0f);
    add("loop_entry_beta.weight", {CH, D});
    add("loop_entry_beta.bias", {D}, 0.0f);
    add("loop_input_mix.weight", {CH, D});
    add("loop_input_mix.bias", {D}, 0.0f);
    add("loop_exit_gate.weight", {CH, D});
    add("loop_exit_gate.bias", {D}, 0.0f);
    add("state_update.weight", {D, D});
    add("state_update.bias", {D}, 0.0f);
    add("state_alpha.weight", {D}, 0.0f);

    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        add(p + "attn_norm.weight", {D}, 1.0f);
        if (pattern[i] == 'M') {
            add(p + "attn_q.weight", {D, q_dim});
            add(p + "attn_k.weight", {D, k_dim});
            add(p + "attn_v.weight", {D, v_dim});
            add(p + "attn_gate.weight", {D, INNER});
            add(p + "ssm_alpha.weight", {D, R});
            add(p + "ssm_beta.weight", {D, beta_dim});
            add(p + "ssm_a", {R}, -0.5f);
            add(p + "ssm_dt.bias", {R}, -1.0f);
            add(p + "ssm_conv1d.weight", {K, conv_ch});
            add(p + "ssm_norm.weight", {INNER}, 1.0f);
            add(p + "ssm_out.weight", {INNER, D});
        } else if (pattern[i] == '*') {
            add(p + "attn_q.weight", {D, qwidth});
            add(p + "attn_k.weight", {D, kvwidth});
            add(p + "attn_v.weight", {D, kvwidth});
            add(p + "attn_output.weight", {qwidth, D});
        } else {
            add(p + "ffn_up.weight", {D, FFN});
            add(p + "ffn_down.weight", {FFN, D});
        }
        if (i >= IN_L) {
            add(p + "loop_adapter_down.weight", {D, RANK});
            add(p + "loop_adapter_gate.weight", {CH, RANK});
            add(p + "loop_adapter_gate.bias", {RANK}, 0.0f);
            add(p + "loop_adapter_up.weight", {RANK, D});
            add(p + "loop_beta.weight", {CH, D});
            add(p + "loop_beta.bias", {D}, 0.0f);
            add(p + "loop_gamma.weight", {CH, D});
            add(p + "loop_gamma.bias", {D}, 0.0f);
            add(p + "loop_gate.weight", {CH, D});
            add(p + "loop_gate.bias", {D}, 0.0f);
        }
    }

    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    if (!o) throw std::runtime_error("cannot write fixture: " + path);
    o.write("GGUF", 4);
    write_u32(o, 3);
    write_u64(o, tensors.size());
    write_u64(o, 26);
    kv_str(o, "general.architecture", "dory2");
    kv_u32(o, "dory2.block_count", static_cast<std::uint32_t>(pattern.size()));
    kv_u32(o, "dory2.input_layer_count", IN_L);
    kv_u32(o, "dory2.recurrent_layer_count", REC_L);
    kv_u32(o, "dory2.output_layer_count", OUT_L);
    kv_u32(o, "dory2.embedding_length", D);
    kv_u32(o, "dory2.feed_forward_length", FFN);
    kv_u32(o, "dory2.attention.head_count", H);
    kv_u32(o, "dory2.attention.head_count_kv", HKV);
    kv_u32(o, "dory2.attention.key_length", HD);
    kv_u32(o, "dory2.attention.value_length", HD);
    kv_f32(o, "dory2.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_u32(o, "dory2.context_length", CTX);
    kv_str(o, "dory2.layer_pattern", pattern);
    kv_str(o, "dory2.recurrent_kv_cache_mode", "per_loop");
    kv_u32(o, "dory2.num_loops", LOOPS);
    kv_u32(o, "dory2.loop_adapter_rank", RANK);
    kv_u32(o, "dory2.loop_conditioning.hidden_size", CH);
    kv_u32(o, "dory2.loop_conditioning.max_loops", LOOPS);
    kv_u32(o, "dory2.loop_input_mixing", 1);
    kv_u32(o, "dory2.ssm.conv_kernel", K);
    kv_u32(o, "dory2.ssm.group_count", G);
    kv_u32(o, "dory2.ssm.householder_count", HH);
    kv_u32(o, "dory2.ssm.inner_size", INNER);
    kv_u32(o, "dory2.ssm.state_size", S);
    kv_u32(o, "dory2.ssm.time_step_rank", R);

    std::uint64_t offset = 0;
    for (const auto& t : tensors) {
        write_str(o, t.name);
        write_u32(o, static_cast<std::uint32_t>(t.dims.size()));
        for (auto d : t.dims) write_u64(o, d);
        write_u32(o, 0); // F32
        write_u64(o, offset);
        const std::uint64_t bytes = t.data.size() * 4;
        offset += (bytes + 31) & ~std::uint64_t(31);
    }
    const auto align_pad = [&](std::ostream& s) {
        const auto pos = static_cast<std::uint64_t>(s.tellp());
        const auto pad = (32 - (pos % 32)) % 32;
        for (std::uint64_t i = 0; i < pad; ++i) s.put(0);
    };
    align_pad(o);
    for (const auto& t : tensors) {
        o.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size() * 4));
        align_pad(o);
    }
}

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("dory2_model_test FAILED: ") + msg);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "logit size mismatch");
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--inspect-header") {
        const auto spec = engine::cpu::inspect_dory2_gguf(argv[2]);
        std::printf("DORY2_HEADER_OK blocks=%zu (in=%zu rec=%zu out=%zu) ssm=%zu attn=%zu ffn=%zu loop_blks=%zu loops=%zu hh=%zu mode=%s vocab=%zu\n",
                    spec.block_count, spec.input_layer_count, spec.recurrent_layer_count, spec.output_layer_count,
                    spec.ssm_blocks, spec.attn_blocks, spec.ffn_blocks, spec.loop_blocks,
                    spec.num_loops, spec.ssm_householder_count, spec.recurrent_kv_cache_mode.c_str(), spec.vocab_size);
        return 0;
    }

    const std::string path = "dory2-synthetic-test.gguf";
    write_dory2_fixture(path);
    const auto spec = engine::cpu::inspect_dory2_gguf(path);
    require(spec.block_count == 6 && spec.ssm_blocks == 2 && spec.attn_blocks == 2 && spec.ffn_blocks == 2,
            "unexpected block counts");
    require(spec.loop_blocks == 3 && spec.num_loops == 2 && spec.ssm_householder_count == 3,
            "unexpected loop/householder spec");

    engine::cpu::Dory2Model m_fp32(path, 16, 64ULL << 20, false);
    engine::cpu::Dory2Model m_q8(path, 16, 64ULL << 20, true);
    const std::vector<std::int32_t> prompt = {1, 3, 5, 7};

    // Prefill vs token-by-token decode exact parity
    const auto pf = m_fp32.prefill(prompt);
    m_fp32.reset();
    std::vector<float> dec;
    for (auto t : prompt) dec = m_fp32.decode(t);
    const float pf_dec_err = max_abs_diff(pf, dec);
    require(pf_dec_err == 0.0f, "prefill vs decode parity mismatch");

    // Snapshot / restore round-trip exact parity
    const auto snap = m_fp32.snapshot();
    const auto next_a = m_fp32.decode(9);
    m_fp32.restore(snap);
    require(m_fp32.position() == prompt.size(), "restore position mismatch");
    const auto next_b = m_fp32.decode(9);
    require(max_abs_diff(next_a, next_b) == 0.0f, "snapshot/restore parity mismatch");

    // Reset parity
    m_fp32.reset();
    require(m_fp32.position() == 0, "reset position mismatch");
    require(max_abs_diff(pf, m_fp32.prefill(prompt)) == 0.0f, "reset parity mismatch");

    // Q8a vs FP32 parity (F32 tensors use FP32 path either way)
    require(max_abs_diff(pf, m_q8.prefill(prompt)) == 0.0f, "q8a vs fp32 parity mismatch");

    // Fail-closed: wrong kv metadata / malformed layer pattern
    bool threw = false;
    try { write_dory2_fixture(path, "M-?M-*"); (void)engine::cpu::inspect_dory2_gguf(path); }
    catch (const std::exception&) { threw = true; }
    require(threw, "invalid layer_pattern did not throw");

    std::remove(path.c_str());
    std::printf("dory2_model_test PASS (pf_dec_err=%.3e, snapshot/restore exact, fail-closed exact)\n", pf_dec_err);
    return 0;
}
