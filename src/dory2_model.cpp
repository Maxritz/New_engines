#include "engine/dory2_model.h"
#include "engine/gguf.h"
#include "engine/memory_preflight.h"
#include "engine/ops.h"
#include "engine/quant.h"
#include "engine/tensor.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace engine::cpu {
namespace {

const gguf::Metadata* find_meta(const gguf::Model& m, const std::string& key) {
    for (const auto& item : m.metadata) if (item.key == key) return &item;
    return nullptr;
}

std::size_t meta_u32(const gguf::Model& m, const std::string& key, bool required = true, std::size_t def = 0) {
    const auto* p = find_meta(m, key);
    if (!p) {
        if (required) throw std::runtime_error("missing dory2 metadata: " + key);
        return def;
    }
    if (p->type == 4 || p->type == 10) return static_cast<std::size_t>(std::get<std::uint64_t>(p->typed_value));
    if (p->type == 5 || p->type == 11) {
        const auto v = std::get<std::int64_t>(p->typed_value);
        if (v < 0) throw std::runtime_error("negative dory2 metadata: " + key);
        return static_cast<std::size_t>(v);
    }
    throw std::runtime_error("expected integer metadata: " + key);
}

float meta_f32(const gguf::Model& m, const std::string& key, float def = 1e-5f) {
    const auto* p = find_meta(m, key);
    if (!p) return def;
    if (p->type != 6) throw std::runtime_error("expected float32 metadata: " + key);
    return std::get<float>(p->typed_value);
}

bool meta_bool(const gguf::Model& m, const std::string& key, bool def = false) {
    const auto* p = find_meta(m, key);
    if (!p) return def;
    if (p->type == 7) return std::get<bool>(p->typed_value);
    if (p->type == 4 || p->type == 10) return std::get<std::uint64_t>(p->typed_value) != 0;
    if (p->type == 5 || p->type == 11) return std::get<std::int64_t>(p->typed_value) != 0;
    throw std::runtime_error("expected bool/integer metadata: " + key);
}

std::string meta_str(const gguf::Model& m, const std::string& key, bool required = true, const std::string& def = "") {
    const auto* p = find_meta(m, key);
    if (!p) {
        if (required) throw std::runtime_error("missing dory2 metadata: " + key);
        return def;
    }
    if (p->type != 8) throw std::runtime_error("expected string metadata: " + key);
    return p->value;
}

std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) throw std::overflow_error("dory2 dimension overflow");
    return a * b;
}

float sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
    const float e = std::exp(x);
    return e / (1.0f + e);
}

float softplus_f32(float x) {
    if (x > 20.0f) return x;
    return std::log1p(std::exp(x));
}

float silu_f32(float x) { return x * sigmoid_f32(x); }

const gguf::Tensor* find_tensor(const gguf::Model& m, const std::string& name) {
    for (const auto& t : m.tensors) if (t.name == name) return &t;
    return nullptr;
}

void check_tensor(const gguf::Model& m, const std::string& name, const std::vector<std::uint64_t>& shape) {
    const auto* t = find_tensor(m, name);
    if (!t || t->dimensions != shape || !t->byte_size)
        throw std::runtime_error("missing or invalid dory2 tensor: " + name);
}

Dory2Spec parse_and_validate_spec(const gguf::Model& m) {
    const auto* arch = find_meta(m, "general.architecture");
    if (!arch || arch->type != 8 || arch->value != "dory2")
        throw std::runtime_error("expected general.architecture=dory2");

    Dory2Spec s;
    const std::string a = "dory2.";
    s.block_count = meta_u32(m, a + "block_count");
    s.input_layer_count = meta_u32(m, a + "input_layer_count");
    s.recurrent_layer_count = meta_u32(m, a + "recurrent_layer_count");
    s.output_layer_count = meta_u32(m, a + "output_layer_count");
    s.embedding_length = meta_u32(m, a + "embedding_length");
    s.feed_forward_length = meta_u32(m, a + "feed_forward_length");
    s.head_count = meta_u32(m, a + "attention.head_count");
    s.head_count_kv = meta_u32(m, a + "attention.head_count_kv");
    s.key_length = meta_u32(m, a + "attention.key_length");
    s.value_length = meta_u32(m, a + "attention.value_length", false, s.key_length);
    s.rms_eps = meta_f32(m, a + "attention.layer_norm_rms_epsilon", 1e-5f);
    s.context_length = meta_u32(m, a + "context_length");
    s.layer_pattern = meta_str(m, a + "layer_pattern");
    s.recurrent_kv_cache_mode = meta_str(m, a + "recurrent_kv_cache_mode", false, "per_loop");
    s.num_loops = meta_u32(m, a + "num_loops", false, 1);
    s.loop_adapter_rank = meta_u32(m, a + "loop_adapter_rank");
    s.loop_cond_hidden = meta_u32(m, a + "loop_conditioning.hidden_size");
    s.loop_cond_max_loops = meta_u32(m, a + "loop_conditioning.max_loops", false, s.num_loops);
    s.loop_input_mixing = meta_bool(m, a + "loop_input_mixing", false);
    s.ssm_conv_kernel = meta_u32(m, a + "ssm.conv_kernel");
    s.ssm_group_count = meta_u32(m, a + "ssm.group_count");
    s.ssm_householder_count = meta_u32(m, a + "ssm.householder_count");
    s.ssm_inner_size = meta_u32(m, a + "ssm.inner_size");
    s.ssm_state_size = meta_u32(m, a + "ssm.state_size");
    s.ssm_time_step_rank = meta_u32(m, a + "ssm.time_step_rank");

    if (!s.block_count || s.block_count > 1024 || s.layer_pattern.size() != s.block_count)
        throw std::runtime_error("invalid dory2 block_count/layer_pattern length");
    if (s.input_layer_count >= s.block_count)
        throw std::runtime_error("invalid dory2 input_layer_count");
    if (s.input_layer_count + s.recurrent_layer_count + s.output_layer_count != s.block_count)
        throw std::runtime_error("dory2 layer counts do not sum to block_count");
    if (!s.embedding_length || !s.feed_forward_length || !s.head_count || !s.head_count_kv ||
        s.head_count % s.head_count_kv || !s.key_length || s.value_length != s.key_length ||
        !s.context_length || !(s.rms_eps > 0.0f) || !std::isfinite(s.rms_eps))
        throw std::runtime_error("invalid dory2 attention/model dimensions");
    if (!s.num_loops || s.num_loops > s.loop_cond_max_loops || !s.loop_adapter_rank || !s.loop_cond_hidden)
        throw std::runtime_error("invalid dory2 loop parameters");
    if (s.recurrent_kv_cache_mode != "per_loop")
        throw std::runtime_error("unsupported dory2 recurrent_kv_cache_mode: " + s.recurrent_kv_cache_mode);
    if (!s.ssm_conv_kernel || !s.ssm_group_count || !s.ssm_householder_count ||
        !s.ssm_state_size || !s.ssm_time_step_rank || s.ssm_time_step_rank % s.ssm_group_count ||
        !s.ssm_inner_size || s.ssm_inner_size % s.ssm_time_step_rank)
        throw std::runtime_error("invalid dory2 SSM dimensions");

    const auto* emb = find_tensor(m, "token_embd.weight");
    if (!emb || emb->dimensions.size() != 2 || emb->dimensions[0] != s.embedding_length ||
        !emb->dimensions[1] || emb->dimensions[1] > std::numeric_limits<std::int32_t>::max())
        throw std::runtime_error("invalid dory2 token_embd.weight");
    s.vocab_size = static_cast<std::size_t>(emb->dimensions[1]);
    check_tensor(m, "output.weight", {s.embedding_length, s.vocab_size});
    check_tensor(m, "output_norm.weight", {s.embedding_length});

    const auto* cond_up = find_tensor(m, "loop_cond_up.weight");
    if (!cond_up || cond_up->dimensions.size() != 2 || cond_up->dimensions[1] != s.loop_cond_hidden ||
        !cond_up->dimensions[0])
        throw std::runtime_error("invalid dory2 loop_cond_up.weight");
    s.loop_cond_input = static_cast<std::size_t>(cond_up->dimensions[0]);
    check_tensor(m, "loop_cond_up.bias", {s.loop_cond_hidden});
    check_tensor(m, "loop_cond_down.weight", {s.loop_cond_hidden, s.loop_cond_hidden});
    check_tensor(m, "loop_cond_down.bias", {s.loop_cond_hidden});
    check_tensor(m, "loop_entry_norm.weight", {s.embedding_length});
    check_tensor(m, "loop_entry_gamma.weight", {s.loop_cond_hidden, s.embedding_length});
    check_tensor(m, "loop_entry_gamma.bias", {s.embedding_length});
    check_tensor(m, "loop_entry_beta.weight", {s.loop_cond_hidden, s.embedding_length});
    check_tensor(m, "loop_entry_beta.bias", {s.embedding_length});
    check_tensor(m, "loop_input_mix.weight", {s.loop_cond_hidden, s.embedding_length});
    check_tensor(m, "loop_input_mix.bias", {s.embedding_length});
    check_tensor(m, "loop_exit_gate.weight", {s.loop_cond_hidden, s.embedding_length});
    check_tensor(m, "loop_exit_gate.bias", {s.embedding_length});
    check_tensor(m, "state_update.weight", {s.embedding_length, s.embedding_length});
    check_tensor(m, "state_update.bias", {s.embedding_length});
    check_tensor(m, "state_alpha.weight", {s.embedding_length});

    const std::size_t q_dim = checked_mul(s.ssm_group_count, s.ssm_state_size);
    const std::size_t k_dim = checked_mul(s.ssm_householder_count, q_dim);
    const std::size_t v_dim = checked_mul(s.ssm_householder_count, s.ssm_inner_size);
    const std::size_t conv_ch = q_dim + k_dim + v_dim;
    const std::size_t beta_dim = checked_mul(s.ssm_householder_count, s.ssm_time_step_rank);
    const std::size_t qwidth = checked_mul(s.head_count, s.key_length);
    const std::size_t kvwidth = checked_mul(s.head_count_kv, s.key_length);

    for (std::size_t i = 0; i < s.block_count; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        check_tensor(m, p + "attn_norm.weight", {s.embedding_length});
        const char ch = s.layer_pattern[i];
        if (ch == 'M') {
            ++s.ssm_blocks;
            check_tensor(m, p + "attn_q.weight", {s.embedding_length, q_dim});
            check_tensor(m, p + "attn_k.weight", {s.embedding_length, k_dim});
            check_tensor(m, p + "attn_v.weight", {s.embedding_length, v_dim});
            check_tensor(m, p + "attn_gate.weight", {s.embedding_length, s.ssm_inner_size});
            check_tensor(m, p + "ssm_alpha.weight", {s.embedding_length, s.ssm_time_step_rank});
            check_tensor(m, p + "ssm_beta.weight", {s.embedding_length, beta_dim});
            check_tensor(m, p + "ssm_a", {s.ssm_time_step_rank});
            check_tensor(m, p + "ssm_dt.bias", {s.ssm_time_step_rank});
            check_tensor(m, p + "ssm_conv1d.weight", {s.ssm_conv_kernel, conv_ch});
            check_tensor(m, p + "ssm_norm.weight", {s.ssm_inner_size});
            check_tensor(m, p + "ssm_out.weight", {s.ssm_inner_size, s.embedding_length});
        } else if (ch == '*') {
            ++s.attn_blocks;
            check_tensor(m, p + "attn_q.weight", {s.embedding_length, qwidth});
            check_tensor(m, p + "attn_k.weight", {s.embedding_length, kvwidth});
            check_tensor(m, p + "attn_v.weight", {s.embedding_length, kvwidth});
            check_tensor(m, p + "attn_output.weight", {qwidth, s.embedding_length});
        } else if (ch == '-') {
            ++s.ffn_blocks;
            check_tensor(m, p + "ffn_up.weight", {s.embedding_length, s.feed_forward_length});
            check_tensor(m, p + "ffn_down.weight", {s.feed_forward_length, s.embedding_length});
        } else {
            throw std::runtime_error(std::string("unsupported dory2 layer_pattern symbol: ") + ch);
        }
        if (i >= s.input_layer_count) {
            ++s.loop_blocks;
            check_tensor(m, p + "loop_adapter_down.weight", {s.embedding_length, s.loop_adapter_rank});
            check_tensor(m, p + "loop_adapter_gate.weight", {s.loop_cond_hidden, s.loop_adapter_rank});
            check_tensor(m, p + "loop_adapter_gate.bias", {s.loop_adapter_rank});
            check_tensor(m, p + "loop_adapter_up.weight", {s.loop_adapter_rank, s.embedding_length});
            check_tensor(m, p + "loop_beta.weight", {s.loop_cond_hidden, s.embedding_length});
            check_tensor(m, p + "loop_beta.bias", {s.embedding_length});
            check_tensor(m, p + "loop_gamma.weight", {s.loop_cond_hidden, s.embedding_length});
            check_tensor(m, p + "loop_gamma.bias", {s.embedding_length});
            check_tensor(m, p + "loop_gate.weight", {s.loop_cond_hidden, s.embedding_length});
            check_tensor(m, p + "loop_gate.bias", {s.embedding_length});
        }
    }
    return s;
}

std::vector<float> read_f32_vec(gguf::TensorFile& file, const gguf::Model& m,
                                const std::string& name, std::size_t expected,
                                std::uint64_t limit, std::uint64_t& used) {
    const auto* t = find_tensor(m, name);
    if (!t || t->type != 0 || t->byte_size != expected * 4)
        throw std::runtime_error("expected F32 tensor: " + name);
    if (t->byte_size > limit - used) throw std::runtime_error("dory2 weight allocation limit exceeded");
    used += t->byte_size;
    auto td = file.read(name, t->byte_size);
    std::vector<float> out(expected);
    for (std::size_t i = 0; i < expected; ++i) {
        std::uint32_t b = 0;
        for (int k = 0; k < 4; ++k) b |= std::uint32_t(td.bytes[i * 4 + k]) << (8 * k);
        float v = 0.0f;
        std::memcpy(&v, &b, sizeof(v));
        out[i] = v;
    }
    return out;
}

struct LoopCond {
    std::unique_ptr<Matrix> adapter_down, adapter_gate_w, adapter_up;
    std::unique_ptr<Matrix> beta_w, gamma_w, gate_w;
    std::vector<float> adapter_gate_b, beta_b, gamma_b, gate_b;
};

struct Block {
    char kind = 0; // 'M', '*', '-'
    std::vector<float> norm;
    // SSM ('M')
    std::unique_ptr<Matrix> ssm_q, ssm_k, ssm_v, ssm_gate, ssm_alpha, ssm_beta, ssm_out;
    std::vector<float> ssm_a, ssm_dt_bias, ssm_conv_w, ssm_norm;
    // ATTN ('*')
    std::unique_ptr<Matrix> q, k, v, o;
    // FFN ('-')
    std::unique_ptr<Matrix> ffn_up, ffn_down;
    // Loop conditioning & adapter (for blk >= input_layer_count)
    std::unique_ptr<LoopCond> loop;
    // Per-loop state slots (1 slot for prelude blocks, num_loops slots for loop blocks)
    std::vector<KVCache> kv_caches;
    std::vector<std::vector<float>> conv_states;  // [slot][conv_ch * (conv_kernel - 1)]
    std::vector<std::vector<float>> ssm_states;   // [slot][time_step_rank * head_vdim * state_size]
};

} // namespace

Dory2Spec inspect_dory2_gguf(const std::string& path) {
    const auto m = gguf::inspect_header(path);
    return parse_and_validate_spec(m);
}

struct Dory2Model::Impl {
    Dory2Spec spec;
    bool q8_activations = true;
    std::size_t context = 0, pos = 0;
    std::size_t q_dim = 0, k_dim = 0, v_dim = 0, conv_ch = 0, beta_dim = 0, head_vdim = 0;
    std::size_t qwidth = 0, kvwidth = 0;
    std::unique_ptr<Matrix> embedding, output;
    std::vector<float> output_norm;
    // Global loop conditioning
    std::unique_ptr<Matrix> cond_up_w, cond_down_w;
    std::vector<float> cond_up_b, cond_down_b;
    std::vector<float> entry_norm;
    std::unique_ptr<Matrix> entry_gamma_w, entry_beta_w, input_mix_w, exit_gate_w, state_update_w;
    std::vector<float> entry_gamma_b, entry_beta_b, input_mix_b, exit_gate_b, state_update_b, state_alpha;
    std::vector<Block> blocks;
    std::vector<float> latent_state;
    std::vector<std::vector<float>> loop_cond_vecs; // [num_loops][loop_cond_hidden]
    std::shared_ptr<const int> identity = std::make_shared<const int>(0);
    TensorObserver observer = nullptr;
    void* observer_user = nullptr;

    void observe(const char* name, std::size_t layer, const std::vector<float>& v) {
        if (observer) observer(observer_user, name, layer, v.data(), v.size());
    }

    void project(const Matrix& m, const float* x, float* y) const {
        if (q8_activations && m.supports_q8_activations() && m.cols() % 32 == 0) {
            auto packed = pack_ggml_cpu_q8_activations(x, 1, m.cols());
            m.multiply_q8(packed.data(), y, 1);
        } else {
            m.multiply(x, y);
        }
    }

    void project_add_bias(const Matrix& m, const std::vector<float>& bias, const float* x, float* y) const {
        project(m, x, y);
        for (std::size_t i = 0; i < bias.size(); ++i) y[i] += bias[i];
    }

    void build_loop_cond_embeddings() {
        loop_cond_vecs.assign(spec.num_loops, std::vector<float>(spec.loop_cond_hidden));
        std::vector<float> raw(spec.loop_cond_input, 0.0f), mid(spec.loop_cond_hidden);
        const std::size_t half = spec.loop_cond_input / 2;
        for (std::size_t li = 0; li < spec.num_loops; ++li) {
            const float step = static_cast<float>(li);
            for (std::size_t i = 0; i < half; ++i) {
                const float freq = std::exp(-std::log(10000.0f) * static_cast<float>(i) /
                                            static_cast<float>(std::max<std::size_t>(1, half)));
                raw[i] = std::sin(step * freq);
                if (half + i < spec.loop_cond_input) raw[half + i] = std::cos(step * freq);
            }
            project_add_bias(*cond_up_w, cond_up_b, raw.data(), mid.data());
            for (auto& v : mid) v = silu_f32(v);
            project_add_bias(*cond_down_w, cond_down_b, mid.data(), loop_cond_vecs[li].data());
        }
    }

    Impl(const std::string& path, std::size_t ctx, std::uint64_t limit, bool q8a)
        : q8_activations(q8a), context(ctx) {
        preflight_load(path, limit);
        gguf::TensorFile file(path);
        const auto& m = file.model();
        spec = parse_and_validate_spec(m);
        if (!ctx || ctx > spec.context_length)
            throw std::runtime_error("invalid dory2 context length");

        q_dim = checked_mul(spec.ssm_group_count, spec.ssm_state_size);
        k_dim = checked_mul(spec.ssm_householder_count, q_dim);
        v_dim = checked_mul(spec.ssm_householder_count, spec.ssm_inner_size);
        conv_ch = q_dim + k_dim + v_dim;
        beta_dim = checked_mul(spec.ssm_householder_count, spec.ssm_time_step_rank);
        head_vdim = spec.ssm_inner_size / spec.ssm_time_step_rank;
        qwidth = checked_mul(spec.head_count, spec.key_length);
        kvwidth = checked_mul(spec.head_count_kv, spec.key_length);

        std::uint64_t used = 0;
        auto load_mat = [&](const std::string& name, std::size_t cols, std::size_t rows) {
            const auto* t = find_tensor(m, name);
            if (!t || t->dimensions != std::vector<std::uint64_t>{cols, rows} || !t->byte_size)
                throw std::runtime_error("missing or invalid dory2 matrix: " + name);
            if (t->byte_size > limit - used) throw std::runtime_error("dory2 weight allocation limit exceeded");
            used += t->byte_size;
            return std::make_unique<Matrix>(file.read(name, t->byte_size));
        };
        auto load_vec = [&](const std::string& name, std::size_t n) {
            return read_f32_vec(file, m, name, n, limit, used);
        };

        const std::size_t D = spec.embedding_length;
        const std::size_t C = spec.loop_cond_hidden;
        embedding = load_mat("token_embd.weight", D, spec.vocab_size);
        output = load_mat("output.weight", D, spec.vocab_size);
        output_norm = load_vec("output_norm.weight", D);

        cond_up_w = load_mat("loop_cond_up.weight", spec.loop_cond_input, C);
        cond_up_b = load_vec("loop_cond_up.bias", C);
        cond_down_w = load_mat("loop_cond_down.weight", C, C);
        cond_down_b = load_vec("loop_cond_down.bias", C);
        entry_norm = load_vec("loop_entry_norm.weight", D);
        entry_gamma_w = load_mat("loop_entry_gamma.weight", C, D);
        entry_gamma_b = load_vec("loop_entry_gamma.bias", D);
        entry_beta_w = load_mat("loop_entry_beta.weight", C, D);
        entry_beta_b = load_vec("loop_entry_beta.bias", D);
        input_mix_w = load_mat("loop_input_mix.weight", C, D);
        input_mix_b = load_vec("loop_input_mix.bias", D);
        exit_gate_w = load_mat("loop_exit_gate.weight", C, D);
        exit_gate_b = load_vec("loop_exit_gate.bias", D);
        state_update_w = load_mat("state_update.weight", D, D);
        state_update_b = load_vec("state_update.bias", D);
        state_alpha = load_vec("state_alpha.weight", D);

        blocks.resize(spec.block_count);
        for (std::size_t i = 0; i < spec.block_count; ++i) {
            auto& blk = blocks[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            blk.kind = spec.layer_pattern[i];
            blk.norm = load_vec(p + "attn_norm.weight", D);
            const std::size_t n_slots = (i >= spec.input_layer_count) ? spec.num_loops : 1;
            if (blk.kind == 'M') {
                blk.ssm_q = load_mat(p + "attn_q.weight", D, q_dim);
                blk.ssm_k = load_mat(p + "attn_k.weight", D, k_dim);
                blk.ssm_v = load_mat(p + "attn_v.weight", D, v_dim);
                blk.ssm_gate = load_mat(p + "attn_gate.weight", D, spec.ssm_inner_size);
                blk.ssm_alpha = load_mat(p + "ssm_alpha.weight", D, spec.ssm_time_step_rank);
                blk.ssm_beta = load_mat(p + "ssm_beta.weight", D, beta_dim);
                blk.ssm_a = load_vec(p + "ssm_a", spec.ssm_time_step_rank);
                blk.ssm_dt_bias = load_vec(p + "ssm_dt.bias", spec.ssm_time_step_rank);
                blk.ssm_conv_w = load_vec(p + "ssm_conv1d.weight", spec.ssm_conv_kernel * conv_ch);
                blk.ssm_norm = load_vec(p + "ssm_norm.weight", spec.ssm_inner_size);
                blk.ssm_out = load_mat(p + "ssm_out.weight", spec.ssm_inner_size, D);
                blk.conv_states.assign(n_slots, std::vector<float>(conv_ch * (spec.ssm_conv_kernel - 1), 0.0f));
                blk.ssm_states.assign(n_slots, std::vector<float>(spec.ssm_time_step_rank * head_vdim * spec.ssm_state_size, 0.0f));
            } else if (blk.kind == '*') {
                blk.q = load_mat(p + "attn_q.weight", D, qwidth);
                blk.k = load_mat(p + "attn_k.weight", D, kvwidth);
                blk.v = load_mat(p + "attn_v.weight", D, kvwidth);
                blk.o = load_mat(p + "attn_output.weight", qwidth, D);
                blk.kv_caches.reserve(n_slots);
                for (std::size_t s = 0; s < n_slots; ++s) blk.kv_caches.emplace_back(kvwidth, ctx);
            } else {
                blk.ffn_up = load_mat(p + "ffn_up.weight", D, spec.feed_forward_length);
                blk.ffn_down = load_mat(p + "ffn_down.weight", spec.feed_forward_length, D);
            }
            if (i >= spec.input_layer_count) {
                blk.loop = std::make_unique<LoopCond>();
                blk.loop->adapter_down = load_mat(p + "loop_adapter_down.weight", D, spec.loop_adapter_rank);
                blk.loop->adapter_gate_w = load_mat(p + "loop_adapter_gate.weight", C, spec.loop_adapter_rank);
                blk.loop->adapter_gate_b = load_vec(p + "loop_adapter_gate.bias", spec.loop_adapter_rank);
                blk.loop->adapter_up = load_mat(p + "loop_adapter_up.weight", spec.loop_adapter_rank, D);
                blk.loop->beta_w = load_mat(p + "loop_beta.weight", C, D);
                blk.loop->beta_b = load_vec(p + "loop_beta.bias", D);
                blk.loop->gamma_w = load_mat(p + "loop_gamma.weight", C, D);
                blk.loop->gamma_b = load_vec(p + "loop_gamma.bias", D);
                blk.loop->gate_w = load_mat(p + "loop_gate.weight", C, D);
                blk.loop->gate_b = load_vec(p + "loop_gate.bias", D);
            }
        }
        latent_state.assign(D, 0.0f);
        build_loop_cond_embeddings();
    }

    struct Transaction {
        Impl& model;
        std::size_t position;
        std::vector<float> saved_latent;
        std::vector<std::vector<std::vector<float>>> saved_conv, saved_ssm;
        bool committed = false;
        explicit Transaction(Impl& m) : model(m), position(m.pos), saved_latent(m.latent_state) {
            saved_conv.reserve(m.blocks.size());
            saved_ssm.reserve(m.blocks.size());
            for (const auto& b : m.blocks) {
                saved_conv.push_back(b.conv_states);
                saved_ssm.push_back(b.ssm_states);
            }
        }
        ~Transaction() {
            if (committed) return;
            model.pos = position;
            model.latent_state = std::move(saved_latent);
            for (std::size_t i = 0; i < model.blocks.size(); ++i) {
                if (model.blocks[i].kind == '*') {
                    for (auto& kv : model.blocks[i].kv_caches) kv.rewind(position);
                } else if (model.blocks[i].kind == 'M') {
                    model.blocks[i].conv_states = std::move(saved_conv[i]);
                    model.blocks[i].ssm_states = std::move(saved_ssm[i]);
                }
            }
        }
    };

    void run_ssm(Block& blk, std::size_t slot, const float* n, float* out) {
        std::vector<float> qkv(conv_ch), conv_out(conv_ch), gate(spec.ssm_inner_size);
        std::vector<float> alpha(spec.ssm_time_step_rank), beta(beta_dim), y(spec.ssm_inner_size, 0.0f);
        project(*blk.ssm_q, n, qkv.data());
        project(*blk.ssm_k, n, qkv.data() + q_dim);
        project(*blk.ssm_v, n, qkv.data() + q_dim + k_dim);
        project(*blk.ssm_gate, n, gate.data());
        project(*blk.ssm_alpha, n, alpha.data());
        project(*blk.ssm_beta, n, beta.data());

        // Causal depthwise Conv1d + SiLU
        const std::size_t K = spec.ssm_conv_kernel;
        auto& cs = blk.conv_states[slot];
        for (std::size_t c = 0; c < conv_ch; ++c) {
            float acc = 0.0f;
            for (std::size_t k = 0; k + 1 < K; ++k) acc += cs[c * (K - 1) + k] * blk.ssm_conv_w[k * conv_ch + c];
            acc += qkv[c] * blk.ssm_conv_w[(K - 1) * conv_ch + c];
            conv_out[c] = silu_f32(acc);
            for (std::size_t k = 0; k + 2 < K; ++k) cs[c * (K - 1) + k] = cs[c * (K - 1) + k + 1];
            if (K >= 2) cs[c * (K - 1) + (K - 2)] = qkv[c];
        }

        // Multi-step Householder-DeltaNet state transition across H householder factors
        const std::size_t H = spec.ssm_householder_count;
        const std::size_t R = spec.ssm_time_step_rank;
        const std::size_t G = spec.ssm_group_count;
        const std::size_t S = spec.ssm_state_size;
        const std::size_t heads_per_g = R / G;
        const float* q_ptr = conv_out.data();
        const float* k_base = conv_out.data() + q_dim;
        const float* v_base = conv_out.data() + q_dim + k_dim;
        auto& st = blk.ssm_states[slot];
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(S));

        for (std::size_t r = 0; r < R; ++r) {
            const std::size_t g = r / heads_per_g;
            const float decay = std::exp(blk.ssm_a[r] * softplus_f32(alpha[r] + blk.ssm_dt_bias[r]));
            float* sr = st.data() + r * head_vdim * S;
            for (std::size_t i = 0; i < head_vdim * S; ++i) sr[i] *= decay;
            const float* qg = q_ptr + g * S;
            for (std::size_t h = 0; h < H; ++h) {
                const float bh = sigmoid_f32(beta[h * R + r]);
                const float* kh = k_base + h * q_dim + g * S;
                const float* vh = v_base + h * spec.ssm_inner_size + r * head_vdim;
                for (std::size_t vd = 0; vd < head_vdim; ++vd) {
                    float* row = sr + vd * S;
                    float pred = 0.0f;
                    for (std::size_t s = 0; s < S; ++s) pred += row[s] * kh[s];
                    const float err = bh * (vh[vd] - pred);
                    for (std::size_t s = 0; s < S; ++s) row[s] += err * kh[s];
                }
            }
            for (std::size_t vd = 0; vd < head_vdim; ++vd) {
                const float* row = sr + vd * S;
                float acc = 0.0f;
                for (std::size_t s = 0; s < S; ++s) acc += row[s] * qg[s];
                y[r * head_vdim + vd] = acc * q_scale;
            }
        }
        std::vector<float> yn(spec.ssm_inner_size);
        rms_norm_ggml(y.data(), blk.ssm_norm.data(), yn.data(), spec.ssm_inner_size, spec.rms_eps);
        for (std::size_t i = 0; i < spec.ssm_inner_size; ++i) yn[i] *= silu_f32(gate[i]);
        project(*blk.ssm_out, yn.data(), out);
    }

    void run_block(Block& blk, std::size_t block_idx, std::size_t slot, std::vector<float>& x,
                   const std::vector<float>* cond) {
        const std::size_t D = spec.embedding_length;
        std::vector<float> n(D), out(D);
        rms_norm_ggml(x.data(), blk.norm.data(), n.data(), D, spec.rms_eps);
        if (blk.loop && cond) {
            std::vector<float> gamma(D), beta(D);
            project_add_bias(*blk.loop->gamma_w, blk.loop->gamma_b, cond->data(), gamma.data());
            project_add_bias(*blk.loop->beta_w, blk.loop->beta_b, cond->data(), beta.data());
            for (std::size_t i = 0; i < D; ++i) n[i] = n[i] * (1.0f + gamma[i]) + beta[i];
        }
        if (blk.kind == 'M') {
            run_ssm(blk, slot, n.data(), out.data());
        } else if (blk.kind == '*') {
            std::vector<float> q(qwidth), k(kvwidth), v(kvwidth), attn(qwidth);
            project(*blk.q, n.data(), q.data());
            project(*blk.k, n.data(), k.data());
            project(*blk.v, n.data(), v.data());
            auto& cache = blk.kv_caches[slot];
            if (!cache.append(k.data(), v.data())) throw std::runtime_error("dory2 KV append failed");
            const std::size_t group = spec.head_count / spec.head_count_kv;
            std::vector<double> scores(std::max<std::size_t>(1, group) * (pos + 1 + spec.key_length));
            if (!attention_gqa_head_blocked(q.data(), cache.keys(), cache.values(), attn.data(),
                                            scores.data(), pos + 1, spec.head_count, spec.head_count_kv,
                                            spec.key_length, qwidth, kvwidth))
                throw std::runtime_error("dory2 GQA attention failed");
            project(*blk.o, attn.data(), out.data());
        } else {
            std::vector<float> up(spec.feed_forward_length);
            project(*blk.ffn_up, n.data(), up.data());
            for (auto& v : up) { const float r = v > 0.0f ? v : 0.0f; v = r * r; }
            project(*blk.ffn_down, up.data(), out.data());
        }
        if (blk.loop && cond) {
            std::vector<float> ad(spec.loop_adapter_rank), ag(spec.loop_adapter_rank), au(D), gate(D);
            project(*blk.loop->adapter_down, n.data(), ad.data());
            project_add_bias(*blk.loop->adapter_gate_w, blk.loop->adapter_gate_b, cond->data(), ag.data());
            for (std::size_t i = 0; i < ad.size(); ++i) ad[i] = silu_f32(ad[i]) * sigmoid_f32(ag[i]);
            project(*blk.loop->adapter_up, ad.data(), au.data());
            project_add_bias(*blk.loop->gate_w, blk.loop->gate_b, cond->data(), gate.data());
            for (std::size_t i = 0; i < D; ++i) x[i] += sigmoid_f32(gate[i]) * (out[i] + au[i]);
        } else {
            for (std::size_t i = 0; i < D; ++i) x[i] += out[i];
        }
        observe("block_out", block_idx, x);
    }

    std::vector<float> step(std::int32_t token) {
        if (token < 0 || std::size_t(token) >= spec.vocab_size) throw std::out_of_range("dory2 token out of range");
        if (pos >= context) throw std::out_of_range("dory2 context exceeded");
        const std::size_t D = spec.embedding_length;
        std::vector<float> x(D), h_in(D), h_norm(D), gamma(D), beta(D), mix(D), exit_g(D), st_upd(D);
        embedding->row(token, x.data());
        observe("token_embd", std::size_t(-1), x);

        for (std::size_t i = 0; i < spec.input_layer_count; ++i) {
            run_block(blocks[i], i, 0, x, nullptr);
        }
        h_in = x;
        for (std::size_t loop_idx = 0; loop_idx < spec.num_loops; ++loop_idx) {
            const auto& cond = loop_cond_vecs[loop_idx];
            rms_norm_ggml(x.data(), entry_norm.data(), h_norm.data(), D, spec.rms_eps);
            project_add_bias(*entry_gamma_w, entry_gamma_b, cond.data(), gamma.data());
            project_add_bias(*entry_beta_w, entry_beta_b, cond.data(), beta.data());
            project_add_bias(*input_mix_w, input_mix_b, cond.data(), mix.data());
            for (std::size_t i = 0; i < D; ++i) {
                const float g = sigmoid_f32(mix[i]);
                const float modulated = h_norm[i] * (1.0f + gamma[i]) + beta[i];
                x[i] = spec.loop_input_mixing ? (g * h_in[i] + (1.0f - g) * modulated) : modulated;
                x[i] += latent_state[i];
            }
            for (std::size_t i = spec.input_layer_count; i < spec.block_count; ++i) {
                run_block(blocks[i], i, loop_idx, x, &cond);
            }
            project_add_bias(*exit_gate_w, exit_gate_b, cond.data(), exit_g.data());
            project_add_bias(*state_update_w, state_update_b, x.data(), st_upd.data());
            for (std::size_t i = 0; i < D; ++i) {
                const float a = sigmoid_f32(state_alpha[i]);
                latent_state[i] = a * latent_state[i] + (1.0f - a) * std::tanh(st_upd[i]);
                const float eg = sigmoid_f32(exit_g[i]);
                x[i] = eg * x[i] + (1.0f - eg) * h_in[i];
            }
        }
        std::vector<float> normed(D), logits(spec.vocab_size);
        rms_norm_ggml(x.data(), output_norm.data(), normed.data(), D, spec.rms_eps);
        observe("result_norm", std::size_t(-1), normed);
        project(*output, normed.data(), logits.data());
        for (float f : logits) if (!std::isfinite(f)) throw std::runtime_error("dory2 non-finite logits");
        observe("result_output", std::size_t(-1), logits);
        ++pos;
        return logits;
    }
};

Dory2Model::Dory2Model(const std::string& path, std::size_t context, std::uint64_t max_weight_bytes,
                       bool q8_activations)
    : impl_(std::make_unique<Impl>(path, context, max_weight_bytes, q8_activations)) {}
Dory2Model::~Dory2Model() = default;
Dory2Model::Dory2Model(Dory2Model&&) noexcept = default;
Dory2Model& Dory2Model::operator=(Dory2Model&&) noexcept = default;
const Dory2Spec& Dory2Model::spec() const noexcept { return impl_->spec; }
std::size_t Dory2Model::position() const noexcept { return impl_->pos; }
std::size_t Dory2Model::vocab_size() const noexcept { return impl_->spec.vocab_size; }

std::vector<float> Dory2Model::decode(std::int32_t token) {
    Impl::Transaction txn(*impl_);
    auto out = impl_->step(token);
    txn.committed = true;
    return out;
}

std::vector<float> Dory2Model::prefill(const std::vector<std::int32_t>& tokens) {
    if (tokens.empty() || tokens.size() > impl_->context - impl_->pos)
        throw std::invalid_argument("invalid dory2 prefill length");
    Impl::Transaction txn(*impl_);
    std::vector<float> out;
    for (auto t : tokens) out = impl_->step(t);
    txn.committed = true;
    return out;
}

Dory2Model::Snapshot Dory2Model::snapshot() const {
    Snapshot s;
    s.owner_ = impl_->identity;
    s.pos_ = impl_->pos;
    s.latent_state_ = impl_->latent_state;
    for (const auto& b : impl_->blocks) {
        if (b.kind == '*') {
            for (const auto& kv : b.kv_caches) {
                const std::size_t cnt = kv.size() * impl_->kvwidth;
                s.keys_.emplace_back(cnt ? std::vector<float>(kv.keys(), kv.keys() + cnt) : std::vector<float>{});
                s.values_.emplace_back(cnt ? std::vector<float>(kv.values(), kv.values() + cnt) : std::vector<float>{});
            }
        } else if (b.kind == 'M') {
            for (const auto& cs : b.conv_states) s.ssm_conv_.push_back(cs);
            for (const auto& ss : b.ssm_states) s.ssm_state_.push_back(ss);
        }
    }
    return s;
}

void Dory2Model::restore(const Snapshot& s) {
    if (s.owner_ != impl_->identity || s.pos_ > impl_->context ||
        s.latent_state_.size() != impl_->spec.embedding_length)
        throw std::invalid_argument("foreign or invalid dory2 snapshot");
    std::size_t kvi = 0, ssmi = 0;
    for (const auto& b : impl_->blocks) {
        if (b.kind == '*') {
            for (std::size_t sl = 0; sl < b.kv_caches.size(); ++sl) {
                if (kvi >= s.keys_.size() || kvi >= s.values_.size() ||
                    s.keys_[kvi].size() != s.pos_ * impl_->kvwidth ||
                    s.values_[kvi].size() != s.pos_ * impl_->kvwidth)
                    throw std::invalid_argument("invalid dory2 KV snapshot");
                ++kvi;
            }
        } else if (b.kind == 'M') {
            for (std::size_t sl = 0; sl < b.conv_states.size(); ++sl) {
                if (ssmi >= s.ssm_conv_.size() || ssmi >= s.ssm_state_.size() ||
                    s.ssm_conv_[ssmi].size() != b.conv_states[sl].size() ||
                    s.ssm_state_[ssmi].size() != b.ssm_states[sl].size())
                    throw std::invalid_argument("invalid dory2 SSM snapshot");
                ++ssmi;
            }
        }
    }
    if (kvi != s.keys_.size() || ssmi != s.ssm_conv_.size())
        throw std::invalid_argument("dory2 snapshot slot count mismatch");
    kvi = 0; ssmi = 0;
    for (auto& b : impl_->blocks) {
        if (b.kind == '*') {
            for (auto& kv : b.kv_caches) {
                kv.reset();
                for (std::size_t t = 0; t < s.pos_; ++t)
                    kv.append(s.keys_[kvi].data() + t * impl_->kvwidth, s.values_[kvi].data() + t * impl_->kvwidth);
                ++kvi;
            }
        } else if (b.kind == 'M') {
            for (std::size_t sl = 0; sl < b.conv_states.size(); ++sl) {
                b.conv_states[sl] = s.ssm_conv_[ssmi];
                b.ssm_states[sl] = s.ssm_state_[ssmi];
                ++ssmi;
            }
        }
    }
    impl_->latent_state = s.latent_state_;
    impl_->pos = s.pos_;
}

void Dory2Model::reset() noexcept {
    impl_->pos = 0;
    std::fill(impl_->latent_state.begin(), impl_->latent_state.end(), 0.0f);
    for (auto& b : impl_->blocks) {
        for (auto& kv : b.kv_caches) kv.reset();
        for (auto& cs : b.conv_states) std::fill(cs.begin(), cs.end(), 0.0f);
        for (auto& ss : b.ssm_states) std::fill(ss.begin(), ss.end(), 0.0f);
    }
}

void Dory2Model::set_tensor_observer(TensorObserver obs, void* user) noexcept {
    impl_->observer = obs;
    impl_->observer_user = user;
}

} // namespace engine::cpu
