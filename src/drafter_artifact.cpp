#include "engine/drafter_artifact.h"
#include "engine/gguf.h"
#include "engine/tuning.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <set>
#include <sstream>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace engine::cpu {

// ---------------- SHA-256 (FIPS 180-4) ----------------
namespace {
class Sha256 {
  static constexpr std::uint32_t K[64] = {
      0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
      0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
      0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
      0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
      0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
      0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
      0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
      0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
  std::uint32_t h_[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  std::uint64_t len_ = 0;
  std::uint8_t buf_[64]{}; std::size_t buflen_ = 0;
  static std::uint32_t rotr(std::uint32_t x, std::uint32_t n) { return (x >> n) | (x << (32 - n)); }
  void block(const std::uint8_t* p) {
    std::uint32_t w[64];
    for (std::size_t i = 0; i < 16; ++i) w[i] = (std::uint32_t(p[i*4]) << 24) | (std::uint32_t(p[i*4+1]) << 16) | (std::uint32_t(p[i*4+2]) << 8) | p[i*4+3];
    for (std::size_t i = 16; i < 64; ++i) {
        std::uint32_t sigma0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
        std::uint32_t sigma1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + sigma0 + w[i-7] + sigma1;
    }
    std::uint32_t a=h_[0],b=h_[1],c=h_[2],d=h_[3],e=h_[4],f=h_[5],g=h_[6],hh=h_[7];
    for (std::size_t i = 0; i < 64; ++i) {
      std::uint32_t S1 = rotr(e,6)^rotr(e,11)^rotr(e,25);
      std::uint32_t ch = (e&f)^(~e&g);
      std::uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      std::uint32_t S0 = rotr(a,2)^rotr(a,13)^rotr(a,22);
      std::uint32_t mj = (a&b)^(a&c)^(b&c);
      std::uint32_t t2 = S0 + mj;
      hh=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    h_[0]+=a;h_[1]+=b;h_[2]+=c;h_[3]+=d;h_[4]+=e;h_[5]+=f;h_[6]+=g;h_[7]+=hh;
  }
public:
  void update(const std::uint8_t* p, std::size_t n) {
    len_ += n;
    while (n > 0) {
      if (buflen_ == 64) { block(buf_); buflen_ = 0; }
      std::size_t need = 64 - buflen_;
      std::size_t take = (n < need) ? n : need;
      std::memcpy(buf_ + buflen_, p, take);
      buflen_ += take; p += take; n -= take;
    }
  }
  std::string final_raw() {
    const std::uint64_t total_bits = len_ * 8ull;
    uint8_t pad = 0x80;
    update(&pad, 1);
    auto zero = std::uint8_t{0};
    while (buflen_ != 56) update(&zero, 1);
    std::uint8_t lb[8];
    for (std::size_t i = 0; i < 8; ++i) lb[i] = std::uint8_t((total_bits >> (56 - 8*i)) & 0xff);
    update(lb, 8);
    // Flush the final padded block (buflen_ == 64 after the length update).
    if (buflen_ == 64) { block(buf_); buflen_ = 0; }
    std::string out;
    out.reserve(32);
    for (std::uint32_t x : h_) {
        out.push_back(std::uint8_t(x >> 24));
        out.push_back(std::uint8_t(x >> 16));
        out.push_back(std::uint8_t(x >> 8));
        out.push_back(std::uint8_t(x));
    }
    return out;
  }
  static std::string hex(const std::string& raw) {
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) {
        out.push_back(digits[c >> 4]);
        out.push_back(digits[c & 0x0f]);
    }
    return out;
  }
};

static uint32_t u32le(const std::uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
static uint64_t u64le(const std::uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}
static void put_u32le(std::uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i)) & 0xff;
}
static void put_u64le(std::uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = uint8_t(v >> (8 * i)) & 0xff;
}
}  // namespace

// ---------------- SHA-256 ----------------
static std::string sha256_bytes_raw(const std::uint8_t* bytes, std::size_t n) {
    Sha256 sha;
    sha.update(bytes, n);
    return sha.final_raw();
}

// ---------------- Artifact payload layout ----------------
static std::uint64_t expected_payload_len(std::uint32_t width, std::uint32_t vocab) {
    return uint64_t(width * (vocab + width + vocab)) * 4ull;
}

static bool parse_float_payload(const std::uint8_t* payload, std::uint64_t len,
                                std::uint32_t width, std::uint32_t vocab,
                                std::vector<float>& hidden, std::vector<float>& recurrent,
                                std::vector<float>& logits, std::string& reason) {
    uint64_t hidden_bytes = uint64_t(vocab) * width * 4ull;       // vocab * width floats
    uint64_t recurrent_bytes = uint64_t(width) * width * 4ull;    // width * width floats
    uint64_t logits_bytes = hidden_bytes;
    uint64_t total_bytes = hidden_bytes + recurrent_bytes + logits_bytes;
    if (len != total_bytes) {
        reason = "payload length mismatch: expected " + std::to_string(expected_payload_len(width, vocab)) + " bytes, got " + std::to_string(len);
        return false;
    }
    auto find_floats = [&](std::uint64_t byte_offset, std::uint64_t float_count, std::vector<float>& out, const char* name) {
        if (byte_offset + float_count * 4 > len) {
            reason = std::string("payload block ") + name + " truncated";
            return false;
        }
        for (std::uint64_t i = 0; i < float_count; ++i) {
            uint32_t bits = 0;
            const std::uint8_t* p = payload + byte_offset + i * 4;
            for (int j = 0; j < 4; ++j) bits |= uint32_t(p[j]) << (8 * j);
            float v;
            std::memcpy(&v, &bits, 4);
            if (!std::isfinite(v)) {
                reason = std::string("payload block ") + name + " contains non-finite value at " + std::to_string(i);
                return false;
            }
            out.push_back(v);
        }
        return true;
    };
    hidden.clear(); recurrent.clear(); logits.clear();
    if (!find_floats(0, uint64_t(vocab) * width, hidden, "hidden")) return false;
    if (!find_floats(hidden_bytes, uint64_t(width) * width, recurrent, "recurrent")) return false;
    if (!find_floats(hidden_bytes + recurrent_bytes, uint64_t(vocab) * width, logits, "logits")) return false;
    return true;
}

// ---------------- Load ----------------
DrafterArtifact load_drafter(const std::string& path, std::string* notice) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("drafter artifact not found: " + path);
    std::uint64_t file_size = uint64_t(in.tellg());
    in.seekg(0);
    std::vector<std::uint8_t> raw(file_size);
    if (!in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(file_size)))
        throw std::runtime_error("drafter artifact unreadable: " + path);
    if (file_size < 256) throw std::runtime_error("drafter artifact too small (<256 bytes): " + path);
    if (std::memcmp(raw.data(), "NESDRAFT", 8) != 0)
        throw std::runtime_error("drafter artifact has bad magic: " + path);
    uint32_t version = u32le(raw.data() + 8);
    if (version != 1) throw std::runtime_error("unsupported drafter artifact version: " + std::to_string(version));

    DrafterArtifact a;
    a.width = u32le(raw.data() + 12);
    a.vocab = u32le(raw.data() + 16);
    a.layers = u32le(raw.data() + 20);
    a.max_draft = u32le(raw.data() + 24);
    if (a.width == 0 || a.vocab == 0 || a.layers != 1)
        throw std::runtime_error("invalid drafter artifact geometry: " + path);
    if (a.max_draft == 0)
        throw std::runtime_error("invalid drafter artifact: max_draft must be >= 1");

    // payload_len at offset 60
    std::uint64_t payload_len = u64le(raw.data() + 60);
    std::string pinned_raw(reinterpret_cast<const char*>(raw.data() + 28), 32);
    const std::uint8_t* payload = raw.data() + 256;
    if (file_size != 256 + payload_len)
        throw std::runtime_error("drafter artifact payload does not fill the file: expected " + std::to_string(256 + payload_len) + " bytes, got " + std::to_string(file_size));

    std::string sha_raw = sha256_bytes_raw(payload, payload_len);
    std::string sha_hex = Sha256::hex(sha_raw);
    if (sha_raw != pinned_raw) {
        if (notice) *notice = std::string("payload SHA-256 mismatch: pinned=") + Sha256::hex(pinned_raw) + " actual=" + sha_hex;
        throw std::runtime_error("drafter artifact SHA mismatch (fail-closed): " + path);
    }

    std::vector<float> hidden, recurrent, logits;
    std::string reason;
    if (!parse_float_payload(payload, payload_len, a.width, a.vocab, hidden, recurrent, logits, reason))
        throw std::runtime_error("drafter artifact payload invalid: " + reason);
    a.payload_sha256 = sha_hex;
    a.hidden_weights = hidden;
    a.recurrent_weights = recurrent;
    a.logits_weights = logits;
    return a;
}

// ---------------- Write ----------------
bool write_drafter(const std::string& path, const DrafterArtifact& artifact) {
    if (artifact.width == 0 || artifact.vocab == 0 || artifact.layers != 1 || artifact.max_draft == 0)
        return false;
    if (artifact.hidden_weights.size() != std::size_t(artifact.vocab) * artifact.width ||
        artifact.recurrent_weights.size() != std::size_t(artifact.width) * artifact.width ||
        artifact.logits_weights.size() != std::size_t(artifact.vocab) * artifact.width)
        return false;

    // Build payload
    std::vector<std::uint8_t> payload(expected_payload_len(artifact.width, artifact.vocab));
    auto write_floats = [&](const std::vector<float>& v, std::uint64_t offset) {
        for (std::size_t i = 0; i < v.size(); ++i) {
            std::uint32_t bits;
            std::memcpy(&bits, &v[i], 4);
            std::uint8_t* p = payload.data() + offset + i * 4;
            for (int j = 0; j < 4; ++j) p[j] = uint8_t(bits >> (8 * j)) & 0xff;
        }
    };
    write_floats(artifact.hidden_weights, 0);
    auto hidden_off = std::uint64_t(artifact.vocab) * artifact.width * 4ull;
    write_floats(artifact.recurrent_weights, hidden_off);
    auto recurrent_off = hidden_off + std::uint64_t(artifact.width) * artifact.width * 4ull;
    write_floats(artifact.logits_weights, recurrent_off);

    std::string sha_raw = sha256_bytes_raw(payload.data(), payload.size());
    std::string sha_hex = Sha256::hex(sha_raw);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    // header
    std::uint8_t hdr[256] = {0};
    std::memcpy(hdr, "NESDRAFT", 8);
    put_u32le(hdr + 8, 1);
    put_u32le(hdr + 12, artifact.width);
    put_u32le(hdr + 16, artifact.vocab);
    put_u32le(hdr + 20, artifact.layers);
    put_u32le(hdr + 24, artifact.max_draft);
    std::memcpy(hdr + 28, sha_raw.data(), 32);
    put_u64le(hdr + 60, payload.size());
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
    if (!out) return false;
    out.flush();
    return bool(out);
}

// ---------------- Validation ----------------
bool validate_drafter_payload(const DrafterArtifact& artifact, std::string& reason) {
    if (artifact.width == 0 || artifact.vocab == 0) { reason = "zero geometry"; return false; }
    if (artifact.hidden_weights.size() != std::size_t(artifact.vocab) * artifact.width) { reason = "hidden weights size mismatch"; return false; }
    if (artifact.recurrent_weights.size() != std::size_t(artifact.width) * artifact.width) { reason = "recurrent weights size mismatch"; return false; }
    if (artifact.logits_weights.size() != std::size_t(artifact.vocab) * artifact.width) { reason = "logits weights size mismatch"; return false; }
    for (float v : artifact.hidden_weights) if (!std::isfinite(v)) { reason = "non-finite hidden weight"; return false; }
    for (float v : artifact.recurrent_weights) if (!std::isfinite(v)) { reason = "non-finite recurrent weight"; return false; }
    for (float v : artifact.logits_weights) if (!std::isfinite(v)) { reason = "non-finite logits weight"; return false; }
    return true;
}

// ---------------- Tune-once cache ----------------
static bool read_cache_file(const std::string& path, std::string* artifact_sha256, std::string* machine_fingerprint, std::uint64_t* call_count, std::vector<float>* logits) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    auto read_f32 = [&](const std::string& name, std::vector<float>* out_vec) {
        auto found = line.find(name + "=");
        if (found == std::string::npos) return;
        auto v = line.substr(found + std::string(name).size() + 1);
        std::istringstream ss(v);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            out_vec->push_back(std::stof(tok));
        }
    };
    while (std::getline(in, line)) {
        if (line.rfind("artifact_sha256=", 0) == 0) *artifact_sha256 = line.substr(std::string("artifact_sha256=").size());
        else if (line.rfind("machine_fingerprint=", 0) == 0) *machine_fingerprint = line.substr(std::string("machine_fingerprint=").size());
        else if (line.rfind("call_count=", 0) == 0) *call_count = std::strtoull(line.substr(std::string("call_count=").size()).c_str(), nullptr, 10);
        else if (line.rfind("logits=", 0) == 0) read_f32("logits", logits);
    }
    return !artifact_sha256->empty() && !machine_fingerprint->empty();
}

bool tune_once_lookup(const std::string& cache_path, const std::string& artifact_sha256,
                      const std::string& machine_fingerprint, TuneOnceCache& out) {
    std::string stored_sha, stored_fp;
    std::uint64_t calls = 0;
    std::vector<float> logits;
    if (!read_cache_file(cache_path, &stored_sha, &stored_fp, &calls, &logits))
        return false;
    if (stored_sha != artifact_sha256 || stored_fp != machine_fingerprint)
        return false;  // stale: must be re-derived
    out.usable = true;
    out.artifact_sha256 = stored_sha;
    out.machine_fingerprint = stored_fp;
    out.last_probed_logits = logits;
    out.call_count = calls;
    return true;
}

bool tune_once_store(const std::string& cache_path, const std::string& artifact_sha256,
                     const std::string& machine_fingerprint, const TuneOnceCache& cache) {
    std::ofstream out(cache_path);
    if (!out) return false;
    out << "artifact_sha256=" << artifact_sha256 << "\n"
        << "machine_fingerprint=" << machine_fingerprint << "\n"
        << "call_count=" << cache.call_count << "\n"
        << "logits=";
    bool first = true;
    for (float v : cache.last_probed_logits) {
        if (!first) out << ",";
        first = false;
        out << v;
    }
    out << "\n";
    if (!out) return false;
    out.flush();
    return bool(out);
}

// ---------------- Machine fingerprint ----------------
std::string current_machine_fingerprint() {
    auto hw = probe_hardware();
    if (!hw.topology_supported) return "";
    return hw.machine_fingerprint;
}

// ---------------- Deterministic proposal ----------------
std::vector<float> propose_logits(const DrafterArtifact& artifact, const std::vector<float>& feature) {
    std::string validation_reason;
    if (!validate_drafter_payload(artifact, validation_reason))
        throw std::runtime_error("drafter artifact invalid: " + validation_reason);
    if (feature.size() != std::size_t(artifact.width))
        throw std::invalid_argument("feature size mismatch with drafter width");
    std::vector<float> hidden(artifact.vocab), recurrent(artifact.width);
    // hidden weights: vocab x width — project the feature into vocab hidden space
    for (std::uint32_t v = 0; v < artifact.vocab; ++v) {
        float acc = 0.f;
        for (std::uint32_t i = 0; i < artifact.width; ++i)
            acc += artifact.hidden_weights[std::size_t(v) * artifact.width + i] * feature[i];
        hidden[v] = acc;
    }
    // recurrent weights: width x width — project the flattened hidden slice
    for (std::uint32_t i = 0; i < artifact.width; ++i) {
        float acc = 0.f;
        for (std::uint32_t j = 0; j < artifact.width; ++j)
            acc += artifact.recurrent_weights[std::size_t(i) * artifact.width + j] * feature[j];
        recurrent[i] = acc;
    }
    // logits weights: vocab x width — project from the recurrent slice
    std::vector<float> logits(artifact.vocab);
    for (std::uint32_t v = 0; v < artifact.vocab; ++v) {
        float acc = 0.f;
        for (std::uint32_t i = 0; i < artifact.width; ++i)
            acc += artifact.logits_weights[std::size_t(v) * artifact.width + i] * recurrent[i];
        logits[v] = acc;
    }
    return logits;
}

// ---------------- Unified arch = "dflash" GGUF schema inspector ----------------
// DFlash, DFlash2, and DSpark all share the same GGUF contract:
// general.architecture = "dflash", dflash.* metadata, and blk.N.* tensors.
DFlashModelInfo inspect_dflash_gguf(const std::string& path) {
    const gguf::Model m = gguf::inspect(path);
    auto find_meta = [&](const std::string& key) -> const gguf::Metadata* {
        for (const auto& md : m.metadata) if (md.key == key) return &md;
        return nullptr;
    };
    auto req_u32 = [&](const std::string& key) -> std::uint32_t {
        const auto* md = find_meta(key);
        if (!md) throw std::runtime_error("dflash GGUF missing metadata: " + key);
        std::uint64_t v = 0;
        if (auto p = std::get_if<std::uint64_t>(&md->typed_value)) v = *p;
        else if (auto s = std::get_if<std::int64_t>(&md->typed_value)) {
            if (*s < 0) throw std::runtime_error("dflash GGUF negative metadata: " + key);
            v = static_cast<std::uint64_t>(*s);
        } else {
            throw std::runtime_error("dflash GGUF non-integer metadata: " + key);
        }
        if (v == 0 || v > std::numeric_limits<std::uint32_t>::max())
            throw std::runtime_error("dflash GGUF out-of-range metadata: " + key);
        return static_cast<std::uint32_t>(v);
    };
    auto opt_u32 = [&](const std::string& key, std::uint32_t fallback) -> std::uint32_t {
        return find_meta(key) ? req_u32(key) : fallback;
    };
    auto opt_f32 = [&](const std::string& key, float fallback) -> float {
        const auto* md = find_meta(key);
        if (!md) return fallback;
        float v = fallback;
        if (auto p = std::get_if<float>(&md->typed_value)) v = *p;
        else if (auto d = std::get_if<double>(&md->typed_value)) v = static_cast<float>(*d);
        else throw std::runtime_error("dflash GGUF non-float metadata: " + key);
        if (!(v > 0.0f) || !std::isfinite(v))
            throw std::runtime_error("dflash GGUF invalid float metadata: " + key);
        return v;
    };

    const auto* arch = find_meta("general.architecture");
    if (!arch || arch->type != 8 || arch->value != "dflash")
        throw std::runtime_error("expected general.architecture=dflash");

    DFlashModelInfo info;
    info.architecture = arch->value;
    if (const auto* nm = find_meta("general.name"); nm && nm->type == 8) info.name = nm->value;
    info.block_count = req_u32("dflash.block_count");
    info.embedding_length = req_u32("dflash.embedding_length");
    info.feed_forward_length = opt_u32("dflash.feed_forward_length", 0);
    info.head_count = req_u32("dflash.attention.head_count");
    info.head_count_kv = opt_u32("dflash.attention.head_count_kv", info.head_count);
    if (info.head_count % info.head_count_kv != 0)
        throw std::runtime_error("dflash GGUF head_count not divisible by head_count_kv");
    if (info.embedding_length % info.head_count != 0 && !find_meta("dflash.attention.key_length"))
        throw std::runtime_error("dflash GGUF embedding_length not divisible by head_count");
    info.key_length = opt_u32("dflash.attention.key_length", info.embedding_length / info.head_count);
    info.context_length = opt_u32("dflash.context_length", 0);
    info.rms_epsilon = opt_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    info.rope_freq_base = opt_f32("dflash.rope.freq_base", 10000.0f);

    std::set<std::uint32_t> blocks;
    for (const auto& t : m.tensors) {
        if (t.byte_size > std::numeric_limits<std::uint64_t>::max() - info.total_tensor_bytes)
            throw std::runtime_error("dflash GGUF tensor byte size overflow");
        info.total_tensor_bytes += t.byte_size;
        ++info.tensor_count;
        if (t.name.rfind("blk.", 0) == 0) {
            const std::size_t dot = t.name.find('.', 4);
            if (dot == std::string::npos || dot == 4)
                throw std::runtime_error("dflash GGUF malformed block tensor name: " + t.name);
            std::uint64_t idx = 0;
            for (std::size_t i = 4; i < dot; ++i) {
                const char ch = t.name[i];
                if (ch < '0' || ch > '9')
                    throw std::runtime_error("dflash GGUF non-numeric block index: " + t.name);
                idx = idx * 10 + static_cast<unsigned>(ch - '0');
                if (idx >= info.block_count)
                    throw std::runtime_error("dflash GGUF block index out of range: " + t.name);
            }
            blocks.insert(static_cast<std::uint32_t>(idx));
        }
    }
    if (blocks.size() != info.block_count)
        throw std::runtime_error("dflash GGUF missing block tensors for declared block_count");
    info.block_indices.assign(blocks.begin(), blocks.end());
    return info;
}

} // namespace engine::cpu
