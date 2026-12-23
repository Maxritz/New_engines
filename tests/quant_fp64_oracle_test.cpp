// FP64 oracle for quantized GEMVs.
//
// Independent, double-precision reference for every quantized weight block type
// the engine ships. It re-decodes the raw packed bytes directly from the GGUF/
// ggml block layouts (none of the engine's dequant/GEMV code is reused) and
// compares the engine's scalar and SIMD GEMV kernels against that reference.
//
// Covered formats (engine/quant.h semantics, ggml layouts):
//   Q8_0  (34 B / 32 values)
//   Q4_0  (18 B / 32 values)
//   IQ4_NL (type 20, 18 B / 32 values)
//   Q5_0 (type 6, 22 B / 32 values)
//   Q5_1 (type 7, 24 B / 32 values)
//   Q3_K (110 B / 256 values)
//   Q4_K (type 12, 144 B / 256 values)
//   Q5_K (type 13, 176 B / 256 values)
//   Q6_K (type 14, 210 B / 256 values)
//   IQ4_XS (type 23, 136 B / 256 values)
//
// Each format is exercised at several shapes with binary16 scale variants
// (normal / negative / subnormal / zero). The check is:
//   scalar engine kernel vs FP64 oracle
//   SIMD engine kernel vs FP64 oracle   (where a SIMD kernel exists)
//
// A failure means the engine deviated from the double-precision reference beyond
// the tolerances applied in the per-case comparisons below. The FP64 oracle
// does NOT reuse engine code paths; a gross numerical bug (wrong scale, wrong
// code path, overflow or mis-accumulation) shows up as a large relative
// deviation, far above these tolerances.

#include "engine/quant.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Independent binary16 -> double conversion (IEEE 754 binary16 spec).
// ---------------------------------------------------------------------------
double fp16_to_double(const std::uint8_t* p) {
    const std::uint32_t h = std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8);
    const int sign = (h & 0x8000u) ? -1 : 1;
    const std::uint32_t exp = (h >> 10) & 31u, frac = h & 1023u;
    if (exp == 0u) {
        return sign * double(frac) * 0x1.0p-24; // subnormal: frac * 2^-24
    }
    if (exp == 31u) {
        return (frac == 0u) ? sign * std::numeric_limits<double>::infinity()
                            : std::numeric_limits<double>::quiet_NaN();
    }
    return sign * (1.0 + double(frac) / 1024.0) * std::ldexp(1.0, int(exp) - 15);
}

// ---------------------------------------------------------------------------
// Block decoders (double precision, independent of engine/quant.cpp).
// Each decoder fills `out` with one double per weight in the block.
// ---------------------------------------------------------------------------
void decode_q4_0(const std::uint8_t* p, double* out) {
    const double d = fp16_to_double(p);
    for (std::size_t j = 0; j < 16; ++j) {
        out[j]      = d * (double(p[2 + j] & 0x0f) - 8.0);
        out[j + 16] = d * (double(p[2 + j] >> 4) - 8.0);
    }
}

void decode_q8_0(const std::uint8_t* p, double* out) {
    const double d = fp16_to_double(p);
    for (std::size_t j = 0; j < 32; ++j) {
        const int v = (p[2 + j] < 128) ? int(p[2 + j]) : int(p[2 + j]) - 256;
        out[j] = d * double(v);
    }
}

void decode_iq4_nl(const std::uint8_t* p, double* out) {
    constexpr int table[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    const double d = fp16_to_double(p);
    for (std::size_t j = 0; j < 16; ++j) {
        out[j]      = d * double(table[p[2 + j] & 0x0f]);
        out[j + 16] = d * double(table[p[2 + j] >> 4]);
    }
}

void decode_q5_0(const std::uint8_t* p, double* out) {
    const double d = fp16_to_double(p);
    const auto* high = p + 2;   // 4 bytes: 2 bits per 8 values
    const auto* low  = p + 6;   // 16 bytes: nibble per 16 values
    for (std::size_t j = 0; j < 32; ++j) {
        const int nibble = (j < 16) ? (low[j] & 0x0f) : (low[j - 16] >> 4);
        const int hi = (high[j / 8] >> (j % 8)) & 1;
        out[j] = d * double((nibble | (hi << 4)) - 16);
    }
}

void decode_q5_1(const std::uint8_t* p, double* out) {
    const double d = fp16_to_double(p);
    const double m = fp16_to_double(p + 2);
    const auto* high = p + 4;
    const auto* low  = p + 8;
    for (std::size_t j = 0; j < 32; ++j) {
        const int nibble = (j < 16) ? (low[j] & 0x0f) : (low[j - 16] >> 4);
        const int hi = (high[j / 8] >> (j % 8)) & 1;
        out[j] = d * double(nibble | (hi << 4)) + m;
    }
}

void decode_q3_k(const std::uint8_t* p, double* out) {
    const auto* masks  = p;          // 32 bytes
    const auto* qs     = p + 32;     // 32 bytes
    const auto* scales = p + 96;     // 12 bytes
    const double d = fp16_to_double(p + 108);
    for (std::size_t group = 0; group < 16; ++group) {
        const unsigned lo = (scales[group % 8] >> (group < 8 ? 0 : 4)) & 0x0f;
        const unsigned hi = (scales[8 + group % 4] >> (2 * (group / 4))) & 0x03;
        const double scale = d * (double(lo | (hi << 4)) - 32.0);
        const std::size_t half_index = group / 8;
        const std::size_t chunk = (group % 8) / 2;
        const std::size_t first_lane = (group % 2) * 16;
        const auto* packed = qs + half_index * 32 + first_lane;
        const auto* high   = masks + first_lane;
        const unsigned mask = 1u << (half_index * 4 + chunk);
        for (std::size_t i = 0; i < 16; ++i) {
            const int q = int((packed[i] >> (2 * chunk)) & 3) - ((high[i] & mask) ? 0 : 4);
            out[group * 16 + i] = scale * double(q);
        }
    }
}

void decode_q4_k(const std::uint8_t* p, double* out) {
    const double d = fp16_to_double(p);
    const double dmin = fp16_to_double(p + 2);
    const auto* scales = p + 4;      // 12 bytes
    const auto* low = p + 16;        // 128 bytes
    for (std::size_t i = 0; i < 256; ++i) {
        const auto group = i / 32;
        const auto lane = i % 32;
        const int sc = group < 4 ? (scales[group] & 63)
                                 : ((scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4));
        const int mn = group < 4 ? (scales[group + 4] & 63)
                                 : ((scales[group + 4] >> 4) | ((scales[group] >> 6) << 4));
        const auto packed = low[(group / 2) * 32 + lane];
        const int q = (group % 2) ? (packed >> 4) : (packed & 15);
        out[i] = d * double(sc) * q - dmin * double(mn);
    }
}

void decode_q5_k(const std::uint8_t* p, double* out) {
    const double d = fp16_to_double(p);
    const double dmin = fp16_to_double(p + 2);
    const auto* scales = p + 4;      // 12 bytes
    const auto* high = p + 16;       // 16 bytes
    const auto* low = p + 48;        // 128 bytes
    for (std::size_t i = 0; i < 256; ++i) {
        const auto group = i / 32;
        const auto lane = i % 32;
        const int sc = group < 4 ? (scales[group] & 63)
                                 : ((scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4));
        const int mn = group < 4 ? (scales[group + 4] & 63)
                                 : ((scales[group + 4] >> 4) | ((scales[group] >> 6) << 4));
        const auto packed = low[(group / 2) * 32 + lane];
        int q = (group % 2) ? (packed >> 4) : (packed & 15);
        if (high[lane] & (1u << group)) q += 16;
        out[i] = d * double(sc) * q - dmin * double(mn);
    }
}

void decode_q6_k(const std::uint8_t* p, double* out) {
    const auto* low = p;             // 128 bytes
    const auto* high = p + 128;      // 16 bytes
    const auto* scales = p + 192;    // 18 bytes
    const double d = fp16_to_double(p + 208);
    for (std::size_t i = 0; i < 256; ++i) {
        const auto half = i / 128;
        const auto local = i % 128;
        const auto part = local / 32;
        const auto lane = local % 32;
        const auto v = low[half * 64 + (part % 2) * 32 + lane];
        const int lo = (part < 2) ? (v & 15) : (v >> 4);
        const int hi = (high[half * 32 + lane] >> (2 * part)) & 3;
        const auto raw = scales[half * 8 + part * 2 + lane / 16];
        const double scale = raw < 128 ? double(raw) : double(raw) - 256.0;
        out[i] = d * scale * (double(lo | (hi << 4)) - 32.0);
    }
}

void decode_iq4_xs(const std::uint8_t* p, double* out) {
    constexpr int table[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    const double d = fp16_to_double(p);
    const unsigned high = std::uint32_t(p[2]) | (std::uint32_t(p[3]) << 8);
    for (std::size_t group = 0; group < 8; ++group) {
        const unsigned lo = (p[4 + group / 2] >> (4 * (group % 2))) & 0x0f;
        const unsigned hi = (high >> (2 * group)) & 0x03;
        const unsigned ls = lo | (hi << 4);
        const double scale = d * (double(ls) - 32.0);
        const auto* q = p + 8 + group * 16;    // 16 bytes
        for (std::size_t j = 0; j < 16; ++j) {
            out[group * 32 + j]      = scale * double(table[q[j] & 0x0f]);
            out[group * 32 + j + 16] = scale * double(table[q[j] >> 4]);
        }
    }
}

// ---------------------------------------------------------------------------
// Per-case dispatch.
// ---------------------------------------------------------------------------
struct Case {
    const char* name;
    std::uint32_t type_id;
    std::size_t stride;
    std::size_t block;
    bool has_simd;
    bool has_offset_scale; // Q5_1: d + m
    void (*decoder)(const std::uint8_t*, double*);
    bool (*engine_scalar)(const std::uint8_t*, const float*, float*, std::size_t, std::size_t);
    bool (*engine_simd)(const std::uint8_t*, const float*, float*, std::size_t, std::size_t);
};

void oracle_gemv(const std::uint8_t* matrix, const float* x, double* y,
                 std::size_t rows, std::size_t cols, std::size_t stride,
                 std::size_t block, void (*decoder)(const std::uint8_t*, double*)) {
    const std::size_t blocks = cols / block;
    std::vector<double> w(block);
    for (std::size_t r = 0; r < rows; ++r) {
        double sum = 0;
        for (std::size_t b = 0; b < blocks; ++b) {
            decoder(matrix + (r * blocks + b) * stride, w.data());
            for (std::size_t j = 0; j < block; ++j) sum += w[j] * double(x[b * block + j]);
        }
        y[r] = sum;
    }
}

struct ScaleVariant { const char* name; std::uint32_t half; };

const ScaleVariant kScales[] = {
    {"1.0 (normal)",     0x3c00u},
    {"0.5 (normal)",     0x3800u},
    {"-2.0 (negative)",  0xc000u},
    {"subnormal",        0x0001u},
    {"0.0 (zero)",       0x0000u},
};

// Binary16 scale offsets and "other" scale bytes (already-known-good values
// written so that d is the only thing that varies across scale variants).
struct FmtMeta {
    std::size_t d_offset;   // offset of the binary16 d within a block
    std::size_t dmin_offset; // offset of optional second binary16 scale, or 2^32 if none
};

static FmtMeta fmt_meta(const Case& c) {
    // Q3_K: d at p+108. Q6_K: d at p+208. (disjoint in a block; engine layouts.)
    if (c.type_id == 24) return {108, std::numeric_limits<std::size_t>::max()};
    if (c.type_id == 14) return {208, std::numeric_limits<std::size_t>::max()};
    if (c.type_id == 12 || c.type_id == 13) return {0, 2};  // d + dmin
    if (c.type_id == 7)  return {0, 2};                    // d + m
    return {0, std::numeric_limits<std::size_t>::max()};   // d only
}

std::vector<std::uint8_t> make_weights(std::size_t rows, std::size_t cols,
                                      const Case& c, const ScaleVariant& s) {
    std::mt19937 rng(42);
    const std::size_t blocks = rows * (cols / c.block);
    std::vector<std::uint8_t> a(blocks * c.stride, 0);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = std::uint8_t(rng());

    const auto meta = fmt_meta(c);
    for (std::size_t b = 0; b < blocks; ++b) {
        auto* p = &a[b * c.stride];
        // The binary16 scale under test: the scale-variant value.
        p[meta.d_offset]     = std::uint8_t(s.half & 0xff);
        p[meta.d_offset + 1] = std::uint8_t(s.half >> 8);
        if (meta.dmin_offset != std::numeric_limits<std::size_t>::max()) {
            // Optional second scale (Q4_K/Q5_K dmin, Q5_1 offset m): always a
            // finite normal value so it is not what under test.
            p[meta.dmin_offset]     = 0x00;
            p[meta.dmin_offset + 1] = 0x3c; // fp16 1.0
        }
    }
    return a;
}

std::vector<float> make_x(std::size_t cols, std::mt19937& rng) {
    std::vector<float> x(cols);
    for (auto& v : x) v = float(int(rng() % 101) - 50) / 50.f;
    return x;
}

// Scalar/SIMD engine kernels write f32; oracle is double. Relative + absolute
// tolerance sized for float accumulation over the shapes exercised.
bool within_tol(double engine, double oracle, double abs_tol, double rel_tol) {
    return std::abs(engine - oracle) <= abs_tol + rel_tol * std::abs(oracle);
}

} // namespace

int main() {
    int failures = 0;
    std::cout << "== FP64 oracle vs engine scalar/SIMD ==\n";
    std::cout << "note: FP64 oracle is independent double-precision math from the block layouts,\n"
              << "      not a re-run of the engine's own kernels. Tolerances are sized for float\n"
              << "      accumulation; exact bit-parity is not the claim.\n";

    const Case cases_list[] = {
        {"Q8_0",   8,   34,  32, true,  false, &decode_q8_0,   engine::cpu::gemv_q8_0_scalar,   engine::cpu::gemv_q8_0},
        {"Q4_0",   0,   18,  32, true,  false, &decode_q4_0,   engine::cpu::gemv_q4_0_scalar,   engine::cpu::gemv_q4_0},
        {"IQ4_NL", 20,  18,  32, true,  false, &decode_iq4_nl, engine::cpu::gemv_iq4_nl_scalar, engine::cpu::gemv_iq4_nl},
        {"Q5_0",   6,   22,  32, true,  false, &decode_q5_0,   engine::cpu::gemv_q5_0_scalar,   engine::cpu::gemv_q5_0},
        {"Q5_1",   7,   24,  32, true,  true,  &decode_q5_1,   engine::cpu::gemv_q5_1_scalar,   engine::cpu::gemv_q5_1},
        {"Q3_K",   24,  110, 256, false, false, &decode_q3_k,  engine::cpu::gemv_q3_k_scalar,   nullptr},
        {"Q4_K",   12,  144, 256, true,  false, &decode_q4_k,  engine::cpu::gemv_q4_k_scalar,   engine::cpu::gemv_q4_k},
        {"Q5_K",   13,  176, 256, true,  false, &decode_q5_k,  engine::cpu::gemv_q5_k_scalar,   engine::cpu::gemv_q5_k},
        {"Q6_K",   14,  210, 256, true,  false, &decode_q6_k,  engine::cpu::gemv_q6_k_scalar,   engine::cpu::gemv_q6_k},
        {"IQ4_XS", 23,  136, 256, false, false, &decode_iq4_xs, engine::cpu::gemv_iq4_xs_scalar, nullptr},
    };
    constexpr std::size_t kCaseNum = sizeof(cases_list) / sizeof(cases_list[0]);

    struct Shape { std::size_t rows; std::size_t cols; };
    std::vector<Shape> shapes{{1, 32}, {7, 256}, {3, 512}, {7, 1024}};

    for (std::size_t ci = 0; ci < kCaseNum; ++ci) {
        const Case& c = cases_list[ci];
        double max_abs_scalar = 0, max_rel_scalar = 0;
        double max_abs_simd = 0, max_rel_simd = 0;
        bool any_fail = false;

        for (const ScaleVariant& s : kScales) {
            for (const Shape& sh : shapes) {
                if (sh.cols % c.block != 0) continue;

                auto weights = make_weights(sh.rows, sh.cols, c, s);
                std::mt19937 xrng(77);
                auto x = make_x(sh.cols, xrng);

                std::vector<double> oracle(sh.rows, 0.0);
                oracle_gemv(weights.data(), x.data(), oracle.data(), sh.rows, sh.cols,
                            c.stride, c.block, c.decoder);

                std::vector<float> out_scalar(sh.rows, 0.f), out_simd(sh.rows, 0.f);
                if (!c.engine_scalar(weights.data(), x.data(), out_scalar.data(), sh.rows, sh.cols)) {
                    std::cerr << "engine scalar rejected: " << c.name << "\n";
                    any_fail = true;
                    continue;
                }
                for (std::size_t r = 0; r < sh.rows; ++r) {
                    const double abs_err = std::abs(double(out_scalar[r]) - oracle[r]);
                    const double rel = abs_err / std::max(std::abs(oracle[r]), 1e-30);
                    max_abs_scalar = std::max(max_abs_scalar, abs_err);
                    max_rel_scalar = std::max(max_rel_scalar, rel);
                    if (!within_tol(double(out_scalar[r]), oracle[r], 0.02, 0.002)) {
                        std::cerr << "SCALAR FAIL " << c.name << " scale=" << s.name
                                  << " rows=" << sh.rows << " cols=" << sh.cols
                                  << " row=" << r << " engine=" << out_scalar[r]
                                  << " oracle=" << oracle[r] << "\n";
                        any_fail = true;
                    }
                }

                if (c.has_simd && c.engine_simd) {
                    if (!c.engine_simd(weights.data(), x.data(), out_simd.data(), sh.rows, sh.cols)) {
                        std::cerr << "engine SIMD rejected: " << c.name << "\n";
                        any_fail = true;
                        continue;
                    }
                    for (std::size_t r = 0; r < sh.rows; ++r) {
                        const double abs_err = std::abs(double(out_simd[r]) - oracle[r]);
                        const double rel = abs_err / std::max(std::abs(oracle[r]), 1e-30);
                        max_abs_simd = std::max(max_abs_simd, abs_err);
                        max_rel_simd = std::max(max_rel_simd, rel);
                        if (!within_tol(double(out_simd[r]), oracle[r], 0.05, 0.01)) {
                            std::cerr << "SIMD FAIL " << c.name << " scale=" << s.name
                                      << " rows=" << sh.rows << " cols=" << sh.cols
                                      << " row=" << r << " engine=" << out_simd[r]
                                      << " oracle=" << oracle[r] << "\n";
                            any_fail = true;
                        }
                    }
                }
            }
        }

        std::cout << "  " << c.name
                  << "  scalar max_abs=" << max_abs_scalar
                  << " max_rel=" << max_rel_scalar
                  << (c.has_simd ? ("  simd max_abs=" + std::to_string(max_abs_simd) +
                                    " max_rel=" + std::to_string(max_rel_simd))
                                  : "  (scalar only)")
                  << "\n";
        if (any_fail) ++failures;
    }

    if (failures == 0) {
        std::cout << "quantized GEMV FP64 oracle tests passed\n";
        return 0;
    }
    std::cerr << failures << " case(s) failed\n";
    return 1;
}
