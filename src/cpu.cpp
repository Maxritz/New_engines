#include "engine/cpu.h"
#if !defined(ENGINE_DISABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ENGINE_X86_TARGET 1
#endif

namespace engine::cpu {
const CpuFeatures& cpu_features() {
    static const CpuFeatures features=[](){CpuFeatures f;
#ifdef ENGINE_X86_TARGET
        __builtin_cpu_init();
        f.avx2=__builtin_cpu_supports("avx2");
        f.fma=__builtin_cpu_supports("fma");
        f.f16c=__builtin_cpu_supports("f16c");
        f.avx=__builtin_cpu_supports("avx");
        f.sse4_2=__builtin_cpu_supports("sse4.2");
        f.ssse3=__builtin_cpu_supports("ssse3");
#endif
        return f;}();return features;
}
void gemv_scalar(const float* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        float sum = 0;
        for (std::size_t c = 0; c < cols; ++c) sum += a[r * cols + c] * x[c];
        y[r] = sum;
    }
}
#ifdef ENGINE_X86_TARGET
__attribute__((target("avx2,fma")))
static void gemv_avx2(const float* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        std::size_t c = 0;
        for (; cols - c >= 32; c += 32) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + r * cols + c), _mm256_loadu_ps(x + c), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + r * cols + c + 8), _mm256_loadu_ps(x + c + 8), s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + r * cols + c + 16), _mm256_loadu_ps(x + c + 16), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + r * cols + c + 24), _mm256_loadu_ps(x + c + 24), s3);
        }
        s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, s0);
        float sum = 0;
        for (float lane : lanes) sum += lane;
        for (; c < cols; ++c) sum += a[r * cols + c] * x[c];
        y[r] = sum;
    }
}
// Xeon E5-2470 (Sandy Bridge-EN) fallback: AVX1 + SSE4.2 + SSSE3, no AVX2/FMA/F16C.
__attribute__((target("avx")))
static void gemv_avx1(const float* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        std::size_t c = 0;
        for (; cols - c >= 32; c += 32) {
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a + r * cols + c), _mm256_loadu_ps(x + c)));
            s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a + r * cols + c + 8), _mm256_loadu_ps(x + c + 8)));
            s2 = _mm256_add_ps(s2, _mm256_mul_ps(_mm256_loadu_ps(a + r * cols + c + 16), _mm256_loadu_ps(x + c + 16)));
            s3 = _mm256_add_ps(s3, _mm256_mul_ps(_mm256_loadu_ps(a + r * cols + c + 24), _mm256_loadu_ps(x + c + 24)));
        }
        s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, s0);
        float sum = 0;
        for (float lane : lanes) sum += lane;
        for (; c < cols; ++c) sum += a[r * cols + c] * x[c];
        y[r] = sum;
    }
}
static bool has_avx2() {
    return cpu_features().avx2 && cpu_features().fma;
}
static bool has_avx1() {
    return cpu_features().avx && cpu_features().sse4_2 && cpu_features().ssse3;
}
#endif
Gemv gemv() {
#ifdef ENGINE_X86_TARGET
    if (has_avx2()) return gemv_avx2;
    if (has_avx1()) return gemv_avx1;
#endif
    return gemv_scalar;
}
const char* backend_name() {
#ifdef ENGINE_X86_TARGET
    if (has_avx2()) return "avx2-fma";
    if (has_avx1()) return "avx-sse4.2";
#endif
    return "scalar";
}
}
