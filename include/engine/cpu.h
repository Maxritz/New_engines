#pragma once
#include <cstddef>

namespace engine::cpu {
// One process-wide, immutable hardware probe. Disabled in scalar builds.
// avx_vnni (VEX 256-bit) and avx512vnni (EVEX) are distinct encodings and
// are NEVER interchangeable in dispatch.
struct CpuFeatures {
    bool avx2=false; bool fma=false; bool f16c=false;
    bool avx=false; bool sse4_2=false; bool ssse3=false;
    bool avx_vnni=false;
    bool avx512f=false; bool avx512bw=false; bool avx512vl=false; bool avx512vnni=false;
};
const CpuFeatures& cpu_features();
// Row-major matrix [rows, cols] times x [cols], yielding y [rows].
// Input/output buffers must not overlap. Null pointers are allowed only for
// zero-sized arrays; when cols is zero, each output is set to zero.
using Gemv = void (*)(const float* matrix, const float* x, float* y,
                      std::size_t rows, std::size_t cols);
void gemv_scalar(const float*, const float*, float*, std::size_t, std::size_t);
// Dispatches only to instruction sets supported by the current machine.
Gemv gemv();
const char* backend_name();
}
