#!/usr/bin/env python3
"""Instrument pinned llama.cpp CPU graph wall time in an expendable source copy.

Run with a clean checkout of b8d32bd4fb5af838843a6616776b9a44dc3ac0b3.
This modifies ggml-cpu.cpp; never use the result as an uninstrumented baseline.
The exported counter measures ggml_graph_compute wall time, including worker
synchronization and all graph ops, but excluding graph planning/allocation.
Not a hardware FLOP or pure kernel-time counter. Single benchmark thread only.
"""
import pathlib
import subprocess
import sys

root = pathlib.Path(sys.argv[1])
rev = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
if rev != 'b8d32bd4fb5af838843a6616776b9a44dc3ac0b3':
    raise SystemExit('unexpected llama.cpp revision')
p = root / 'ggml/src/ggml-cpu/ggml-cpu.cpp'
s = p.read_text()
old = '    return ggml_graph_compute(cgraph, &cplan);\n}'
if s.count(old) != 1:
    raise SystemExit('unexpected source shape or already instrumented')
s = s.replace('#include <cctype>', '''#include <chrono>
#include <cstdint>
static bool arena_profile_enabled = false;
static uint64_t arena_profile_ns = 0;
extern "C" __attribute__((visibility("default"))) void arena_ggml_profile_reset(bool on) { arena_profile_ns = 0; arena_profile_enabled = on; }
extern "C" __attribute__((visibility("default"))) uint64_t arena_ggml_profile_ns() { return arena_profile_ns; }
#include <cctype>''', 1)
s = s.replace(old, '''    if (!arena_profile_enabled) return ggml_graph_compute(cgraph, &cplan);
    auto started = std::chrono::steady_clock::now();
    auto status = ggml_graph_compute(cgraph, &cplan);
    arena_profile_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count();
    return status;
}''')
p.write_text(s)
