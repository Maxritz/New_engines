# RUN-072: ZLUDA, Genesis/Quadrants and MuJoCo assessment

## Takeaway

The strongest immediate transferable ideas are (1) explicitly bounded, reusable scratch storage and high-water instrumentation; and (2) shape- and hardware-specific dispatch based on controlled offline measurements. GPU compatibility layers and GPU graphs are potentially useful **after** a GPU inference backend exists, but none accelerates this repository's current CPU execution automatically. Physics solvers themselves do not implement LLM inference. No external source code was copied, no dependency added, and no claims from the external projects were measured here.

## References and decisions

### ZLUDA — GPU compatibility and comparison, not a CPU accelerator

[ZLUDA at `e9959ef`](https://github.com/vosen/ZLUDA/tree/e9959efebdddb5f2646d6a8562d062b84a06921f) describes a CUDA compatibility implementation for non-NVIDIA GPUs. Its [llama.cpp notes](https://github.com/vosen/ZLUDA/blob/e9959efebdddb5f2646d6a8562d062b84a06921f/docs/src/llama_cpp.md) describe a CUDA/cuBLAS configuration and make their own performance claim; the claim is not our benchmark. Potential use is as an **additional experimental baseline** for an actual CUDA application on supported AMD hardware. Compare against native ROCm/HIP and CPU builds using the same model, tokens, context, precision, sampling, warmup and output requirements; report graph/kernel compile time, transfer, host/device memory and full end-to-end latency separately. Pin versions, verify that the specific GPU, driver, ROCm and CUDA API set are supported, and test full outputs/decisions rather than assuming compatibility.

This repo presently has CPU execution but no CUDA inference backend, so ZLUDA cannot just be switched on to accelerate it. This environment has no `hipcc`, `/dev/kfd`, or `/dev/dri`; we cannot test ZLUDA, ROCm or gfx1031 here. GPU support and speed remain unverified. ZLUDA is not a substitute for a native HIP backend or fair target hardware benchmarking.

### Genesis World / Quadrants — specialized dispatch and graphs

[Genesis World at `f314b6e`](https://github.com/Genesis-Embodied-AI/genesis-world/tree/f314b6e8886445c7905d49627ed486e7c85f51b2) is a physics simulation system; its associated [Quadrants compiler at `952503e`](https://github.com/Genesis-Embodied-AI/quadrants/tree/952503e99aa61b40ff316a74ca1fe942656996c8) targets multiple CPU/GPU backends. Its [performance dispatch](https://github.com/Genesis-Embodied-AI/quadrants/blob/952503e99aa61b40ff316a74ca1fe942656996c8/docs/source/user_guide/perf_dispatch.md) benchmarks eligible implementations per geometry and caches a selection. That suggests an **offline, opt-in tuning tool** for our existing Q4/Q8 projection variants, keyed by CPU features, thread count, tensor type, dimensions, batch occupancy and arithmetic policy. Require correctness gating before timing; use alternating measurements on representative hot/cold weights and full-workload confirmation. Do not autotune on live user KV state or make startup/latency-sensitive calls nondeterministically select a numerically different kernel. Cache invalidation must include binary/CPU/policy version. Existing `Matrix` dispatch already uses CPU and shape checks; this would supplement it, not replace it with a dependency.

Quadrants also documents [GPU graph capture](https://github.com/Genesis-Embodied-AI/quadrants/blob/952503e99aa61b40ff316a74ca1fe942656996c8/docs/source/user_guide/graph.md), with device-array/stream restrictions and a host-side loop fallback for AMDGPU dynamic graph loops in that version. Graph replay is a future experiment for fixed-shape device-resident inference only, after a functional backend; ragged stream lengths, changing KV pointers, cancellation, graph invalidation, and host-visible sampling require explicit design. No assumption that its GPU graph behavior or performance transfers to this engine. Directly adopting Quadrants would add a Python/compiler/runtime dependency; its README says its C API and AOT components were removed, so an embedding path and deployment constraints would need investigation first.

### MuJoCo — bounded workspace and memory discipline

[MuJoCo at `3de6d34`](https://github.com/google-deepmind/mujoco/tree/3de6d3437bc13a9f523fc3d43262d701787455b3) describes preallocated runtime state. Its [memory implementation](https://github.com/google-deepmind/mujoco/blob/3de6d3437bc13a9f523fc3d43262d701787455b3/src/engine/engine_memory.c) includes bounded arena/stack allocation, high-water tracking and sanitizer-aware red zones. Relevant lesson: plan working memory separately from immutable weights, measure peak bytes, reuse bounded buffers and retain explicit overflow and error behavior. Our model already reuses `Scratch` and `continuous_logits`, while `project_moe_topk` and fused speculation still construct additional local buffers.

A promising next experiment is a model-owned or caller-owned **bounded speculative workspace** for target rows and proposal snapshots, with offsets rather than repeated copies. Its design must preserve non-reentrancy, no aliasing of live caller buffers, all-sequence rollback, exception safety, overflow checks, and correctness when draft lengths/stops vary. Report peak retained memory and allocations in addition to full latency; under sanitizers, ensure stale views and out-of-bounds access remain detectable. Avoid importing MuJoCo's custom allocator without demonstrated need. The simple candidate below did not demonstrate a win.

GitHub metadata reports Apache-2.0 for the referenced repositories at review time. This is not a legal review; before incorporating external source or dependencies, verify the exact files, third-party notices, license obligations and distribution terms.

## Tested candidate: pre-size target-logit vectors

As a small test of allocation discipline, the fused verifier was modified temporarily to reserve each stream's known `draft_length × vocabulary` capacity before appending target rows, with an overflow guard. It still materialized and copied the same rows and did not implement a persistent workspace. Full-generation synthetic fixture benchmark from RUN-071, four streams × four tokens, depth 2, 32,000 vocabulary, target and draft identical, two threads, one warmup and five measured rounds per process, baseline/candidate/candidate/baseline order. Model hash `evidence/run72/fixture-sha.txt`.

| Process | Baseline | Candidate | Candidate | Baseline |
|---|---:|---:|---:|---:|
| Fused ms/workload | 13.458 | 13.713 | 13.563 | 12.870 |

Samples overlap and the shared two-vCPU Xeon VM is noisy. This does **not** demonstrate a speedup and the candidate was **reverted**; no full-byte candidate comparison, real-model test or target-hardware run was performed. Raw per-round timings and output checksums: `evidence/run72/buffer-trial.txt`. After restoring the RUN-071 implementation, Release CTest **18/18** (`evidence/run72/ctest.txt`). RUN-071 scalar and ASan/UBSan tests apply to that restored code. The 50 ms requirement, a fair llama.cpp comparison, and an end-to-end speculative speedup remain unproven.
