# RUN-032: four-stream Q8 head

## Change and scope

The 4-stream trace on Tiny-LLM identified the vocabulary output head as the bottleneck: approximately 54 ms of a 65–67 ms run. Four tokens formed one GEMM4 tile and the old tile-only dispatch left the second worker idle. Large Q8_0 GEMM4 projections now split output rows across workers, including strided output so each token retains its own contiguous logits. The F16C path shares activation loads across two rows; AVX2 without F16C uses software scale conversion and unsupported hardware falls back to the existing implementation. The reusable continuous scratch avoids repeated flat-logit allocation.

The existing opt-in `set_packed_q8_head(true)` now also supports four-token FP32-activation batch projection, splitting on eight-row groups. It requires AVX2/FMA/F16C for this batch path; otherwise the normal row path/fallback remains. It stays opt-in, not an automatic change of memory footprint. Packed head uses an extra 6,528,000 bytes on Tiny-LLM; measured packing took roughly 4.6–7.0 ms, excluded from steady-state timings. The packed layout is not a new quantization and does not convert activations to Q8. Enabling the separate partial-Q8 experiment instead regressed (74.0 ms in one initial run), so it was not enabled or used for these results.

## End-to-end measurements

Shared Intel VM, two engine/llama threads, model `Tiny-LLM.Q4_K_M.gguf`, four independent sequences, 32 decode ticks (128 logits-producing token steps), context 256 each, FP32 KV, 12 measured rounds after two warmups. Every round rotates order of engine batched, engine serial, and llama batched. The model is loaded before timing, resets and packed setup excluded; logits production is included. llama.cpp pinned at `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3` native CPU build. The engine has no Flash toggle; Flash setting here applies to llama.cpp, which may internally cast K/V to F16 despite F32 KV storage. The original quantized llama.cpp reference uses quantized activation arithmetic for portions of its graph; engine uses FP32 activations. These are not identical arithmetic paths.

With six outer alternating-order paired runs, median of each run's 12-round median:

| Flash | engine default | engine packed, opt-in | llama, in packed runs | paired packed-default delta | packed beats llama |
|---|---:|---:|---:|---:|---:|
| on, 6 pairs | 41.928 ms | 34.004 ms | 36.407 ms | -9.145 ms | 6/6 run medians |
| off, 4 pairs | 47.442 ms | 35.820 ms | 38.617 ms | -13.569 ms | 3/4 run medians |

The off condition had four pairs rather than six. Each reference value is measured in the corresponding packed run, not in the default run. Before/after executables also alternated for six Flash-on pairs (four measured rounds each): old default medians 66.4–71.1 ms; new default 37.8–44.7 ms. These measurements demonstrate the bottleneck improvement but are not formal confidence intervals, and runs drift materially on the shared VM. In an earlier separate 12-round off run packed was **33.164 ms vs llama 30.187 ms**, losing all 12 within-round pairs; the speedup over llama is therefore not consistently established. The extra allocation and setup can erase any small one-shot advantage. Do not extrapolate to other models, context lengths, CPU families or physical Zen 3.

Independent arithmetic comparison: llama.cpp loaded with an explicitly all-F32 dequantization of the original weights, same sequence/context and 12 measured rounds. Flash on packed engine 29.914 ms vs F32 llama 43.674 ms; off 30.127 vs 43.339 ms. The F32 reference loads much larger weights, so this is a precision-control comparison, **not** an apples-to-apples quantized throughput claim. Flash on still may introduce internal F16 casts.

## Correctness and safety

* Tensor tests exercise all nonempty row intervals for signed Q8 weights/scales, odd dimensions, nonzero starts, output strides and sentinels for both packed and normal paths; scalar unsupported returns leave output unchanged. Normal CTest 13/13; scalar tensor/model tests passed.
* External independent F32 continuous oracle: Tiny-LLM 4,160,000 logits with maximum absolute error 1.43051e-05, zero failures for each of 1, 2, 3 and 4 engine threads with and without packed head (Flash off, F32 KV; tolerance 0.0005 + 0.0002 relative). Tiny-MoE and modified three-expert/two-selected fixture also passed: 532,480 logits each, max 4.81606e-05 and 4.14848e-05. They validate the exercised configurations, not every architecture.
* Same deterministic 4×32 workload, packed vs default: 4,096,000 logits, max absolute difference 8.58307e-06, zero tolerance failures; 128/128 top-1 agreement and teacher-forced NLL delta 4.82202e-08 on synthetic tokens. This is a regression check, not corpus perplexity or a quality guarantee.
* ASan/UBSan tensor plus actual packed continuous workload passed (leak detection disabled); ThreadSanitizer packed continuous workload passed. Tests ran from separate build directories to avoid fixture filename collisions.

Raw samples, quality and test logs are in `docs/evidence/run32/`. `continuous_llama_bench` accepts `--packed-head` and optionally `--reference-f32 FILE`; the latter checks that all reference tensors are F32. `continuous_packed_compare` runs the deterministic packed-vs-default quality gate. Absolute baseline and candidate executables are transient; source code and log samples are retained. Existing RUN-031 lifecycle, model-coverage, context, unsupported-architecture and precision limitations remain.
