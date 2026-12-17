# Sherlock Analysis Log

## [RUN-001] 2026-12-17T10:13:56Z — MODE: FULL — TARGET: CPU TinyLlama inference

### BASELINE
- Host: virtualized Intel Xeon 2.60 GHz, 2 vCPUs, AVX2/FMA; GCC 12.2, optimized release build, single thread. Not target Zen 3; KVM host was noisy. `perf` is unavailable, so no hardware-counter or resource-utilization claims are possible.
- Model: tinyllama-15M-stories-Q3_K_M.gguf, SHA-256 58e4a0c44851897f4007f9c9018822348f7d74851790fa0ea1370ed82c36e003. 6 layers, 288 width, 768 FFN, 32000 vocab. Actual tensors include IQ4_NL, Q5_0, Q5_1, Q4_K, Q8_0, F32.
- Reference: llama.cpp b8d32bd4fb5af838843a6616776b9a44dc3ac0b3. Single thread, context 64, FP32 KV, 32 fixed-token prefill and 16 forced decode tokens, warmup plus four alternating rounds, excludes model loading, tokenization and sampling. Sequential-token new-engine prefill vs batched llama.cpp prefill.
- Before Q5 fix: new prefill median 112.898 ms, decode 83.679 ms; reference 10.198 and 42.947 ms. The benchmark is subject to substantial machine drift; compare paired results and individual samples rather than a single throughput claim.
- Trace workload separately uses 32 prefill + 16 decode and a different fixed-token sequence. Four alternating traced/untraced runs; wall-clock scopes cover major operations, not all operations. Logical weight bytes are not hardware traffic. Empty-scope floor over 256000 scopes: 24.2 ns recorded, 48.8 ns wall per scope. Baseline untraced prefill 115.0/152.3/114.8/121.8 ms; traced 112.1/116.3/114.7/130.4 ms; noise prevents a precise overhead estimate.

### FINDINGS AND HYPOTHESES
| Component | Evidence | Conclusion |
|---|---|---|
| Q5 V and attention-output projections | prefill 192 calls each: V 40.70–46.83 ms, output 40.96–46.89 ms; Q 2.2–2.5 ms. Q5 used scalar fallback | CONFIRMED material bottleneck; runtime AVX2/FMA kernels implemented |
| Vocab head decode | after fix 16 calls, 19.3–24.4 ms of 39.9–46.4 ms traced decode | CONFIRMED dominant measured category; root cause not yet established. Head reads 156672000 logical weight bytes across calls, not measured DRAM bandwidth |
| FFN prefill | after fix gate/up/down roughly 18.6–21.9 ms per 32-token prefill across 576 calls | CONFIRMED material remaining cost; hypothesis: token-at-a-time GEMV and repeated weights limit throughput; requires batching experiment |
| Sequential prefill | new path calls GEMV for each token, reference batches tokens; new 36.9 ms vs reference 10.4 ms | Architectural difference and gap confirmed; degree of causal contribution not separately measured |
| Quantized logits | same argmax at five positions, max absolute difference 0.36–0.61 vs reference; F32 dequantized diagnostic 0.00059–0.00499 | UNRESOLVED numerical difference; no claim of strict parity |

### ACTIONS AND VERIFICATION
- Added opt-in non-owning per-model wall-clock trace sink and `sherlock_trace` benchmark; disabled by default. Tracks major operation counts, elapsed time, and logical matrix sizes. Tests cover attach/detach.
- Added runtime AVX2/FMA Q5_0/Q5_1 GEMV with scalar fallback. Trace after: prefill V 3.51–3.98 ms, attention-output 3.03–3.58 ms. Untraced prefill 36.4/36.1/35.8/39.8 ms. Post-fix empty-scope floor 24.5 ns recorded, 48.8 ns wall. Different runs on a shared host are not controlled A/B measurements.
- Post-fix paired end-to-end: new prefill 36.377/35.917/39.284/37.481 ms (median 36.929), llama.cpp 10.206/10.051/12.303/10.631 (10.418); new decode 45.123/44.037/45.733/44.991 (45.057), llama.cpp 47.273/46.952/58.064/45.810 (47.112). The narrow decode difference is noisy and does not establish a general win. Prefill still substantially slower.
- 8/8 CTests, Q5 random/edge AVX2 versus scalar, ASan/UBSan quant test, 1800 independent randomized ggml row/GEMV comparisons and 43 real-model tensor checks passed. Original quantized model five-position logits test used a deliberately loose 1.0 threshold; strict parity remains unresolved.
- Reproduce: release CMake build, run `sherlock_trace MODEL`; build and run `bench/llama_compare.cpp` with the pinned reference as documented in README. Model and reference binaries are external and not tracked.

### UNRESOLVED / NEXT
- Implement and measure genuinely batched prefill, with causal attention and independent correctness checks; isolate head decode throughput with a controlled microbenchmark and hardware counters where available.
- Investigate the quantized logit discrepancy before claiming production correctness; test more models, contexts, thread counts, CPUs, token distributions and prompt/decode lengths.
- FULL investigation is incomplete: no available counters, memory-bandwidth or cache measurements, resource telemetry, comprehensive operation-level accounting, or all-trap coverage. No general CPU victory demonstrated.

## [RUN-002] 2026-12-17T10:22:14Z — MODE: HIGH — TARGET: CPU prefill and vocabulary head

### DELTA from RUN-001
- Baseline reconfirmed on same virtualized Xeon/model/one-thread setup. Trace baseline: untraced prefill 36.49/36.50/36.31/39.11 ms, decode 48.40/43.64/44.09/44.72 ms; traced head decode 22.50–23.16 ms for 16 calls. `perf` still unavailable.
- The tied vocabulary head is Q8_0, shape 32000 x 288. New warmed real-weight `head_bench`: before medians 1.059 and 1.039 ms/matrix across two 11-sample runs. Hypothesis: portable FP16 block-scale conversion accounts for substantial head cost. An AVX2/FMA/F16C scale conversion variant instead measured 1.084 and 1.087 ms; discarded. Measurements were separate alternating-order processes on a noisy host, not proof of the underlying hardware bottleneck.
- Implemented layer-major causal prefill and paired-token AVX2/FMA IQ4_NL and Q4_K GEMVs to reuse decoded weights across vectors; runtime scalar fallback and sequential handling of other formats/odd tails. KV cache remains per layer and all failures rewind to the starting position. Decode path unchanged. Scratch grows with tokens and widths; not covered by weight limit.
- IQ4 pair trace: gate/up around 3.5–3.7 ms each for six layer calls, previously ~5.8–6.4 ms per 192 token calls. Q4_K pair experiment: control traced down 6.54/6.64/6.66/7.01 ms vs new 4.04/4.70/3.87/3.83 ms; untraced prefill control 29.36/30.63/30.24/29.81 ms vs new 28.57/27.37/27.57/30.19 ms. These are sequential process runs, not rigorously interleaved or counter-derived; shared-host noise remains. Baseline sequential prefill 36–39 ms. Trace batch scopes are per layer, not per token; attention now also includes RoPE and KV append, so its timing cannot be directly compared to the old attention scope. Weight-byte figures count token-equivalent logical weights, not actual physical reads.
- End-to-end matched benchmark (same setup as RUN-001): new prefill 27.807/27.197/27.487/29.704 ms, median 27.647 (1157 tok/s); llama.cpp 10.059/11.145/10.515/12.052, median 10.830 (2955 tok/s). New decode 45.588/47.361/45.694/49.794 ms, median 46.527; llama.cpp 50.685/54.360/50.702/52.896 ms, median 51.799. No general decode win follows from one small noisy test and quantized parity remains open.

### VERIFICATION
- 8/8 CTests; randomized paired IQ4 and Q4_K kernels against scalar (including invalid dimensions and zero columns), ASan/UBSan quant and model fixture passed. 1800 independent quant row/GEMV checks and 43 real-model matrix checks against ggml passed (these validate single-vector kernels and dequantization, not the new pairs directly).
- Real-model prefill vs sequential decode at starting positions 0 and 3, lengths 2/3/4/7/16/31, plus one subsequent decode: max absolute logit difference 0 in every case on this host. The synthetic F32/GQA fixture covers mixed prefill/decode and context errors. These are self-consistency checks, not independent full-model correctness.
- Pinned llama.cpp F32 diagnostic five-position max errors 0.00059–0.00499, argmaxes match. Original quantized file with deliberately loose tolerance 1.0: max errors 0.36–0.61, argmaxes match. Underlying discrepancy unresolved.
- Reproduction: `sherlock_trace MODEL`, `head_bench MODEL`, `tests/prefill_real_compare.cpp`, and `bench/llama_compare.cpp`; build instructions in README. All timings exclude model load, tokenization and sampling.

### UPDATED FINDINGS / NEXT
- Prefill still ~2.55x slower than llama.cpp on this workload. Largest new traced categories are attention/rope/cache, Q5 value/output and FFN projections, each several ms. Investigate wider batch kernels and attention without KV gathering; compare against correctness and end-to-end samples. Trace categories are not complete wall-time accounting.
- Decode head remains largest measured decode category; F16C hypothesis did not help. Test alternative exact dot-product layouts, and measure cache/bandwidth with counters when available. Quantized logit discrepancy and correctness across broader models/contexts remain unresolved. No Zen 3, multithreading, memory-usage, or broad-model results yet.

## [RUN-003] 2026-12-17T10:37:39Z — MODE: HIGH — TARGET: attention/RoPE and quantized logit differences

### BASELINE AND FINDINGS
- Same CPU/model/workloads as RUN-002. Before changes: trace untraced prefill 26.73/26.44/29.84/26.49 ms, decode 41.20/42.85/37.95/37.46 ms. Traced prefill attention scope 3.75–3.83 ms, decode attention scope 2.40–2.64 ms. Empty-scope floor after changes 24.1 ns recorded, 48.5 ns wall. No counters (`perf` unavailable).
- Layer-by-layer diagnostic against the pinned llama.cpp with its own quantized dots substituted revealed the first difference at attention output even with exactly matching first-layer attention input and V projection. Reference graph inspection and intermediate capture showed auto Flash Attention casts FP32 cache values to FP16 during attention; first V vector matched exactly before attention, while the attention result showed FP16 rounding. Reference graphs show FLASH_ATTN_EXT enabled in auto mode. This corrects prior reports that mentioned FP32 KV without noting the internal Flash Attention cast. KV storage was FP32, but attention execution was mixed precision.
- In an ephemeral diagnostic only, substituted ggml CPU activation quantization and ggml vec-dot for production quantized matrix operations. With reference Flash Attention disabled, all five checked token positions yielded max absolute logit difference 0. With reference Flash Attention auto, differences remained 0.224/0.455/0.388/0.539/0.452. With production FP32 activation GEMVs and no-flash reference, differences were 0.438/0.491/0.488/0.460/0.512. F32 weights/no-flash max differences were 0.000013–0.000029. Together these strongly localize the measured differences to arithmetic policy (reference Q8 activation quantization and auto Flash Attention FP16 execution) for this model and sequence; exact interaction is not decomposed quantitatively, and broad parity is not established. `tests/diagnose_activation_parity.py` reproduces the ggml substitution without linking ggml into production; it is not an independent test of ggml's own arithmetic.

### FIX AND VALIDATION
- Replaced per-head KV gathers and repeated attention scratch allocation with direct strided KV attention and one caller-owned FP64 scratch buffer. Rearranged weighted-value accumulation to scan contiguous head values while retaining double accumulation order for each dimension.
- RoPE previously recomputed the same transcendental angles for each head and each layer. It now prepares angles once per position and reuses them across heads/layers. Trace adds a separate `rope-prepare` scope; prefill attention scope now excludes angle preparation, so account for both when comparing.
- Trace after: untraced prefill 24.36/24.93/25.58/27.17 ms; decode 41.43/37.02/39.38/41.67 ms. Traced prefill attention+KV 1.18–1.28 ms plus rope-prepare 0.030–0.031 ms; decode attention+KV 1.95–2.51 ms plus rope-prepare 0.042–0.053 ms. Separate runs on a noisy shared host, not a controlled CPU-counter experiment.
- 8/8 CTests; randomized strided vs gathered reference attention including invalid dimensions; ASan/UBSan model and attention tests; real-model prefill vs sequential checks for lengths 2/3/4/7/16/31, starts 0/3 and subsequent decode all max difference 0. F32 and original quantized five-position llama.cpp checks passed their respective 0.02 and loose 1.0 thresholds with matching argmax; quantized strict parity is not met by production.
- Added `--no-flash` to benchmark/logit checker and explicit reference flash setting output. Both default auto and disabled cases are available; default auto is retained for continuity. Benchmarks still differ in activation arithmetic and should not be called equal-precision runs.

### END-TO-END / OPEN
- Single-thread, same context 64, prefix 32/decode 16, warmup + four alternating samples, auto flash: new prefill 24.006 ms / decode 35.555 ms; llama.cpp 9.456 / 29.927 ms. Reference flash disabled: new 24.262 / 35.655 ms; llama.cpp 14.602 / 24.426 ms. Excludes load/tokenization/sampling; the two modes are separate runs. On this run neither phase beats reference; host drift and arithmetic differences limit generalization.
- Remaining prefill hotspots include Q5 value/output and FFN projections; decode vocabulary head is still largest. Need full batched kernels, head optimization, more models and real Zen 3 benchmarking, and performance-quality comparisons under matched arithmetic. No claims of general parity or victory.

## [RUN-004] 2026-12-17T10:50:00Z — MODE: HIGH — TARGET: paired Q5 prefill and FlashAttention-style CPU attention

### BASELINE / DOCUMENT REVIEW
- Re-read `ARCHITECTURE-1.md`, `ARCHITECTURE-2.md` and relevant CPU/attention portions of the suggestion documents. The plan calls for independently checked CPU math, separate prefill/decode tuning, then tiled online-softmax attention and device-specific backends. GPU ISA documents are references, not evidence of CPU performance. No HIP/Vulkan backend or GPU FlashAttention-2 implementation exists here.
- Same virtualized Xeon/GCC/Release/model workload as RUN-003, one thread, 32 prompt + 16 decode. Baseline untraced prefill 24.29/26.23/25.90/24.95 ms. Traced prefill V 3.41–3.74 ms and attention-output 3.02–3.60 ms; each has six layer scopes, not token scope counts. Shared-machine noise is substantial.

### ACTIONS AND MEASUREMENTS
- Added paired Q5_0/Q5_1 AVX2/FMA prefill projections with runtime dispatch and scalar fallback, reusing decoded blocks for two tokens. After change prefill V 1.81–2.06 ms and output 1.73–2.31 ms; untraced prefill 22.64/22.71/24.30/21.27 ms. Separate trace runs, not a rigorously interleaved A/B measurement. Added random/edge tests against scalar, including odd pairs via real model, and a build-time scalar-only quant test (`ENGINE_DISABLE_SIMD`).
- Added a selectable CPU tiled causal online-softmax implementation, query tile 4 and KV tile 32, with nonzero-prefix/GQA strides, stable rescaling and fixed attention scratch `4*(head_dim+2)+32` doubles. It is FlashAttention-style and inspired by FA2, **not** the actual GPU FA2 kernel or its parallel schedule. Default remains per-query strided; select with `set_prefill_attention(TiledOnline)` / `--tiled`. Decode remains strided.
- Alternating microbench per-query vs tiled, single CPU thread, head width 48, stride 288, warmed synthetic data, 7 rounds x 3 iterations: 32 queries 0.0312 vs 0.0324 ms; 128 queries/128 prefix 1.461 vs 1.487 ms; 512 queries 7.695 vs 7.813 ms; 1024 queries 31.828 vs 32.213 ms. All max output errors 0 in these samples. No speedup demonstrated; tiled remains an opt-in correctness/algorithm experiment, not a performance claim. Microbench is not end-to-end.
- Tried a Q8 head kernel accumulating the block dot before applying the scale. Real-head alternating-process medians before 1.036/1.435 ms, candidate 1.157/1.011 ms; noisy and inconclusive, with changed accumulation order. Discarded rather than claiming a win.
- Paired end-to-end auto-flash benchmark after Q5 (same workload/settings): strided new prefill 21.341/22.817/22.150/21.918 ms (median 22.034), llama.cpp 9.638/16.232/11.648/10.427 (11.037); new decode 41.624/61.275/45.199/46.351 (45.775), llama.cpp 32.517/67.905/52.264/39.698 (45.981). A separate tiled run gave new prefill 21.494 ms, reference 10.012; new decode 38.709, reference 41.446. Host drift and differing activation/attention arithmetic mean neither a decode win nor a tiled gain is established.

### VERIFICATION / OPEN
- 8/8 CTests; randomized tiled attention against per-query reference across lengths 1/3/4/5/31/32/33/67, prefixes 0/3/31/40, widths 2/7/48 and extreme logits; invalid sizes and output stride guards. Paired Q5 random tests, ASan/UBSan quant, attention and model tests passed; quant tests also pass forced scalar-only build. Independent ggml harness 1800 single-vector row/GEMV cases and 43 model matrix checks passed.
- On original quantized model both prefill modes vs token-by-token inference at starts 0/3, lengths 2/3/4/7/16/31/33/60 and subsequent decode max difference 0. Independent pinned llama.cpp check on dequantized F32 diagnostic with Flash Attention disabled: both modes, prefixes 0/3, lengths 2/3/7/33/60 plus following decode, max absolute errors 0.0000117–0.0000329 (threshold 0.02). Broader models and quality tests are still needed; original quantized production logits are not strict llama.cpp parity.
- Still no performance win against llama.cpp established for both phases; vocabulary head decode and FFN/matmul prefill remain material. Implement genuinely optimized multivector/GEMM and threading, evaluate actual Zen 3, and develop/validate actual GPU FA2 before claiming it exists. Full CPU-first inference features and rest of architecture roadmap remain unfinished.

## [RUN-005] 2026-12-17T11:12:40Z — MODE: HIGH — TARGET: FFN GEMM, threading, head, fusion and native reference

### BASELINE / HARDWARE
- Same TinyLlama SHA and workload as earlier runs, single-thread 32-token prefill, 16-token decode, FP32 KV storage, GCC 12.2 release. This sandbox has two virtual CPUs on one virtual Intel Xeon core (SMT), not the requested Zen 3 machine; actual Zen 3 scaling is NOT measured. Baseline untraced prefill 21.27/21.43/21.18/21.47 ms; traced gate/up/down 3.50/3.65/3.87 ms in first round. Counters unavailable and host load varies widely.

### ACTIONS / MICROBENCHMARKS
- Added runtime AVX2/FMA four-token FP32-activation GEMM tiles for IQ4_NL, Q4_K, Q5_0 and Q5_1 with scalar fallbacks, using each decoded 8-weight vector across four token vectors. Two- and one-token tails retained. These cover FFN gate/up/down and Q/K/V/output matrices used by the model. Accumulation order changes, so tolerance-based validation is required. After changes untraced prefill 16.05/16.04/16.01/16.11 ms in a separate trace run; traced gate/up/down 2.43/2.47/2.76 ms and V/output 1.27/1.14 ms in first round. Different runs, no interleaved control, no claim of causality beyond the isolated tests below.
- `prefill_gemm_bench` real weights, one thread, 32 vectors, 9 alternating samples x 4 iterations: IQ4_NL gate paired 0.589 ms → GEMM4 0.400 ms; Q4_K down 0.648 → 0.453; Q5_1 V 0.320 → 0.246; Q5_0 output 0.303 → 0.178. Max individual result differences between paired and four-token 1.2e-7–7.2e-7 on these inputs. These are kernel benchmarks, not full inference.
- Added per-model persistent worker pool: calling thread participates; prefill partitions token tiles, large single-vector projections (including vocabulary head) partition output rows. Default one thread, explicit 1–64 threads. No nested submissions, model is non-thread-safe. Traced 1-thread prefill 16.26/16.34/15.69/16.16 ms, separate 2-thread no-fusion 11.38/13.05/20.97/11.98; shared host noise and same-core SMT limit interpretation. No actual Zen 3 scaling claim.
- Added opt-in four-token gate/up/SiLU *scheduling* fusion (not one fused GEMM); pool dispatch shared across operations. Interleaved same-process 9 samples: at 1 thread no-fusion median 25.35 ms vs fusion 25.68; at 2 threads 16.64 vs 15.46, both in a much slower host interval than preceding traces, with broad sample overlap. Remains opt-in pending stronger measurements on target hardware.
- Head-specific A/B: expanded-F32 head weights vs native Q8 head, same inputs, warmed, 11 alternating samples x8. Quantized-weight/FP32-activation head 1.194 ms, 9,792,000 bytes; expanded-F32 2.942 ms, 36,864,000 bytes; max output error 0 for this input. Expansion/load excluded. Do not add 3.8x weight memory for a measured regression. Full-precision activations remain production default.
- Activation-policy experiment uses separate temporary ggml diagnostic binary, not production. Four fixed short prompts with 12 independent greedy steps: 47/48 positions agreed, one differed at the last step. Different histories after divergence are not directly comparable; this tiny token-agreement smoke test is NOT a language-quality evaluation. No approximate activation quantization was enabled in production; a real evaluation corpus is still needed before doing so.
- Revisited CPU tiled online-softmax after GEMM in separate end-to-end runs: 2-thread fused strided median 10.838 ms prefill vs tiled 10.744, but reference medians and host drift changed, so no tiled advantage established; remains opt-in, not GPU FA2.

### NATIVE LLAMA.CPP COMPARISON
- Built reference revision b8d32bd4fb5af838843a6616776b9a44dc3ac0b3 with `GGML_NATIVE=ON`, `GGML_OPENMP=OFF`, Release, target `llama`; confirmed native library paths. General `all` target failed in upstream app on missing build-info.h, so only reference library target was built. Reference was compiled `-march=native`; this does not represent Zen 3. Both engines use same thread count, KV storage precision, forced token IDs, one warmup + four alternating rounds; reference auto Flash Attention casts F32 K/V internally and quantizes activations, ours uses F32 activations. Load/tokenization/sampling excluded.
- 1 thread: new prefill 16.024/16.549/19.283/15.433 ms (median 16.287); reference 10.054/11.676/9.855/9.257 (9.954). New decode 42.741/42.640/39.772/37.306 (41.206); reference 45.912/45.262/41.329/42.351 (43.807). No robust decode win can be concluded from noisy samples.
- 2 threads, fused prefill: new prefill 10.560/11.927/10.826/10.850 ms (median 10.838); reference 5.116/5.157/4.767/5.248 (5.136). New decode 34.091/35.073/32.939/33.240 (33.666); reference 19.834/23.157/18.224/20.796 (20.315). Target 4 ms not met.
- Separate no-flash runs suffered pronounced machine slowdown: 1-thread new/reference prefill 25.41/27.37 ms, decode 77.26/71.19 ms; 2-thread fused prefill 17.96/17.43, decode 51.65/40.74. They do not isolate Flash Attention effects from drift. FP32 KV with reference no-flash still does not match activation arithmetic.

### VERIFICATION / OPEN
- 9/9 CTests; randomized four-token IQ4_NL/Q4_K/Q5_0/Q5_1 vs independent scalar rows, edge/overflow/zero-column cases; scalar-only quant build. ASan/UBSan quant, pool, model fixture passed; TSan pool and real-model two-thread/fused prefill/decode stress passed.
- Original model, self-consistency across 1/2 threads, fused/unfused, both attention modes, starts 0/3, lengths 2/3/4/7/16/31/33/60 and follow-on decode: 256 checks, max abs 1.43e-5, threshold 1e-4. Pinned non-native llama.cpp on dequantized F32 diagnostic, reference no-flash: 160 prefill/follow-on checks across both attention modes, 1/2 threads, fused/unfused, starts 0/3 and lengths 2/3/7/33/60, max abs 3.30e-5 (0.02 threshold). 1800 ggml single-vector and 43 model-matrix tests passed; separate GEMM4 randomized scalar comparisons cover the new path.
- Not complete: target 4 ms, native matching arithmetic, production quantized-activation quality, actual Zen 3 performance, broader models/context/thread counts, GPU FA2, production-grade multivector GEMM wider than four, and a representative quality suite remain open. All results are model/host/workload specific.

## [RUN-006] 2026-12-17T11:17:46Z — MODE: HIGH — TARGET: eight-token GEMM and decode scheduling

### BASELINE
- Same model/hash, virtualized Xeon, two virtual CPUs on one virtual core, one or two threads, 32 fixed prefill and 16 forced decode tokens, FP32 activations, FP32 KV. At 2 threads/fused, prefill samples 13.98/10.69/13.53/10.40 ms; first traced gate/up/SiLU 3.97 ms, down 1.98 ms, attention+KV 1.38 ms, head 0.85 ms. Decode head 11.61 ms/16 calls, gate/up/down 3.36/3.09/3.62 ms/96 calls each. No hardware counters. Timing is wall time and logical weights; shared host has large drift.

### ACTIONS / EVIDENCE
- Added 8-token register-tiled FP32-activation GEMM for IQ4_NL, Q4_K, Q5_0 and Q5_1. Each decoded eight-value vector is reused across eight activations; 4/2/1-token tails and scalar dispatch remain. FFN scheduling-fusion now uses eight-token tiles; general prefill pool partitions in 4-token units, which allows 8-token kernels when each partition has enough tokens.
- `prefill_gemm_bench` on actual model matrices, one-thread, alternating pair/GEMM4/GEMM8 within process, 9 samples x4 iterations. Gate medians 0.973/0.577/0.490 ms (large noisy samples); down 0.627/0.435/0.326; V 0.311/0.256/0.150; output 0.283/0.177/0.137. Max differences vs paired outputs 1.2e-7–7.2e-7. These are kernel-only measurements, not full-model latency.
- At 2 threads, `ffn_fusion_bench` alternated 9 prefill samples within one process: unfused median 12.409 ms (11.10–13.25), fused 10.644 (10.20–14.22), max logit diff 0. This is one noisy machine/workload, so fused remains opt-in. Separate post-change trace first round: gate/up/SiLU 3.04 ms, down 1.32 ms; attention+KV 1.45 ms, head 0.86 ms. Non-interleaved baseline comparison is subject to drift.
- Investigated parallelizing decode projections with >=256 output rows instead of >=1024. Sequential-process alternating order old/new/new/old: old untraced decode samples 31.1–37.5 and 35.7–44.0 ms; candidate 50.8–60.0 and 48.9–53.7 ms for 16 tokens. This host's dispatch/SMT overhead outweighed extra parallelism. Reverted threshold to 1024; no claim about actual Zen 3.

### NATIVE END-TO-END
- Same pinned `GGML_NATIVE=ON`, `GGML_OPENMP=OFF` llama.cpp library as RUN-005; same thread count, KV storage, warmup and fixed tokens; reference auto Flash Attention and activation quantization differ numerically from our FP32 activation path. Excludes model load, tokenization, sampling.
- Two threads/fused: new prefill samples 9.630/10.797/10.808/11.079 ms (median 10.803); native llama.cpp 4.967/5.390/5.686/5.188 (5.289). New decode 37.157/32.646/31.866/33.638 (33.142); reference 18.977/26.563/22.454/25.294 (23.874). Four-ms target remains unmet and no general win demonstrated.
- One thread/unfused: new prefill 13.985/12.697/13.159/13.097 (13.128), reference 10.561/9.453/8.995/9.923 (9.688); new decode median 36.577, reference 37.797 ms. The earlier 16.287 ms new prefill was a different noisy run, not a controlled A/B. Do not claim a decode victory from overlapping samples.

### VERIFICATION / OPEN
- 9/9 CTests; randomized GEMM8 and GEMM4 against scalar for all four types, invalid dimensions, overflow, zero-columns, and scalar-only build. ASan/UBSan quant passed; TSan real-model two-thread fused prefill/decode stress passed.
- 256 original-model self-consistency checks over two attention modes, fused/unfused, 1/2 threads, odd and even lengths, prefixes and follow-on decode: max abs 1.43e-5 vs sequential, tolerance 1e-4. 160 independent pinned llama.cpp F32 no-flash comparisons covering both modes, thread counts, fusion, prefixes and decode: max abs 3.30e-5, threshold 0.02. Original quantized model remains a different arithmetic policy; diagnostic ggml-dot/no-flash five positions still match exactly after disabling all engine batch kernels.
- Open: optimize decode without fine-grained pool wakeups; wider/better quantized GEMM, balanced work distribution and head efficiency; instrument real Zen 3 and larger models. Not production-quality coverage, no GPU FA2, no target completion, and no reproducible advantage over native llama.cpp established.

## RUN-007 — opt-in Q8 activation experiment

**Hypothesis:** integer dots with activations packed once for Q/K/V or gate/up
could reduce matrix cost. Environment/workload: same virtual Intel AVX2/FMA
2-vCPU host and 15M model as RUN-006, not Zen 3. Before: FP32-activation
GEMM8 and fused FFN, native-reference 2-thread prefill 10.803 vs 5.289 ms
(auto Flash, different activation/KV precision). Measurement floor and
instrumentation caveats remain those of RUN-006.

**Experiment and trace:** implemented symmetric 32-element Q8 activation blocks
and IQ4_NL/Q4_K AVX2 integer dot with scalar fallback, explicit opt-in, Q/K/V
and gate/up shared packing, Q5 and other formats FP32 fallback. Q8_0 head
remains FP32 activation. No claim of ggml Q8_K compatibility. Alternating
single-thread 32-token real-weight microbench, nine samples, 3 iterations:
IQ4 gate FP32 median 0.3310 ms, Q8 *prepacked* 0.7210 ms, packing 0.0077 ms;
Q4_K down FP32 0.3234, Q8 prepacked 0.8216, packing 0.0200. See
`build/run7-pack-avx.txt`. Initial scalar packing was 0.0476/0.1371 ms;
AVX2 packing substantially improved it but the dot/reduction remains slower.
Trace final q8 2-thread fused four untraced prefill 18.465, 16.789, 17.938,
16.641 ms, decode 41.737, 39.986, 38.989, 44.766 ms. Traced FFN gate/up
5.031 ms, down 2.692 ms, packing 0.267 ms. The earlier separate-run FP32
prefill samples were 9.431, 11.088, 12.354, 10.701 ms; non-alternating and
noisy, so do not claim a precise ratio. Native llama.cpp no-Flash comparison
Q8 experiment median prefill/decode 17.069/37.308 ms vs 10.927/17.168 ms;
reference uses different activation quantization. `build/run7-native-q8.txt`.
The 4 ms target remains unmet. Hardware counters unavailable.

**Correctness and quality:** 9/9 CTests, scalar-only quant and ASan/UBSan
quant passed. Random signed IQ4/Q4_K matrices and 1/3/9-token tails compare
against independently dequantized scalar dot of reconstructed Q8 inputs;
zero/invalid shapes, nonfinite and subnormal activations and saturation edges
covered. One subtle amplification was found: fallback batched versus sequential
FP32 arithmetic caused a Q8 quantization boundary to flip, yielding 0.1003
maximum logit discrepancy. Experimental Q8 mode now uses consistent fallback
GEMV arithmetic; 32 real-model prefill/decode comparisons across 1/2 threads,
fused on/off, both attention modes and lengths 3/8/17/33 have max difference
zero for this fixture. A small 28-position teacher-forced smoke test: 28/28
argmax agreement, mean/max absolute logit difference 0.0439/0.2682, mean NLL
5.7679 FP32 vs 5.7835 Q8 (delta +0.0156); four 12-token greedy continuations
matched 48/48 positions. Not representative corpus quality/perplexity; no
production quality conclusion. `build/run7-q8-quality-final.txt`.

**Decision and unresolved:** keep FP32 activation default. Q8 mode is research
only and slower; it does not justify automatic dispatch or a speed claim.
Investigate integer tile/reduction layout, Q5 and Q8 head support, pool
dispatches, short-prompt attention and representative quality on real Zen 3.
No new improvement to short-prompt attention or vocabulary-head kernel in this
run; earlier negative experiments remain documented. GPU FA2 remains separate.

## RUN-008 — reduce Q8 reductions, extend formats, attention and dispatch

**Hypotheses:** accumulate the integer dot's eight lanes across blocks and
reduce once per output; unpack Q5 high bits with vector masks; share a single
worker dispatch for Q/K/V; vectorize double-precision attention dots. Same
TinyLlama 15M model, virtual Intel 2-vCPU host, GCC and benchmark conditions as
RUN-007. Not Zen 3; shared host noisy, no hardware counters. FP32 baseline
RUN-007 trace prefill 9.43–12.35 ms and native llama auto-Flash 5.289 ms in
RUN-006; differing activation and Flash precision remain important.

**Changes:** replaced per-block horizontal integer reductions with FP32 vector
lane accumulation and one final reduction; extended experimental Q8 input
matmul to Q5_0, Q5_1 and Q8_0, including attention output and vocabulary head;
Q/K/V and gate/up reuse packed inputs. Q5 high-bit vector unpack is SIMD.
Parallel row splitting for the Q8 head. Added independent optional Q/K/V
single-dispatch prefill scheduling (`set_fused_qkv`); trace reports a combined
scope. Added runtime AVX2 double-precision attention dot with scalar fallback.
Existing full-precision activation behavior remains default; fused QKV remains
opt-in. No GPU FA2 is claimed.

**Measurements:** alternating 32-token one-thread real-weight microbenchmark,
9 samples x3, FP32 vs prepacked Q8 medians ms: IQ4 gate 0.343/0.492, Q4_K
down 0.340/0.566, Q5_1 value 0.152/0.203, Q5_0 attention output 0.136/0.191;
packing additional 0.008–0.020 ms. RUN-007 IQ4/Q4_K Q8 medians were
0.721/0.822 ms, non-alternating across runs. `build/run8-q8-all.txt`.
Alternating vocabulary head FP32 vs Q8 medians 1-thread 1.046/1.859 ms and
2-thread 0.818/1.040 ms, substantial host drift in two-thread samples;
`build/run8-head.txt`. An attempted two-row FP32 head kernel was *slower*
(2.257 vs 1.040 ms) and removed; `build/run8-head-pair.txt`.
Alternating QKV combined dispatch FP32 off/on 12.309/11.682 ms, Q8 off/on
14.935/13.799 ms; broad overlap, not proof of universal improvement;
`build/run8-qkv-bench.txt`. Alternating attention dot scalar/AVX2 for width
48: 32 queries 0.0326/0.0182 ms; 128 queries 0.472/0.288 ms, outputs identical
in this fixture (`build/run8-attention-alternating.txt`). This isolates dot
implementation, not full-model latency. Latest paired native comparison,
2 threads, 32 prefill/16 decode, fused FFN and QKV, FP32 activations: new
8.941/34.474 ms vs native llama auto-Flash 5.563/21.547 ms; four samples,
warmup, `build/run8-native-auto.txt`. Llama uses quantized activations and
Flash internal FP16 KV, so this is not precision-matched. The 4 ms target and
beating native llama have not been achieved.

**Verification:** 9/9 CTests, scalar-only quant/ops and ASan/UBSan quant/ops;
randomized 32-value Q5/Q8 and Q4_K/IQ4 weights, 1/3/9 token tails vs scalar
reconstructed-input reference, including negative Q8 weights, passed. Real
model 256 self comparisons with QKV fusion and lengths/prefixes, threads 1/2,
FFN fusion on/off and attention modes passed (maximum 1.43051e-5). Independent
160 F32 llama.cpp no-Flash comparisons passed; max 3.29018e-5. Q8 experimental
32 batch/decode comparisons with QKV fusion passed on deterministic fixture.
Tiny 28-position teacher-forced smoke: top-1 agreement 26/28, mean/max logit
absolute error 0.0660/0.4503, mean NLL FP32 5.7679 vs Q8 5.7639. Four
12-token greedy continuations matched 48/48. These are *not* representative
quality/perplexity validation. `build/run8-quality-attention.txt`.

**Open:** Q8 kernels still lose to FP32 GEMM and head; decode remains slower
than reference; more efficient integer matmul packing/tiling, smaller-model
scheduling, attention and head improvements, representative corpus quality and
actual Zen 3 profiling remain needed. No automatic Q8 dispatch.

## RUN-009 — review suggestion1/2 and implement CPU priorities

**Review:** suggestion files prioritize a Zen 3 AVX2/FMA scalar-fallback
backend, Q5_K/Q6_K kernels, separate prefill/decode policies and chunked
prefill. These are actionable for the existing restricted dense CPU engine.
The suggestions also discuss continuous batching, paged/radix KV, MoE, API,
HIP/GPU and speculative decode; these are not present, their quantitative
claims and hardware descriptions were not independently validated, and none
are assumed to improve this single-sequence CPU benchmark. In particular the
hardware formulas and architecture labels in the suggestions are not treated
as facts or dispatch rules. Still no Zen 3 host or hardware counters available.

**Changes:** Added runtime AVX2/FMA Q5_K/Q6_K GEMV with scalar fallbacks and
integrated into checked Matrix row dispatch. GGUF formats follow existing
independent-ggml-tested layouts; no quantized-activation approximation needed.
This addresses decode and the fallback batched path for these formats; dedicated
multi-token GEMM is not implemented. Added opt-in `set_decode_ffn_parallel`:
one worker dispatch partitions combined gate/up rows instead of scheduling each
small GEMV separately. Added `prefill(tokens, false)` to commit a chunk without
vocab head work, final `prefill(tokens)` returns logits. This enables a caller
to interleave chunks, but is not a continuous-batching scheduler, paged KV or
API. The TinyLlama target contains no Q5_K/Q6_K matrices; those kernel gains
are not responsible for its observed timings.

**Alternating measurements:** synthetic 1024x1024, 11 rounds x3, one thread,
Q5_K scalar 4.310 ms vs AVX2 0.221 ms; Q6_K 4.543 vs 0.225 ms. Warm-cache
kernel-only, not model throughput; `build/run9-kquant.txt`. Two-thread 16-token
decode fixed-prefix alternating 10 rounds, FP32 FFN off/on 39.155/30.971 ms,
Q8 off/on 52.164/48.895 ms, logits identical for this fixture; noisy shared
host, no target Zen 3 claim (`build/run9-decode-ffn.txt`). FFN scheduling is
opt-in. Four 8-token chunks, intermediate head on/off: FP32 19.839/17.721 ms,
Q8 26.046/22.356 ms; same final logits and exactly one head call with skipping.
Chunking itself is slower than a single 32-token batch on this fixture; its
purpose is scheduling fairness, not a standalone TTFT speedup. No mixed-load
scheduler or p99 latency measurement (`build/run9-chunk.txt`).

Native reference comparison with 2 threads, 32 prefill/16 decode, context 64,
warmup plus 4 rounds, fused FFN/QKV and decode-FFN enabled: new engine
11.554/32.978 ms vs llama auto-Flash 6.291/26.038 ms. Individual samples
and precision mismatch (FP32 activations here vs quantized reference, internal
FP16 KV in auto Flash) in `build/run9-native-auto.txt`. Shared-host variability
means not comparable as a precise cross-run improvement; target 4 ms and beating
llama remain unmet. Trace untraced decode samples 30.067/28.742/28.043/30.225 ms,
head 9.155 ms/16 tokens, fused gate/up 8.559 ms/16 tokens, 96 calls each
across 6 layers; `build/run9-trace.txt`.

**Validation:** 9/9 CTests; randomized K-quant 1/7 rows, 256/768/1024 cols,
unaligned weights, signed scales, invalid/overflow/zero shapes compared to
scalar; 1,800 independent ggml row/GEMV checks; Q5_K/Q6_K scalar-only build
and ASan/UBSan passed. Generated independent test fixtures by using ggml's
reference quantizer for all six FFN-down weights from a local F32 GGUF;
reference F32 copies dequantized by ggml. Against llama.cpp F32 no-Flash,
160 prefill/follow-up comparisons per fixture passed, max absolute logits
3.79086e-5 Q5_K and 3.62396e-5 Q6_K. Files ignored and transient; generator
`tests/make_kquant_fixture.py`. Decode parallel compared vs original across
threads 1/2/3/4, Q8 on/off, prefixes 0/3/17 and 8 decode steps; max logit
difference zero on fixture (`build/run9-decode-check.txt`). Real-model TSAN
combined QKV/FFN stress and model ASan/UBSan passed. Unit tests verify skipping
head for one-token and multi-token chunks and subsequent final logits.

**Remaining:** no Q5_K/Q6_K batched GEMM, real Zen 3 test, continuous batching,
paged KV, representative corpus quality, GPU/FA2 backend or production API.
Vocabulary head and decode FFN remain prominent, and the Q8-activation path
remains experimental and slower; do not claim production quality or 4 ms.

## RUN-010 — head, decode FFN, Q8 token-tile specialization

**Hypotheses / baseline:** RUN-009's 16-token decode trace showed head 9.155 ms
and gate/up+SiLU 8.559 ms; test a head layout and independently tile decode
FFN before redesigning Q8 GEMM. Same 2-vCPU virtual Intel Xeon host and 15M
fixture, no Zen 3 measurements or hardware counters. Shared host frequency
variation is visible in samples.

**Head experiment:** prototype transposed groups of eight Q8_0 output rows
with FP32 block scales, 32-token interleaved int8 weights; eight output lanes
per AVX register. Warmed, alternating 13 rounds x4, original vs transposed
medians: 1 thread 1.120/1.078 ms; 2 threads 0.658/0.591 ms. Sample ranges
overlap; max output error 2.38419e-7 on this input. Extra packed head consumes
10.37 MB in addition to the original 9.79 MB (or requires a separate storage
strategy), plus conversion time. Not integrated; dedicated experiment remains
`head_transposed_bench`, `build/run10-head-transpose-paired.txt`. No claim of
consistent end-to-end benefit. Specialized Q8 activation tile 1 also changed
the head experiment: FP32-activation 1/2-thread median 1.027/0.635 ms vs Q8
1.082/0.612 ms, range overlaps and Q8 is approximate. Alternating measurements
`build/run10-q8-head.txt`. This does not justify default Q8 head dispatch.

**Decode FFN:** added separate opt-in `set_decode_ffn_tile_activation(true)`
(requires parallel decode FFN) to compute gate/up and SiLU within disjoint row
ranges in one worker-pool dispatch. Three-way alternating 12 rounds on 16
fixed decode tokens, 2 threads: FP32 sequential/gate-up-parallel/tile-SiLU
medians 32.354/29.001/31.983 ms; Q8 51.098/53.932/46.071 ms, broad overlap
and host drift, `build/run10-decode-tiles.txt`. Same logits for tested inputs.
No universal win; both modes remain opt-in.

**Q8 GEMM redesign:** specialized formerly dynamic token count into separate
8/4/2/1-token AVX2/FMA tiles; still uses block-Q8 activation and vector lane
accumulation, no VNNI required. `q8_tile_compare` retains RUN-009 dynamic loop
for benchmark only and alternates 13 rounds x3 with prepacked inputs:
IQ4 gate dynamic/specialized 0.532/0.411 ms; Q4_K down 0.533/0.485; Q5_1
value 0.216/0.172; Q5_0 output 0.210/0.164. Bit-identical outputs for these
fixtures, `build/run10-q8-paired.txt`. Still slower than FP32 activation GEMM
on these tensors (separate FP32/Q8 alternation: gate 0.338/0.419, down
0.335/0.489 ms; `build/run10-q8-specialized.txt`). Different benchmark binaries
and hardware/precision do not support claims of universal speedups.

**End-to-end:** native paired comparison, 2 threads, context 64, 32 prefill,
16 decode, 4 samples after warmup, fused FFN/QKV and parallel decode FFN,
FP32 activation engine vs llama auto Flash: 8.679/30.840 ms vs 5.574/23.163
ms (`build/run10-native-auto.txt`); different activations and Flash KV
precision. Opt-in Q8 with tiled SiLU vs native llama no-Flash: 10.118/31.697
vs 10.968/19.525 ms (`build/run10-native-q8.txt`), but quantization schemes
and accumulation differ, samples overlap and warmup/noise remain limitations.
This is not a fair exact-precision win or a general speed claim. Q8 traced
prefill 9.65–9.92 ms, decode 29.52–31.81 ms, head traced 12.30 ms per 16;
`build/run10-q8-trace.txt`. 4 ms and decode target still unmet.

**Validation:** 9/9 CTests; randomized Q8 GEMM 1/2/3/4/7/8/9/15 token tails,
all supported formats vs independent reconstructed-input scalar reference;
scalar-only and ASan/UBSan quant passed. 32 Q8 model batch/decode comparisons
across 1/2 threads, FFN fusion and attention modes pass; 28-position teacher
forced 26/28 top-1 match vs FP32, max/mean logit difference 0.4503/0.0660,
mean NLL delta -0.00396; 48/48 generated token smoke, no representative
quality conclusion (`build/run10-q8-quality.txt`). 48 tiled/non-tiled decode
FFN combinations across 1/2/3/4 threads, Q8 on/off and prefixes 0/3/17,
8 following tokens: exact logits on this fixture. Real-model TSan stress with
combined prefill QKV/FFN and tiled decode FFN passed. Both experimental
precision and schedule modes remain opt-in.

**Remaining:** representative corpus quality, actual Zen 3 profiling, bigger
GEMM tiles/activation layouts, lower-cost head storage, Q5_K/Q6_K batched
GEMM, continuous-batch serving and GPU FA2 remain open.

## RUN-011 — FP32 activation head and decode

**Scope / baseline:** user asked to try FP32 activations. They were already
production default; quantized weights remain quantized, so this is *not* an
all-F32-weight model. `q8_activations=0` and zero activation-pack trace calls.
Same virtual Intel Xeon 2-vCPU model/harness as RUN-010, not Zen 3; no hardware
counters. Two-thread fused FFN/QKV + parallel decode FFN, prefill 32/decode 16,
warmup then four untraced runs: prefill 8.059/8.059/8.014/7.932 ms, decode
28.596/28.598/28.797/28.242 ms, head traced 9.875 ms across 16 calls and
parallel gate/up+SiLU 8.442 ms. `build/run11-fp32-trace-before.txt`.

**Change:** integrated the previously isolated eight-output transposed Q8_0
head layout behind explicit `set_packed_q8_head(true)`, runtime AVX2/FMA
checked, FP32 input activations, no Q8 activation quantization. It keeps the
original head for embedding/format fallback and a duplicate transposed layout;
`packed_q8_head_bytes()` reports the extra allocation, outside the model's
weight allocation limit. No change to default, no unsupported-CPU instruction
execution; disabling releases storage. Tied embedding row lookup is unchanged.
Arbitrary worker partition boundaries and row tails supported. It changes
floating-point summation order, so it is not bit-identical. Requires Q8_0 head;
other head formats return false. If Q8 activation mode is separately selected,
the packed-FP32 layout is not used for the head GEMM.

**Paired measurement:** alternating 12 rounds after warmup, 16 decode tokens,
fixed 16-token prefix, model load and packing excluded. One thread baseline vs
packed 34.829/33.868 ms; 2 threads 28.133/27.328 ms. One-time packing measured
8.104/8.370 ms and extra allocation 10,368,000 bytes (the original 9,792,000
bytes are retained). 2-thread samples baseline 28.312,28.150,27.466,28.117,
27.843,28.338,28.226,29.321,27.529,27.783,28.500,28.094; packed 27.246,
26.798,27.404,27.252,27.890,28.343,27.155,26.899,28.211,27.592,27.702,
27.226. `build/run11-fp32-head-model-final.txt`. Decode-only median suggests
~0.81 ms/16 token saving in this run, but sample overlap and shared-host drift
prevent extrapolation; setup cost and memory matter. Separate trace packed
head 8.577 ms/16 and FFN 7.641 ms, but non-alternating traced comparisons are
not a causal speed estimate (`build/run11-fp32-packed-trace.txt`). FFN
sequential/parallel/tile medians 37.930/29.944/29.899 ms on separate alternating
run, broad overlap (`build/run11-fp32-ffn.txt`).

**Reference:** 2 threads, same context 64/prefix 32/decode 16, llama.cpp native
no-Flash: engine prefill/decode 8.772/32.680 ms vs llama 11.228/18.203 ms,
4 measured paired rounds after warmup (`build/run11-fp32-packed-native.txt`).
Engine FP32 activations vs llama.cpp quantized activation dots are *not matched
precision*, and prefill/decode samples are noisy; not a general win or exact
quality parity. Native auto-Flash additionally uses internal FP16 KV. 4 ms
prefill target still unmet and decode still slower in this run.

**Verification:** 9/9 CTests; randomized Q8 head weights/scales and 1/7/8/9/17
rows, 96 cols, all row slices including unaligned worker boundaries and empty
slices, scalar-only fallback; ASan/UBSan tensor and real-model TSAN (packed head
plus fused QKV/FFN and decode tile) passed. Independent ggml Q8 row/GEMV
comparison with optional head layout passed 200 randomized blocks as part of
1,800 cases. Real model FP32 paths compared across 1/2/3/4 threads, prefixes
0/3/17, prefill and eight decode tokens, with/without head packing; maximum
absolute logit difference 6.19888e-6, 104/104 top-1 decisions matched, release
and subsequent decode checked (`build/run11-head-compare.txt`). This is a small
deterministic smoke test, not a representative language-model quality corpus.

**Open:** tune for actual Zen 3, improve decode/head without a duplicate
allocation, evaluate broader models and representative quality; optimize FFN,
activation Q8 remains experimental, no 4 ms claim. GPU FA2 and scheduler remain
separate unimplemented work.

## RUN-012 — compact FP32 head, dispatch and missing-cost tracing (partial)

**Scope:** user requested all four directions. This run implements compact
head storage and new instrumentation, measures FFN, pool and attention, and
repeats existing Q8 tests. The requested new FP32 output-row×token GEMM and
ggml-compatible Q8 activation implementation/comparison are NOT completed.
No new performance result is claimed for those two future kernels. No real
Zen 3, representative quality corpus, hardware counters, or llama reference
benchmark available in this run. Same 15M model SHA-256
58e4a0c44851897f4007f9c9018822348f7d74851790fa0ea1370ed82c36e003;
virtual Intel Xeon 2-vCPU host, GCC 12, Release; host/run timings differ
substantially from RUN-011 and cannot be compared directly across sessions.

**Change:** packed-Q8 head's 8-row interleave now stores the *original* 16-bit
GGUF scales instead of expanding to float. Runtime reconstructs exactly the
same scale; this does not quantize scales further. Eight-row block shrinks
288 to 272 bytes, from 10,368,000 to 9,792,000 extra bytes on this model,
a 576,000 byte (5.56%) saving. The original 9,792,000-byte tied weight is
still resident; this is not elimination of the duplicate head. For nonmultiple
of eight rows there is padding. Optional, existing AVX2/FMA feature guard and
FP32 activations retained. No extra F16C requirement. Layout changes may alter
performance; no claim that reduced bytes means faster execution.

**Paired end-to-end:** `fp32_head_model_bench`, 12 alternating samples,
16-token prefix and 16-token fixed decode, excludes load/repack. Compact-layout
run 1 thread unpacked/packed median 142.815/138.885 ms; 2 threads
146.009/139.178 ms; broad overlap, 8.546 ms setup in 2-thread run. Previous
expanded layout run immediately before change was 1 thread 148.435/147.541,
2 threads 155.222/146.870 ms, separate runs so not a controlled compact-vs-old
speed comparison. Logs `build/run12-head-before.txt` and `build/run12-head-compact.txt`
are transient. The current machine was much slower than RUN-011 even for the
baseline; avoid extrapolating to Zen 3 or claiming a speedup from these data.

**Tracing:** added scratch allocation/initialization, RMSNorm, and pool wait
scopes. Wait scope is on submitting thread during `condition_variable::wait`,
after caller work and lock acquisition, so it is not total dispatch cost or
worker utilization; it is nested in head/FFN/etc and MUST NOT be added to
those scopes. Tracing affects timings. First traced 32-prefix/16-decode run,
2 threads, packed head and fused FFN/QKV, decode-parallel: scratch 0.160 ms
(32 scopes), norm 0.084 ms (208 scopes), wait 13.749 ms (112 waits); head
17.243 ms, fused FFN 15.309 ms; other kernels and wall time in
`build/run12-trace.txt`. Prefill scratch 0.203 ms, norm 0.090 ms, nested wait
4.339 ms. Four untraced prefill 51.798/51.146/56.936/50.423 ms and decode
138.390/139.165/155.539/138.798 ms. Empty-scope floor ~57 ns wall on this
host. These are diagnostic samples, not a stable bottleneck ranking.

**Pool and FFN:** new `pool_dispatch_bench` records 9 samples of 2,000 trivial
participating dispatches, median 1/2/4 threads 0.0043/51.42/54.97 microseconds.
The per-worker writes and contention make this a no-useful-work dispatch
benchmark, not an estimate of useful-model wait. 4 threads oversubscribe two
vCPUs. 12-round alternating FFN serial/shared/tiled, two threads, FP32
137.888/144.047/146.025 ms per 16 tokens; Q8 825.472/749.661/746.211 ms,
all end-to-end, noisy host and overlapping samples, `build/run12-ffn.txt`.
Keep these schedules opt-in. Thread pool remains condition-variable based.

**Attention:** `attention_bench`, seven alternating samples ×3, width 48,
synthetic inputs, single thread, median strided/online ms: n=32 prefix=0
0.0157/0.0296; n=128 prefix=128 0.755/1.304; n=256 prefix=0 1.030/1.749;
n=1024 prefix=0 22.419/31.634. Maximum absolute output difference zero for
this fixture. This is not full-model latency, and n=1024 exceeds the model's
256-token context; it tests the standalone kernel only. Online stays opt-in.

**Existing Q8 only:** repeated pack/kernel microbenchmark and model smoke,
not a ggml-compatible implementation/comparison. 32-token IQ4 gate FP32/Q8
prepacked 3.899/4.005 ms plus 0.00645 ms packing; Q4_K down 1.186/7.642 ms
plus 0.0170 ms packing; shared virtual CPU, timing drift. 28 teacher-forced
positions 26/28 argmax match, max logit error 0.450274, mean error 0.0660,
mean NLL FP32/Q8 5.76790/5.76394; 48/48 greedy smoke tokens match; 32 batch
vs sequential cases zero difference. Small smoke, not a quality conclusion;
Q8 stays opt-in. `build/run12-q8-existing.txt`, `build/run12-q8-quality.txt`.

**Validation:** 9/9 CTests, including pool trace call-count test and random
compact-head row ranges/tails; tensor ASan/UBSan passed. Real model packed vs
baseline: 1/2/3/4 threads, prefix 0/3/17, 8 decode steps, max absolute logit
error 6.19888e-6 and 104/104 top-1 matches, release path checked. Original
head retained for embedding and batch paths. Tests do not establish quality
on unrelated models.

**Next:** implement FP32 output-row×token tiled IQ4_NL/Q4_K prototype, scalar
and real-model correctness and end-to-end alternating tests; implement and
independently verify genuine ggml Q8_0/Q8_K activation packing/dot semantics
with packing-inclusive model timings and held-out quality; get reproducible
hardware/reference baseline. Consider scratch reuse only if larger model or
new traces show material gains; preserve exception rollback. Test dispatch
strategies on real physical cores. 4 ms target and CPU-reference win remain
unproven.

## RUN-013 — FP32 row×token tile and ggml Q8 format experiment

**Scope and environment:** implement the two experiments pending after RUN-012.
Same 15M fixture SHA-256 `58e4a0c44851897f4007f9c9018822348f7d74851790fa0ea1370ed82c36e003`, virtual Intel Xeon 2-vCPU host, GCC 12 Release, not Zen 3. No hardware counters, model load/tokenization/sampling excluded. The absolute host timings remain much slower than earlier RUN-011 and are not comparable across sessions. No 4 ms target or llama.cpp advantage demonstrated.

**FP32 tile:** `gemm4_fp32_rows2` independently implements 2-output-row × 4-token IQ4_NL/Q4_K AVX2/FMA, with scalar fallback, row tails, and checked shape arithmetic. Activations are loaded once for both rows and each unpacked weight is reused for four tokens. `LlamaModel::set_prefill_rows2(true)` explicitly opts in; default remains existing GEMM8. Other weight types and token tails use existing kernels. Mode is ignored for Q8 activations, to avoid changing FP32 fallback rounding in the approximate path. This is an experiment, not an automatic dispatch policy.

Final 9-round paired microbench, 32 tokens, actual weights, baseline GEMM8 vs rows2 GEMM4 (median ms): IQ4 gate **3.918/7.716**, Q4_K down **1.234/14.877**, maximum output difference zero on fixture. This comparison includes different token tile sizes; it does not isolate why rows2 is slower. Full-model 7-round alternating, fused QKV/FFN, 2 threads, 32-token prefix: **56.892/128.518 ms**, samples baseline 56.892,58.624,54.894,60.413,57.646,52.429,55.076 and candidate 123.878,128.518,126.128,144.960,141.018,129.077,126.795. 8 and 17-token cases and 1-thread samples in `build/run13-rows2-final.txt` (transient). 1-thread 32-token baseline/candidate 101.403/247.810 ms. Large regression on this host, so do not promote the candidate. Additional 3-token existing prefix and follow-on decode matched on fixture, max logit difference 0 for 1/2 threads and lengths 8/17/32. Random scalar comparisons for both types, rows 1/2/3/7/8/17 and block counts 1/3/9; invalid and zero dimensions; 10/10 CTests, scalar-only and ASan/UBSan rows2 passed. These do not establish correctness across all models/ISAs.

**Q8 comparison:** `bench/ggml_q8_format_compare.cpp` is an isolated research harness, optionally linked to external reference via `GGML_REF_LIBDIR`. Builds reference functions from pinned llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3` with GGML_NATIVE=OFF and OpenMP off. It calls ggml's *reference* quantizers directly: IQ4_NL uses 32-value Q8_0 blocks with FP16 scale; Q4_K uses 256-value Q8_K blocks with signed FP32 scale and 16-value sums. Then it adapts them into our existing Q8ActivationBlock format and calls the existing Q8 GEMM; all adapter and reference packing time is included. It checks every row/token against ggml's generic quantized dot functions. This is not a native ggml repacked kernel, not optimized ggml packing, and does not add a ggml-compatible activation mode to the engine. Single-thread 32-token real-weight synthetic-input comparison; seven paired rounds, 2 iterations each:

- IQ4 gate: oracle max abs **2.38419e-7**. Current pack / pack+dot **0.00752/4.039 ms**; ggml reference pack+adapter / pack+adapter+dot **0.04924/4.120 ms**. Current vs FP32 max/mean 0.003531/0.0006191; ggml format vs FP32 0.003508/0.0006194.
- Q4_K down: oracle max abs **7.86781e-6**. Current pack / pack+dot **0.02216/7.715 ms**; ggml ref pack+adapter / pack+adapter+dot **0.05945/7.776 ms**. Current vs FP32 max/mean 0.005769/0.0009298; ggml format vs FP32 0.009485/0.0011924.

The adapter's -128 guard protects our signed AVX2 helper; this fixture did not trigger it. GGML Q8_K can have different scale and rounding from current per-32 packing. This is a matched *format/activation reconstruction* check against ggml generic dots, not a performance comparison to native llama.cpp. The benchmark explicitly initializes ggml's CPU tables; without that initialization the reference oracle is invalid. Full samples in transient `build/run13-ggml-q8.txt`. Q8 reference pack is scalar and includes conversion/zero-fill; timings cannot predict a native optimized implementation. Precision errors above are isolated matrix outputs on sinusoidal synthetic activations, not corpus quality, logit or perplexity data. RUN-012's 26/28 top-1 and NLL checks apply only to the current Q8 mode, not this ggml-format experiment. Full-model implementation and corpus quality for ggml Q8 remain open.

**Remaining:** target-specific row/token microkernel redesign (including compiler spill/code inspection) or discard experiment, independent native-reference tests on bigger models and real Zen 3, implement true in-engine ggml activation packing and separately test held-out full-model NLL/perplexity and packing-inclusive latency. Keep both current approximate Q8 and row2 experiments opt-in. No native ggml speed comparison was performed in RUN-013.

## RUN-014 — Drive inventory and full-model reference quality smoke

**Drive inspection:** listed both user-provided folders. The root contains
20 entries, including `tinyllama-15M-stories-Q3_K_M.gguf` and several
`Tiny-LLM` quantizations. The second folder (`modws`, a child of the root)
contains 23 files: 5 Qwen3-MoE parts plus split metadata, 10 Qwen3.5 Q8_0
parts, and 7 Ternary-Bonsai parts. The Qwen3-MoE metadata states five
83,309,728-byte pieces and original SHA-256
`4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`.
Downloaded part 1, verified SHA-256
`bd5e1504ba5de52985cf718d2c825a1b53854137586a7f1314e7fadce56bcf05`,
and checked header: `general.architecture=qwen3moe` with expert metadata.
The partial GGUF predictably fails full-file bounds validation. Deleted that
transient part afterward; did not download/reassemble the remaining pieces or
claim to validate the whole model. Current model constructor explicitly
accepts only dense `llama`, rejects MoE; it cannot run this Qwen3-MoE. Other
models in the second folder were not inspected for executable compatibility.
No quality-evaluation corpus was visible in either listing.

**Models tested:** root's TinyLlama-15M Q3_K_M SHA-256
`58e4a0c44851897f4007f9c9018822348f7d74851790fa0ea1370ed82c36e003`
and Tiny-LLM.Q4_K_M SHA-256
`9db93f52244f962b30bca9ca685c9aa3d388dfa6645d15eed3144fa5aa61b4af`.
Both metadata say Llama. Tiny-LLM is one layer width 192, GQA, with Q5_0,
Q8_0 and Q6_K (not a generic larger-model test). TinyLlama is 6-layer
width 288 with IQ4_NL, Q4_K, Q5_0/1 and Q8_0.

**Experiment:** `tests/ggml_full_model_quality.cpp` optionally links pinned
llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, generic CPU build,
OpenMP off, one thread, CPU only, Flash disabled, FP32 KV storage. Compares
three full-model executions on the same token IDs: engine FP32 activations;
engine's experimental 32-value Q8 activation mode (FP32 fallback for
unsupported matrices); and llama.cpp's own GGML quantized CPU path. Four
short, deliberately authored English passages, tokenized once per model by
our SPM tokenizer and teacher-forced identically; 120 TinyLlama and 114
Tiny-LLM next-token positions. Context reset per passage. Timing not measured.
The llama.cpp system is an independent implementation, with its own
quantization, dot arithmetic and potentially other implementation differences;
this is NOT an in-engine ggml-Q8-mode measurement or attribution of all
logit differences to activation format. Mean NLL is on these passages only,
not statistically representative held-out perplexity or a benchmark score.

TinyLlama, engine FP32 / engine Q8 / ggml reference: top-1 agreement against
FP32 **120/120, 117/120, 113/120**; mean NLL **5.142206, 5.162165,
5.159804**; mean absolute logit difference vs FP32 **0, 0.067547, 0.106814**;
max absolute **0, 0.710360, 0.895276**. Tiny-LLM: top-1 agreement **114/114,
113/114, 113/114**; mean NLL **4.980632, 4.980741, 4.979320**; mean abs
logit difference **0, 0.034794, 0.053595**; max **0, 0.295249, 0.549772**.
Scores must not be compared across different models/tokenizers. Small changes
in these samples do not establish model quality equivalence or improvement.
Original 28-position integer-token smoke also ran; it is superseded for this
report by the readable text fixture. CTests 10/10 passed. Reference/model logs
and model downloads are transient/ignored; reproduce by supplying the matching
reference source and library path to CMake (`LLAMA_REF_SOURCE`,
`GGML_REF_LIBDIR`) and running `ggml_full_model_quality MODEL.gguf`.

**Open:** a truly matched in-engine ggml Q8_0/Q8_K activation implementation
and full-model quality/performance comparison remains unimplemented; no
representative held-out dataset, no large compatible model from second
folder, no Zen 3 measurements. The current tests cannot characterize general
quality or support production deployment.

## RUN-015 — explicitly enabled/disabled Flash reference and decode-head conversion

**Scope / hardware:** Two separate paired comparisons on each of two user Drive
dense models, then optimize the measured decode head. Virtual Intel Xeon,
2 vCPUs, GCC 12 Release, AVX2/FMA/F16C. Not Zen 3, no hardware counters,
shared-host drift. Pinned llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`,
`GGML_NATIVE=ON`, OpenMP off, CPU only. `bench/llama_compare.cpp` now has
`--flash` setting `LLAMA_FLASH_ATTN_TYPE_ENABLED` explicitly as well as
`--no-flash`; the context logs confirmed enabled and disabled respectively.
Flash is a setting in **llama.cpp**, not GPU FA2 in this engine; ours used
strided CPU attention in both comparisons. F32 KV storage both; llama Flash
can internally use different KV precision. Engine FP32 activations and llama
quantized activation dots differ in both runs. Same model, fixed 32 prompt /
16 decode token IDs, 2 threads, context 64, model load/tokenization/sampling
excluded. Engine fused prefill FFN/QKV, parallel decode FFN, compact packed
Q8 head with F16C. Four measured samples after warmup, alternating engine and
reference within each run; FA-enabled and disabled are separate runs. Medians
are not precision-matched, not production workload or Zen 3 comparisons.

| Model | llama Flash | engine prefill / 16 decode ms | llama prefill / 16 decode ms |
|---|---|---|---|
| TinyLlama 15M Q3_K_M | enabled | 8.775 / 28.789 | 5.430 / 22.363 |
| TinyLlama 15M Q3_K_M | disabled | 8.352 / 28.734 | 11.067 / 19.245 |
| Tiny-LLM Q4_K_M (1 layer) | enabled | 2.304 / 8.852 | 1.063 / 7.357 |
| Tiny-LLM Q4_K_M (1 layer) | disabled | 2.308 / 8.858 | 1.413 / 7.753 |

TinyLlama FA-on individual engine prefill 8.675,8.876,11.276,8.315; reference
5.152,5.311,8.515,5.549; engine decode 29.057,28.522,28.297,33.267;
reference 21.767,18.920,23.839,22.960. FA-off engine prefill
8.191,8.513,8.153,8.626; reference 11.260,11.142,10.991,10.804; engine
16-decode 28.922,29.375,28.545,27.757; reference 18.912,19.974,19.084,19.406.
Other samples and reference logs in ignored `build/run15-*.txt` and `.log`.
Context Flash enabled in logs does not turn engine CPU tiled attention into
FA2. The 2.304 ms number is the one-layer Tiny-LLM, not a 4 ms TinyLlama
prefill result or evidence on a representative target model. No MoE support.

**Decode hypothesis / fix:** prior compact eight-row packed Q8_0 head saves
memory but converts eight FP16 scales one-by-one to float in each weight block.
RUN-015 first trace on TinyLlama, separate noisy run, head 23.424 ms/16 and
fused gate/up 6.734 ms/16; no-op scopes and overlapping wait caution apply.
Introduced F16C vector scale conversion behind AVX2/FMA/F16C runtime feature
checks, with old scalar conversion when F16C is unavailable or disabled.
Preserves the compact FP16 scales and FP32 input/accumulation. Only affects
the already opt-in packed head. `set_packed_head_f16c(false)` allows a
controlled A/B and avoids executing F16C on unsupported CPUs.

Paired in **one process and same model**, 12 alternating rounds, 16-token prefix
and 16 fixed decode tokens, 2 threads: TinyLlama old-scalar/F16C median
35.057/32.145 ms; samples overlap (see `build/run15-f16c-paired.txt`).
Tiny-LLM 11.957/8.650 ms (`build/run15-f16c-tinyllm.txt`). One thread
TinyLlama 46.377/39.009 and Tiny-LLM 18.546/13.015 ms. This is a local,
shared-host result, not a matched-precision win over llama.cpp; model packing
and load excluded. Default F16C conversion is selected only if the optional
head layout is enabled and ISA supported. Model retains extra 9,792,000-byte
copy for TinyLlama, not counted against GGUF weight limit.

**Validation:** 10/10 CTests; randomized finite Q8_0 blocks with row sizes
1/7/8/9/17, 96 columns and slices, scalar-vs-F16C equality, test disable and
original un-packed head restoration. Tensor ASan/UBSan passed; real TinyLlama
packed-vs-original across 1/2/3/4 threads, prefixes 0/3/17 and following 8
tokens max logit error 6.19888e-6, 104/104 top-1 matches; F16C-vs-scalar final
logits exactly equal for paired model fixture on both models. This is not a
representative model-quality evaluation. Scalar-only unsupported-ISA fallback
is kept, not a measurement on non-F16C hardware. FP32 activations default;
Q8 approximate activations remain opt-in.

**Open:** repeat on physical Zen 3 and broader models under controlled load,
precision-matched reference, accurate quality/corpus and timing distributions;
full GPU FlashAttention-2 and MoE remain unimplemented. More decode speed is
still needed and the 4 ms target for TinyLlama was not met here.

## RUN-016 — F16C projection scale conversions, prefill and decode

**Hypothesis/trace:** 2-thread 32-prefix/16-decode TinyLlama, fused QKV/FFN,
parallel decode FFN, packed head: prefill gate/up 2.824 ms, QKV 1.453,
down 1.263, attention+KV 0.738, head 0.682; decode head 8.369, gate/up
7.793, down 3.370 ms. Nested pool-wait 3.302 ms overlaps operation scopes;
do not sum. Shared virtual Intel 2-vCPU host, not Zen 3.

**Experiment:** opt-in `set_prefill_f16c` GEMM8 and `set_decode_f16c` GEMV
convert FP16 block scales with F16C on AVX2/FMA/F16C CPUs for IQ4_NL, Q4_K,
Q5_0/Q5_1, otherwise existing fallback. The decode option covers eligible
ordinary row projections, including QKV; specialized fused FFN paths may use
other kernels. Packed head has its separate F16C option. Both new toggles
are default off. Exact output for measured fixtures, but duplicating kernels
adds maintenance cost, so remove or refactor if larger controlled trials do
not justify them. Paths don't implement ggml activation quantization.

**Measurements:** 7-round alternating TinyLlama prefill32, 2 threads baseline
9.035 / F16C 8.477 ms; 1 thread 13.689 / 13.205. Actual weight microbench
IQ4 gate 0.350/0.315, Q4_K down 0.327/0.301, Q5_1 V 0.152/0.134,
Q5_0 output 0.129/0.137 ms. Samples overlap, and Q5_0 regressed.
12 alternating decode16 samples, 2 threads baseline/F16C TinyLlama
32.094/32.702 ms, Tiny-LLM 8.438/8.461; 1 thread 37.018/36.245 and
13.514/13.214. No reliable decode gain. Combined toggles 10 alternating
samples, 2 threads: TinyLlama prefill 8.808/11.105 and decode
32.466/32.292 ms; Tiny-LLM prefill 2.351/2.567 and decode 9.759/10.117.
Heavy noise and overlapping samples; no reliable combined win and no claim
of beating llama.cpp or achieving 4 ms. Raw `build/run16-*` are transient.

**Validation:** 11/11 CTests; random synthetic finite-scale matrices for all
four types, 1/3/8 rows, 1/3/9 blocks, unaligned input, GEMM8 and GEMV
bit-exact versus existing path; unsupported type returns false. Same tests
pass ASan/UBSan and `ENGINE_DISABLE_SIMD` scalar builds (fallback exercised;
not a physical unsupported-ISA machine). Real-model combined toggles exact
logits for 32 prefill plus each of 16 decode tokens for both models; prior
prefill tests include 8/17/32 and cached-prefix/follow-on decode. Not a broad
quality evaluation. Keep reference Flash on/off, FP32-vs-Q8 precision and
host noise caveats from RUN-015. Remaining work: controlled host and Zen 3,
real representative quality, genuine in-engine ggml activation mode, MoE,
GPU FlashAttention-2; these results do not establish completion of those.

## RUN-017 — short-prefill work partition and decode QKV trial

**Observation:** at exactly eight tokens, fused gate/up had one eight-token
work tile, so the 2-thread pool was not used; QKV separately dispatched
four-token tiles, giving up GEMM8 and paying three dispatches per layer.
**Change:** opt-in `set_short_prefill_parallel(true)` uses two independent
jobs for gate and up; fused QKV uses one job for Q+K and one for V, each
retaining the eight-token matrix kernel. Only applies to exactly 8 tokens,
two threads, and the corresponding fused option. Other lengths and thread
counts retain existing paths; disabled by default. It does not change decode.
Both FP32 and existing experimental Q8 activation modes are supported.

**12 alternating pairs**, 2 threads, model loaded outside timings, packed
head, fused FFN/QKV, parallel decode FFN, shared virtual Intel host:
TinyLlama FP32 prefill8 baseline/new **4.824/3.533 ms**, Tiny-LLM
**1.326/1.147 ms**; Q8 TinyLlama **5.493/4.191**, Tiny-LLM
**1.378/1.141**. These are eight-token numbers, NOT 32-token results, and
samples overlap on noisy host. TinyLlama FP32 decode16 in same benchmark
28.616/28.178 ms; no decode algorithm changed, so not evidence of decode
speedup. Raw `build/run17-short-final*.txt` are transient.

**Rejected:** separately tried dispatching small decode Q+K against V in a
single two-thread job. Tiny-LLM prefill8/decode16 comparison decode median
9.841/10.478 ms; other samples/lengths noisy and some worse. Removed the
change; more synchronization and imbalance can outweigh parallel work. No
claim of a decode fix. Need focus on head and FFN kernels/packing with
controlled hardware and matched-precision llama.cpp, not more task dispatch.

**Checks:** 11/11 CTests; alternating model comparisons on both dense models,
FP32 and experimental Q8, n=7/8/9/16/32, initial cached prefix then prefill
and each of 16 following decode logits: max difference 0. ASan/UBSan model
benchmark passed on Tiny-LLM across those lengths/modes. This is smoke parity,
not representative quality, and two-thread coverage only. The 4 ms result is
not the earlier 32-token target, nor a Zen 3 or llama.cpp comparison. MoE,
GPU FA2, in-engine ggml activation parity, and broader validation remain open.

## RUN-018 — decode head independent accumulation chains

**Hypothesis:** packed Q8_0 head FP32 GEMV used a single dependent 32-FMA
accumulator per weight block. Four independent chains reduce the dependency
length without additional worker dispatch; their final tree reduction changes
FP32 rounding. Implemented `set_packed_head_four(true)` as opt-in for the
existing packed eight-row head, requiring runtime AVX2/FMA/F16C; falls back
to the existing kernel when F16C disabled/unsupported. No added packing
storage; existing optional duplicate head remains (TinyLlama 9,792,000 bytes,
Tiny-LLM 6,528,000 bytes). Ordinary un-packed head and Q8 activation mode
are not switched to this kernel. Default remains off.

**Paired 12-round model timing**, 16 fixed decode tokens following 16-token
prefill, model loading and packing excluded, FP32 activations, fused FFN/QKV,
parallel FFN, packed head and F16C on. 2-thread TinyLlama old/new
**29.424/26.164 ms**, Tiny-LLM **9.752/7.447 ms**. One-thread respectively
**35.233/29.022** and **13.354/9.084 ms**. Shared virtual Intel 2-vCPU host,
not Zen 3; samples overlap and differ by model. Trace with 32-token prefix and
16 decode, run 4: vocab head 7.243 ms, FFN gate/up 8.381, down 3.428;
nested pool-wait 5.283 overlaps operations. Earlier RUN-016 trace is separate
and not a controlled paired comparison. Full samples are transient under
`build/run18-*`.

**Reference check:** native pinned llama.cpp, two threads, F32 KV, 32/16 fixed
tokens, 4 paired rounds, 1 warmup, engine FP32 vs llama.cpp quantized
activations (not matched arithmetic). Flash on engine/reference prefill
**12.491/7.437 ms**, decode **36.533/33.857**. Flash off prefill
**11.109/12.848**, decode **29.777/28.675**. Shared host was particularly
noisy; samples available in transient logs, Flash state in reference log;
no reliable broad competitive claim, and no GPU FA2 implemented. Different
runs from the 12-round A/B, cannot use reference timings as the A/B.

**Validation:** 11/11 CTests. Random finite Q8_0 blocks including negative
values/scales, rows 1/7/8/9/17 and all subranges, padded row tails; four-chain
vs existing packed tolerance and non-F16C fallback. Both real models, 1/2/3/4
threads and cached prefix lengths 0/3/17, each of 8 decode steps and prefix
logits: TinyLlama max absolute 5.96046e-6, Tiny-LLM 4.76837e-6, 104/104
argmax matches each. ASan/UBSan tensor and Tiny-LLM full-model comparison
passed; SIMD-disabled tensor test passed (not a physical unsupported-ISA
machine). This is a small parity smoke test, not representative quality or a
bit-exact guarantee; accumulation order changed. Further targets are prefill
and decode FFN (largest remaining decode trace component), dispatch overhead,
controlled host and Zen 3 benchmarking, full-model in-engine ggml activations,
MoE, and GPU FA2. Existing 32-token 4 ms goal is not met here.

## RUN-019 — IQ4_NL FFN two-row decode kernel

**Hypothesis:** reuse FP32 activation loads between two independent IQ4_NL
weight rows, without extra pool dispatch or packed-weight allocation. Added
opt-in `set_decode_iq4_rows2(true)`, restricted to gate/up decode FP32 GEMV,
with odd-row tail and scalar/unsupported-type fallback; active with single
thread or existing parallel FFN scheduling. Experimental Q8 activations use
their existing path. If both the IQ4 rows2 and F16C GEMV switches are enabled,
IQ4 rows2 takes precedence; other types follow the ordinary F16C setting.
Original per-row FP32 accumulation order retained. No prefill change.

**Measurements:** actual TinyLlama layer-0 IQ4 gate isolated 15 alternating
rounds of 100 GEMVs baseline/rows2 **0.028985/0.027544 ms**, up
**0.028794/0.027338**; exact fixture output. Whole-model 12 paired rounds,
16 decode after 16 prefix, 2 threads, packed four-chain head and parallel FFN:
TinyLlama **30.305/30.425 ms**; one thread **36.390/35.584 ms**. Samples
substantially overlap and host drift is large; the microkernel gain did not
translate into a demonstrated 2-thread model win. Tiny-LLM gate/up are Q5_0,
so the experiment falls back and is not evidence for this IQ4 kernel. Keep
opt-in only pending more controlled performance data; consider deleting if
broader tests cannot justify maintenance. Model load and head packing excluded.

**Reference:** pinned llama.cpp CPU b8d32bd4fb5af838843a6616776b9a44dc3ac0b3,
native, OpenMP off, 2 threads, context64, F32 KV, 32 prefix / 16 fixed decode,
4 paired rounds, 1 warmup. Engine uses packed four-chain head and IQ4 rows2;
engine FP32 and reference ggml quantized activations do not match arithmetic.
Median milliseconds (engine/reference): TinyLlama Flash on prefill
**8.645/5.340**, decode **25.857/25.295**; Flash off prefill
**8.580/10.967**, decode **25.616/20.452**. Tiny-LLM Flash on prefill
**3.024/1.288**, decode **10.352/8.632**; Flash off prefill
**2.630/1.253**, decode **7.081/7.405**. Very small samples on noisy virtual
Intel host, not representative and not precision-matched; no general claim
of winning or physical Zen 3 validation. Flash is reference CPU setting, not
GPU FA2. 32-token 4ms target not met for TinyLlama.

**Trace:** TinyLlama 32/16, 2 threads run 4, gate/up 8.320 ms, head 6.476,
down 3.521; nested pool wait 4.232 overlaps scopes. Not a paired comparison
with previous traces. **Tests:** 11/11 CTests; randomized unaligned IQ4 blocks
1/3/8 rows, 1/3/9 blocks and invalid columns match normal GEMV exactly; scalar
fallback build and quant ASan/UBSan pass. Both models, 1/2/3/4 threads,
prefix lengths 0/3/17 and each following 8 decode logits, max difference 0;
TinyLlama full-model ASan/UBSan comparison passed. Tiny-LLM exercises fallback.
Small deterministic parity smoke, not comprehensive quality; raw samples in
transient `build/run19-*`. MoE, genuine in-engine ggml activation mode, GPU
FA2, broader model coverage and reliable target-hardware tests remain open.

## RUN-020 — in-engine ggml-style activation refactor

**Change:** `set_ggml_q8_activations(true)` adds in-engine quantization and
integer projection for IQ4_NL/Q5_0/Q8_0 with ggml-reference Q8_0 rounding and
FP16 scale, Q5_1 with Q8_1 FP16 scale and independently FP16-rounded scaled
sum, and Q4_K with signed-scale Q8_K, all adapted to our internal 32-element
block layout. Shared per-input packing selects only formats required by the
consumer matrices. Q8_K may contain -128: our signed-dot trick is used with
Q4_K's nonnegative 0..15 codes, where the -128 edge and i16 saturation are
safe; -128 is not permitted for other signed weight formats. Other weight
types fall back to FP32. Q8 activations remain opt-in; head can optionally
remain FP32 using `set_ggml_q8_head(false)` and optional packed head. Added
AVX2 quantization and scalar fallback, but not upstream native repacked GEMM.
Reference-format pack is compared to ggml reference functions; upstream
runtime can use different quantization rounding/order. This is *partial*
ggml-compatible routing, not byte-for-byte native ggml storage or complete
model parity. In particular Q3_K/Q4_0/Q5_K/Q6_K remain FP32 and CPU FA can
use different KV precision. Scratch block grew from 40 to 44 bytes. Legacy
Q8 mode uses the same shared routing refactor; reduction/codegen differences
can propagate across quantization boundaries and change its earlier smoke
metrics. FP32 is still the default.

**Performance, honest negative result:** 10 alternating pairs, 2 threads,
32 prefill / 16 decode, TinyLlama FP32/partial-ggml **8.247/10.345 ms**
prefill, **27.680/31.384 ms** decode; Tiny-LLM **2.578/2.558** and
**9.537/10.535**. Existing packed head and FFN scheduling used; load and
packing head copy excluded. This experiment did not make the engine reliably
faster. Opt-in, not promoted. Hybrid FP32-head trial also gave no reliable
whole-model win on the noisy host; see `build/run20-hybrid-*` (transient).
Current quantized head bypasses the faster packed FP32 head. Trace of an
earlier version implicated Q8 gate/up, down, head and activation pack; raw
trace is not a clean paired measurement, and F16/Q8 routing was revised after
that trace. Next meaningful work is an actual packed multi-row/multi-token
integer Q8 GEMM/GEMV, fused pack reuse and cheaper reference-compatible pack,
not more tiny dispatch tweaks. Do not claim GGML format alone speeds kernels.

**Reference:** pinned native llama.cpp CPU, 2 threads, 32/16 tokens, F32 KV,
4 paired rounds plus warmup; engine partial-ggml/reference medians ms:
TinyLlama Flash on prefill **13.201/6.212**, decode **44.128/33.253**;
Flash off **11.172/10.990**, **35.519/21.015**. Tiny-LLM Flash on
**4.079/1.351**, **20.038/9.427**; Flash off **2.584/1.199**,
**10.209/8.066**. Shared virtual Intel host highly noisy, samples overlap;
engine still has FP32 fallbacks and different operation order, so not an
entirely matched-arithmetic comparison. Flash is reference CPU attention,
not GPU FA2. These were run after the Q8_1 addition and Q5_1 offset correction.

**Quality smoke:** four teacher-forced passages, CPU reference no Flash,
F32 KV, 1 thread: partial-ggml vs llama top1 **116/120** TinyLlama,
**112/114** Tiny-LLM; mean abs logits **0.08441/0.05159**, max
**0.66677/0.60748**. FP32/partial/reference mean NLL TinyLlama
**5.14221/5.16814/5.15980**, Tiny-LLM **4.98063/4.98520/4.97932**.
Not a representative dataset or proof of quality equivalence. Fixed mode
before inference; activation mode cannot safely change with an active cache.

**Validation:** 12/12 CTests with pinned optional reference, including 300
random cases per Q8_0/Q8_1/Q8_K format compared to ggml reference packing and
IQ4/Q5_1/Q4_K generic dots; negative/positive extremes and -128 Q4_K case.
SIMD-disabled reference comparison and ASan/UBSan quant checks pass; TinyLlama
model benchmark passes ASan/UBSan. No physical non-AVX or Zen 3 testing.
Open: larger corpus, independent type coverage, optimized repacking and
per-weight kernels, MoE, GPU FA2, 32-token 4 ms target. Transient raw files
under `build/run20-*`.

## RUN-021 — packed 8-row, multi-token Q8_0 integer head

**Change:** new opt-in `set_integer_q8_head(true)` stores an additional packed
Q8_0 head in 8-row blocks, each block 8 groups × 8 rows × 4 adjacent int8
weights plus eight original FP16 scales (272 bytes). AVX2/FMA/F16C runtime
required for packing; unsupported CPU/type returns false and ordinary paths
remain. The integer kernel broadcasts four Q8 activation bytes, accumulates
8 row dot products with AVX2 maddubs/madd, then scales; 1/2/4/8-token tiles
share weight loads. Handles arbitrary row slices, tails and batch counts. Q8_0
activation values must be [-127,127] (including when weights are -128), so
adjacent signed pairs cannot saturate int16; Q8_K -128 activations are NOT
valid for this Q8_0 head. Reordering floating-point accumulation can change
rounding. No new thread dispatch; existing pool partitions rows. The separate
FP32 packed head is not required; enabling both adds both allocations.
Model loading/head packing excluded from inference timings. User can release
this copy with `set_integer_q8_head(false)`.

**A/B measurements:** 12 alternating rounds, 2 threads, 32-token prefill /
16 decode, ggml-style partial activations, fused QKV/FFN and parallel decode
FFN. TinyLlama unpacked/packed **10.860/10.607 ms** prefill and
**33.861/27.583 ms** decode; Tiny-LLM **2.416/2.229** and **10.835/6.319**.
Single-thread decode TinyLlama **38.779/26.381**, Tiny-LLM **15.942/6.814**.
Legacy Q8 activation 2-thread decode **34.729/28.362** and **10.847/6.249**.
Shared virtual Intel host; samples overlap and performance is workload and
model dependent. Packing cost in this run TinyLlama **11.13 ms**, **9,792,000
extra bytes**; Tiny-LLM **7.26 ms**, **6,528,000 bytes**. These are additional
to original weights, and another FP32 packed copy if separately enabled.
All samples under transient `build/run21-head-*`. TinyLlama single-thread
head-only actual weight microbenchmark old/new 1 token **1.291/0.608 ms**,
4 tokens **2.551/1.114**, 8 tokens **4.229/1.859**, 32 tokens **17.355/6.974**;
prepacked activation input and output buffers, pack-once 10.827 ms excluded;
head microbenchmark is not full prefill, which usually only computes final
logits. This work targets Q8_0 head; IQ4 and Q4_K FFN do not use this layout.

**Pinned CPU reference:** llama.cpp b8d32bd4fb5af838843a6616776b9a44dc3ac0b3,
native CPU/OpenMP off, 2 threads, F32 KV, 32/16 fixed tokens, 4 paired rounds
and warmup. Engine partial-ggml + integer head/reference medians ms:
TinyLlama Flash on prefill **10.908/6.285**, decode **31.723/29.498**;
Flash off **11.176/11.386**, **34.319/28.023**. Tiny-LLM Flash on
**3.362/1.252**, **6.998/9.145**; Flash off **2.409/1.256**,
**5.957/7.303**. Engine has partial format routing/FP32 fallbacks and
different reduction and reference Flash may change KV precision; this is NOT
fully matched arithmetic or proof of a general win. Tiny host, 4 samples,
high noise, no Zen 3 or GPU FA2. 32-token prefill 4ms target not met for
TinyLlama. Raw runs `build/run21-ref-*` are transient.

**Trace:** one non-paired 32/16 2-thread run: gate/up 9.025 ms, down 6.129,
integer head 4.726, pack 0.556, nested pool wait 4.930 overlaps op scopes.
FFN quantized GEMM/GEMV remains a major target.

**Checks:** 12/12 CTests; tensor randomized Q8_0 rows 1/7/8/9/17, all row
slices, batch sizes 1/2/3/4/7/8/9, padded row tails, signed weight/activation
extremes (-128 weights and ±127 activations), both paths and disable. 4
teacher-forced passages in independent no-Flash llama.cpp quality harness:
integer-head versus same in-engine ggml activation mode, TinyLlama max
**7.629e-6**, mean **5.788e-7**, top-1 **120/120**; Tiny-LLM max **6.676e-6**,
mean **5.054e-7**, **114/114**. This validates the head relative to existing
quantized engine, not complete quality parity with llama.cpp or broad corpus.
ASan/UBSan tensor + Tiny-LLM full model pass, scalar-only build fallback pass;
not tested on physical unsupported-ISA or Zen 3. MoE and GPU FA2 remain open.

## RUN-022 — FULL CPU-path audit and packed IQ4 FFN

Full execution-path map, three prior RUN summary, trace floor, source-level
reference investigation, competing hypotheses, timing, caveats and next
experiments: `docs/SHERLOCK_FULL_CPU_AUDIT.md`. Scope is the entire current
CPU engine path and targeted source inspection of llama.cpp, not an actual
operation-level trace of llama.cpp; hardware counters unavailable (`perf` not
installed). Host virtual Intel 2 vCPU, KVM, GCC 12.2, not Zen 3. Empty trace
wall floor 50.9 ns; 2-thread no-op dispatch median 46.9 µs on this noisy host,
not directly additive to measured operation timings.

Run-4 2-thread 32/16 trace (packed head, partial ggml Q8, new IQ4 packed FFN):
prefill QKV 2.341 ms, gate/up 2.184, down 1.792, pack 1.091, attention 0.730,
head 0.583; decode gate/up 5.932, down 5.973, head 4.854, Q/K/V 1.123/1.060/
1.553, attention 1.114, pack 0.538. Nested pool-wait 3.236 overlaps operation
scopes. Trace vs untraced run4 prefill 9.984/10.435, decode 24.241/24.482 ms;
other rounds vary substantially. Logical weight byte counters are not
measured memory traffic. See report for full timing and path decomposition.

**Change:** opt-in `set_integer_iq4_ffn(true)` expands IQ4_NL gate/up blocks
into 8-row/4-column interleaved int8, reuses activation loads for multi-row,
and uses 1/2-token tiles with AVX2/FMA/F16C; unsupported types skipped,
non-AVX CPU returns false, FP32 projections unaffected. Extra 2,820,096
bytes TinyLlama, ~3.9–4.3 ms setup, additional to GGUF and separately packed
head. First fast reduction reordered across columns and caused quantization
boundary amplification: 0.535 max logit difference and 119/120 same top1 in
4-passage teacher-forced smoke vs old Q8 engine. Replaced with eight original
lane accumulators and exact original sequential reduction; do not ship the
first non-exact experiment. Synthetic input and full-model tests are now
bit-exact relative to same packed-head configuration for tested fixtures.

**Performance:** 12 alternating pairs, 2 threads, both with integer head and
partial ggml activations, TinyLlama 32 prefill/16 decode baseline/new repeat
**10.618/10.252 ms prefill**, **26.645/25.002 decode**; earlier independent
noisy run **11.635/10.836**, **35.603/32.094**. Samples overlap. Actual
TinyLlama IQ4 gate single-thread kernel old/new n=1 **0.0270/0.00669 ms**, n=4
**0.0549/0.02536**, n=8 **0.09994/0.05036**, n=32 **0.41768/0.20423**;
pack 0.372 ms outside timing. Exact on tested matrices. Not a guarantee for
other model dimensions/ISA or physical Zen 3.

**llama.cpp reference:** native CPU pinned b8d32bd4fb5af838843a6616776b9a44dc3ac0b3,
OpenMP off, 2 threads, F32 KV, 32/16 fixed tokens, 4 alternating rounds.
Engine partial-ggml + integer head and IQ4 FFN/reference medians ms:
TinyLlama FA on prefill **10.212/5.147**, decode **25.822/19.591**; FA off
**10.130/10.895**, **26.625/19.926**. Tiny-LLM no IQ4 FFN packed, FA on
**2.307/0.940**, **5.857/7.796**; FA off **2.418/1.442**, **5.613/7.593**.
Tiny noisy sample, partial ggml formats and different reductions, FA precision
may differ: not a precision-matched comparison or general win. GPU FA2 and
MoE still unimplemented. TinyLlama prefill32 4 ms target not achieved.

**Tests:** 12/12 CTests; IQ4 random scales, rows 1/7/8/9/17, all slices and
batch 1/2/3/4/7/8/9 exact equality with original Q8 SIMD; F16C unsupported
falls back. TinyLlama 1/2/3/4 threads, prefix 0/3/17 plus 8 decode logits,
FFN toggle/repack: exact match; teacher-forced 120 positions exact vs identical
packed-head Q8 engine (not external quality parity). ASan/UBSan tensor +
full model and SIMD-disabled tensor builds passed. 4-passage quality is not
representative, no real unsupported-ISA/Zen3 hardware. Raw logs transient in
`build/run22-*`. Remaining: Q4_K down and QKV, reference op-level tracing,
accuracy/corpus, genuine broader activation format coverage, MoE, GPU FA2.

## RUN-023 — reference graph trap + exact Q4_K scale reuse

Detailed competing-hypothesis analysis and CPU comparisons appended to
`docs/SHERLOCK_FULL_CPU_AUDIT.md`. New `bench/llama_graph_trace.cpp` records
actual pinned-reference graph node names, shapes and types with the public
evaluation callback: Flash enabled yields FLASH_ATTN_EXT; disabled yields
separate kq/softmax/value ops. The callback splits and synchronizes every
graph node, drastically altering execution: final traced decode16 about
162–178 ms vs 28–29 ms untraced Flash-on and 164–184 vs 29–31 ms Flash-off.
Therefore node timings are not native costs and cannot be compared to engine
scopes; reference active microkernel/repack remains unknown. This is a useful
topology trap, not a fair kernel profiler.

Our Q4_K integer projection repeated two FP16 scale conversions eight times
per 256-element block. Added opt-in `set_q4k_scale_cache(true)` for FFN down,
AVX2/FMA and existing scalar fallback, same operation and reduction order,
no extra memory copy, no new thread dispatch. Actual TinyLlama Q4_K down
one-thread old/new kernel ms n=1 **0.05856/0.03357**, n=4 **0.08576/0.05593**,
n=8 **0.11554/0.11228**, n=32 **0.47491/0.46063**, exact outputs. 12 paired
rounds 2-thread full model old/new prefill32 **9.947/10.020 ms**, decode16
**27.188/24.914 ms**; noisy overlapping samples; no prefill win asserted.
Run4 engine trace decode gate/up 6.306 ms, down 3.548, head 4.978, pack 0.579,
nested wait 3.227 (overlap), not a paired comparison to RUN-022 trace.

Pinned llama.cpp CPU, 4 paired rounds, 2 threads, 32/16, F32 KV, partial-ggml
activation, engine/reference medians ms: TinyLlama FA on prefill **11.197/
5.950**, decode **25.900/26.428**; FA off **11.783/11.601**, **26.776/
23.924**. Tiny-LLM FA on **3.184/1.214**, **6.863/8.146**; off **3.188/
1.819**, **7.175/9.251**. Samples overlap and CPU arithmetic not fully
matched, no reliable TinyLlama win; no Zen 3, GPU FA2 or MoE.

Validation 12/12 CTests, synthetic random Q4_K with Q8_K and -128, n 1/2/3/4/
7/8 exact cache on/off, model 1–4 threads prefix 0/3/17 + 8 decode logits
exact, ASan/UBSan quant and model, scalar-only build fallback. Small parity
smoke not broad quality. Raw data transient `build/run23-*`.

## RUN-024 — low-overhead reference graph loop trap; QKV and precision

Full method, reproduction, results and limitations in
`docs/SHERLOCK_RUN24_CPU_DISPATCH.md`. New disposable pinned-reference source
instrumentation times thread-zero normal node + existing barrier, with no graph
split/new barrier; records actual worker-zero repack template and GEMM/GEMV
chunk, tiled, llamafile and vec-dot paths. Record count overflow=0. Six paired
rounds probe off/on Flash-on prefill32 **5.690/5.668 ms**, decode16 **27.136/
28.389 ms**; Flash-off **12.323/12.280**, **25.527/24.624**. Another pass had
Flash-on decode **27.485/32.645**, so substantial perturbation remains possible;
node scopes include quantization/wait and don't equate to pure kernel costs.
Observed IQ4 Q/K and gate/up, Q4_K down repack inter8/cols8 with worker-zero
prefill GEMM/chunk tails GEMV, decode GEMV; Q5_0 V/O prefill llamafile packed,
decode vec-dot; Q5_1 V vec-dot; Q8 head vec-dot. Exact SIMD not established.

Added opt-in `set_integer_iq4_qkv`, expanding eligible IQ4 Q/K/V to existing
exact-order rows8 format. TinyLlama 1,057,536 extra bytes, 1.468 ms setup;
Tiny-LLM no eligible QKV. Real Q matrix old/new n1 **0.01003/0.00257 ms**,
n32 **0.15350/0.07598**, exact fixture. Full TinyLlama 12 paired rounds 2t
partial-ggml + packed head/FFN + scale reuse: prefill **10.240/9.967 ms**,
decode **23.612/23.477 ms**, overlaps/no robust gain; setup excluded. 1–4t
prefix/decode exact parity, 120-position teacher forced FFN+QKV vs same
head-only exact; 12/12 CTests, ASan/UBSan tensor/model passed.

Pinned llama CPU engine/reference, 2t 4 rounds, full opt-in setup, TinyLlama
Flash on prefill **10.392/6.045 ms**, decode **24.003/28.301**; off **11.720/
11.717**, **26.343/26.645**. No general win: shared VM, imprecise arithmetic
matching, small samples. Flash-on F32 KV is copied to F16 for attention; direct
llama reference on/off quality 118/120 top1, mean abs 0.1163, NLL delta
+0.000222 TinyLlama; 114/114, 0.04862, +0.000739 Tiny-LLM. Different graph
and arithmetic too, not proven solely casts. Small smoke. Zen 3, MoE, GPU FA2
and representative corpus remain unproven.

## RUN-025 — Q5 attention + paired noise controls and stale reference fix

`docs/SHERLOCK_RUN25_Q5_NOISE.md` contains full data, methodology, reruns and
limitations. New opt-in expanded Q5_0 V/O rows8 integer path preserves generic
AVX2 reduction order; Q5_1 remains generic, FP32 remains default. TinyLlama
extra **881,280 bytes**, setup **1.85 ms**; Tiny-LLM **39,168 bytes**,
**0.087 ms**. Real Q5 O matrix old/new n=1 **0.03986/0.00362 ms**, n=32
**0.37646/0.14869**, exact. 30-pair model comparison 2t partial-ggml,
TinyLlama old/new prefill **9.609/9.976 ms**, decode **21.268/20.075 ms**;
median paired decode delta **−1.482 ms**, MAD **1.486**, 23/30 faster. Prior
30 pairs delta **−0.960**, MAD 1.683, 21/30. Tiny-LLM no reliable decode
benefit and final prefill packed was slower: keep packing opt-in, not general.

Improve comparison with 2 warmups, 40 alternating pairs, raw samples, paired
median/MAD, order-specific medians, order-balanced estimate and deterministic
IID bootstrap (independence assumption doubtful on shared VM). Final engine /
pinned llama.cpp native medians ms: TinyLlama CPU Flash on **10.675/6.196**
prefill, **23.277/29.799** decode; off **9.661/12.115**, **20.440/25.379**.
Tiny-LLM Q5 packed OFF on **2.625/1.201**, **6.316/9.053**; off **2.349/
1.372**, **5.944/7.792**. 40-pair win counts, order effects and another block
in report; large variability, partial activation mismatch, no general victory.

CMake bug: cached find_library absolute paths did not follow changed
GGML_REF_LIBDIR. Unset and re-find cache entries, verified native→generic→
native configure and native ldd. Interim generic quality results rejected;
final native two-model both Flash quality smoke remains TinyLlama 116/120 and
Tiny-LLM 112/114 top1 partial-ggml vs ref; optimized Q5/FFN/QKV/scale cache
vs integer-head-only exact on this small sample. **13/13 CTests**, Q5 random
row/token tails, 1–4 thread two-model prefix/decode exact toggle, ASan/UBSan
both models, SIMD-disabled tensor passed. Not Zen 3, MoE or GPU FA2.

## RUN-026 — scalar reference and architecture gates
See `docs/SHERLOCK_RUN26_REFERENCE_GATES.md` and `docs/evidence/run26/`. Scalar intermediate/logit parity passes four dense-model combinations across 23 cases, optimized default path also passes the tested cases; negative perturbation fails. Default FP32 activations confirmed. Audit finds F32 prefill repeated GEMV, Q8_0/Q6_K fallback, and no continuous-batched decode or MoE. Corrected llama.cpp context-rounding mismatch with strict matched-capacity mode and reran reference benchmarks. Engine is generally slower; 4096 unsupported by available models. Architecture gate remains open: no optimization claim and no completed continuous batching/MoE.

## RUN-027 — HIGH — FP32 gates and prefill/decode
See `docs/SHERLOCK_RUN27_FP32_GATES.md` for measurement context and evidence. All-token prefill stages, per-position sequential logits, actual KV vs sequential, and full matrix dequantization checks added. Optimized fused and scalar two-model checks pass. FP32 AVX2 four-token GEMM and single-vector GEMV materially reduced F32 TinyLlama baseline; matched Flash-on 32/16 engine/reference 11.874/7.383 ms prefill and 55.631/61.241 decode, noisy VM. Q8_0/Q6_K dequant-once 4-token prototype passed tests but regressed Tiny-LLM prefill ~2.6 to ~4.8 ms and stays compile-time experimental, off by default. Continuous batching, MoE, representative quality and 4096 remain unresolved.

## RUN-028 — HIGH — scratch, pool dispatch and structured cleanup
`docs/SHERLOCK_RUN28_INFRASTRUCTURE.md` has details and raw evidence. Per-instance scratch reuse and lazily cached RoPE added, typed metadata replaces numeric string round-trip in loaders, CPU probe unified, packed-head conversion/reduction implementations consolidated, and a previously regressing model rows2 flag removed. Optional bounded spinning reduced two-thread no-op dispatch median 53.17→2.50 µs but end-to-end effect is noisy and it remains opt-in. Q4_K 2-row exact-order prototype passed randomized and real-weight parity but regressed isolated down GEMV 0.0353→0.0406 ms, so not integrated. Synthetic 4096 boundary test passes; no real 4096 validation. 783-position technical-corpus quality smoke completed. Normal/scalar CTest 13/13, ASan/UBSan and TSan stress pass after fixing a new stress-test out-of-bounds issue. Continuous batching and MoE remain absent; Tiny-Moe Drive transfer failed. No general llama.cpp victory.

## RUN-029 — HIGH — Tiny-MoE acquisition and weight baseline

- Download succeeded, Drive MD5 matched; 90,008,224-byte file reports 2 experts, 12 layers and context 2048. See `docs/SHERLOCK_RUN29_MOE_WEIGHTS.md`.
- Extended the ggml weight gate to 3-D expert planes and Q6_K/F32. 98 tensors (36 expert tensors, 72 planes), sampled three rows per plane and corresponding FP32 GEMV passed. This is not routing or end-to-end MoE parity.
- Normal reference-linked CTest 13/13. Continuous batching, MoE inference, kernel acceleration, comprehensive flag pruning and trained 4096 validation remain open. A 144,811,552-byte candidate download exceeded the connector's 100 MiB per-file transfer limit; its suitability is unknown.

## RUN-030 — HIGH — restricted exact two-expert Llama MoE

- Implemented two experts with both selected, FP32 softmax routing, independent expert FFNs, row-batched prefill, reusable scratch, and rejection of unsupported variants. General top-k/architectures and continuous batching are still open.
- 147,867,648 independent F32-oracle matrix values checked; scalar 23-case all-position intermediate gate max 0.000152588, optimized max 0.00004673, 18,027,776 observed values each, no tolerance failures. Unit CTest 13/13, ASan/UBSan tensor and synthetic MoE model fixtures passed.
- Final Tiny-MoE 32/16 context256 2-thread engine/llama median prefill 334.705/77.780 ms Flash on, 326.840/89.776 off; decode 437.285/146.359 on, 425.085/109.503 off; arithmetic differs. Expert FFN dominates trace. Details and sample caveats in `docs/SHERLOCK_RUN30_MOE_FORWARD.md`.
- Deleted the measured-regressing off-by-default Q8_0/Q6_K dequant GEMM experiment and reject stale enabled flag. This is not comprehensive pruning or a faster Q8_0/Q6_K kernel.
- Downloaded Falcon-H1 GGUF with declared long context, unsupported by engine. Separate llama.cpp-only 4048+32+16 reference probes completed Flash on/off; not engine correctness or trained-model quality validation.

## RUN-031 — HIGH — continuous decode and Llama top-k

- Added caller-scheduled multi-sequence layer-major batch execution with shared weights, independently allocated KV, lifecycle/rollback and all-sequence logits. Not a serving scheduler, paged KV or multi-token-per-sequence chunked prefill. `docs/SHERLOCK_RUN31_CONTINUOUS.md` records API, memory costs and limitations.
- Pinned llama.cpp F32-oracle multi-sequence checks cover 20 steps, up to 8 unequal-length sequences and membership changes. Max logit abs: Tiny-LLM 0.0000143, Tiny-MoE 0.0000482, modified top-1 0.0000191, modified 3-expert/top-2 0.0000415; no failures. Synthetic KV/rollback tests pass; 13/13 CTest, scalar and ASan/UBSan tensor/model pass. The 3-expert test duplicates one expert; not trained-model validation.
- Generalized restricted Llama softmax top-k routing; no claim for arbitrary MoE architectures/metadata. Scalar 3-expert oracle gate 23 cases max abs 0.000152588, optimized 0.0000457764; 204,499,968 independent dequantized matrix values checked.
- Added vector Q8_0/Q6_K FP32-activation GEMM4. Actual Tiny-LLM paired 4-token microbenchmark GEMV/GEMM4: Q8_0 2.954/1.675 ms, Q6_K 0.1534/0.0510 ms. Full model and Flash on/off samples in RUN-031; engine generally remains slower than llama.cpp, arithmetic differs.
- Removed regressing Matrix rows2 opt-in (typed conversion API replaces ambiguous bool); retained isolated research kernel. This and RUN-030's deletion are not comprehensive flag pruning. Trained 4096 engine validation and physical Zen 3 remain open.

## RUN-032 — four-stream Q8 output-head bottleneck

See `docs/SHERLOCK_RUN32_BATCH_HEAD.md` and `docs/evidence/run32/`. Row-parallel Q8 GEMM4 fixes worker underutilization; optional existing packed-head layout now supports FP32-activation GEMM4. Alternating paired medians (4×32 tokens, two threads): Flash on default 41.928 ms, packed 34.004 ms, llama 36.407 ms across six outer runs; Flash off 47.442 / 35.820 / 38.617 ms across four. A separate Flash-off 12-round measurement favored llama 30.187 vs packed 33.164 ms; shared VM drift and arithmetic differences prevent a consistent superiority claim. Extra packed memory 6,528,000 bytes and setup 4.6–7.0 ms excluded. F32 independent oracle, 1–4 thread packed/unpacked, scalar, ASan/UBSan and TSan passed; see report for exact coverage and limitations.

## RUN-033 — flag audit and continuous FFN scheduling

See `docs/SHERLOCK_RUN33_FLAG_AUDIT.md` and `docs/evidence/run33/`. Removed the model-level IQ4 rows2 and decode-F16C switches plus failed unused rows2 prototypes, tests and benchmarks. Remaining switches are inventoried, but comprehensive pruning is not finished. Four-sequence, two-thread FP32 dense continuous decode now runs independent gate/up projections together; 12 paired outer runs median 43.290 to 35.379 ms, paired median delta −6.431 ms, 9/12 wins on a noisy shared VM. 10–15 ms for the whole 128-token workload not met. Flash on/off reference comparisons differ in arithmetic. F32 oracle, scalar, ASan/UBSan and TSan passed in the tested configurations.

## RUN-034 — systematic switch audit and lazy KV backing

See `docs/SHERLOCK_RUN34_PRUNING_KV.md` and `docs/evidence/run34/`. Audited public model/tensor/quant/threadpool controls, build options and named benchmark flags; removed model/pool spin, packed-head conversion override, stale CLI switches and associated code, retained the other inventoried controls for documented semantic, diagnostic, compatibility or workload-specific reasons. IQ4 QKV packing showed a 23.397→21.656 ms partial-ggml TinyLlama decode16 median in a fresh noisy 12-pair test, so it was retained. Independent MFlashKV-inspired on-demand contiguous KV growth cut 128-sequence admission median 10.873→0.0145 ms and process peak RSS at admission 39,390→14,466 KiB, but shifts allocation to decode and is not GPU/NVMe offload. Steady 4×32 decode showed no reliable speedup and remains ~29–30 ms, not the 10–15 ms target. Dense/MoE F32 oracle, scalar, ASan/UBSan and TSan passed. Proton, FEX and vramshare provide compatibility, translation, or multi-GPU ideas but no demonstrated transfer to this CPU workload; no code imported, drivers modified or SSD taken over.
