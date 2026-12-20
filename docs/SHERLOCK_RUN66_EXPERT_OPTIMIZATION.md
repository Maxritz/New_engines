# RUN-066: four-token Q4_K expert projection

## Change

RUN-065 found that four-token expert invocations accounted for 67.4% of routed slots in the fixed Qwen workload. In the AVX2/FMA/F16C Q4_K four-token kernel, adjacent 32-weight groups use the low and high nibbles of the same 32 packed bytes. The kernel now loads each 16-byte half once per pair of groups and extracts both nibbles from those loaded bytes. Group traversal, per-token FP32 multiply/FMA order, reductions, original quantized weights and FP32 activations are unchanged. This applies to the existing four-token Q4_K F16C kernel, not Q4_K GEMV, eight-token or other quantization paths. Non-F16C, scalar and other-format paths are unchanged. The model workload exercises this kernel outside experts too, so the end-to-end change cannot be attributed solely to expert projections.

## End-to-end trial

Qwen3 0.6B MoE Q4_K_M SHA-256 `4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`; four streams × four ticks, two threads, FP32 activations/KV, all logits, same deterministic inputs as RUN-063, no tracing. Per-process one warmup plus seven measured rounds; load, reset and hashing outside the timed interval. Shared two-vCPU Intel Xeon KVM, not target Zen 3. The first trial ordered baseline/candidate/candidate/baseline, and the repeat reversed the order. Each result is the median of one process's seven samples (ms):

| Trial | Baseline | Candidate | Candidate | Baseline |
|---|---:|---:|---:|---:|
| First, actual order B/C/C/B | 389.449 | 374.053 | 387.942 | 403.491 |
| Repeat, actual order C/B/B/C | 410.978 | 389.302 | 372.845 | 374.729 |

The median of four process medians is **396.470 ms baseline and 380.998 ms candidate**, about **3.9% lower** in this limited trial. Individual samples overlap substantially and host timing varies, so this is not a guarantee on other machines or workloads. Per-round samples and hashes are `evidence/run66/q4-trial.txt` and `q4-repeat.txt`. No same-session llama.cpp comparison was performed; this does not establish a win over it or achieve 50 ms.

A separate run dumped the full 16 × 151,936 output logits for the same fixed workload: `cmp` succeeded for 9,723,904 bytes, with SHA-256 `864fcdee451c48424bfbde8b60fb833b330ad8dc01f5f2d5ac3434df34f5665e` for both (`full-logit-sha256.txt`). This is one real workload, not a universal bitwise-correctness proof.

## Diagnostic microprofile

Added `expert_projection_profile`: reads real block-0 Qwen expert matrices, uses deterministic **synthetic** FP32 activations, and times 1–4-token projections individually, with either expert zero repeatedly or round-robin over expert weights. One warmup and six measured rounds, 160 calls per round, one caller thread. This is a projection microbenchmark: there is no router, worker pool, activation function, realistic activation trace or claim of cold DRAM. Rotating 32 experts is not a controlled cache flush. Raw measurements and checksums: `evidence/run66/projection-profile.txt`.

On this host, median gate/up calls were about **13.5–14.0 / 16.2–16.5 / 29.9–30.4 / 19.2–19.7 µs** for 1/2/3/4 tokens. Down calls were **13.1 / 25.7–26.6 / 40.0–40.9 / 31.9–32.2 µs**. These are single-process post-change microprofiles, not a paired kernel speedup. Three-token gate/up currently executes two-token plus single-token kernels, while down 1–3 currently executes separate GEMVs. This identifies shapes for the next experiment, but RUN-057 already rejected earlier exact-order two- and three-token candidates; another variant needs independent evidence rather than assuming padding or a fused tile is faster. Shape-specific microbench timing does not establish whole-model benefit.

## Rejected scheduling candidate

Also tried building a stable inverse slot-to-expert map once per layer to replace per-expert scans; it preserved routing/accumulation order. Baseline/candidate/candidate/baseline medians were **373.919 / 381.456 / 386.880 / 369.416 ms** in a separate noisy trial (`slot-trial.txt`), so the candidate was reverted. Its synthetic model test passed and all timed-round full-logit FNV hashes matched; no byte dump was performed for that rejected candidate. Do not treat routing scans as the demonstrated bottleneck.

## Tests and limitations

Expanded randomized four-way Q4/IQ4 kernel comparison to include 96 output rows and 1,024-column Q4_K shapes; compared to the independent eight-token path, plus Q4 finite half-scale boundary values including signed zero and subnormal. Numeric equality in these unit tests does not distinguish signed-zero bit patterns. Release CTest **18/18**, forced-scalar tensor/model/quant **3/3**, ASan/UBSan model/quant **2/2** (leak detection disabled); logs in `evidence/run66/`. Trace and model tests exercise multithreading and rollback on synthetic fixtures. NaN/Inf half-scale behavior, all FP environments, all models and target hardware are not exhaustively proven.

The 50 ms goal, a fair same-session llama.cpp comparison, demonstrated complete-path speculative speedup, full multimodal/chat/tool integration, and comprehensive pruning remain open. No model approximation was introduced.
