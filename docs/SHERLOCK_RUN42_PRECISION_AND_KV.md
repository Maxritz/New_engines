# RUN-042: Exact optimization trial, end-to-end INT8, and KV evaluation

## Scope and outcome

The 4-stream × 32-tick all-logits FP32-activation/FP32-KV benchmark remains the exact target. RUN-040's direct packed-head output remains in the working tree. This run tried an additional exact head + FFN change but did **not** establish an improvement and did not retain it. It did retain an optimization to the separately opted-in approximate activation path. Neither path reached 10 ms. No top-k-only API was added, per request.

Environment: shared Intel Xeon 2-vCPU VM, Release, two threads, Tiny-LLM Q4_K_M fixture SHA-256 `9db93f52244f962b30bca9ca685c9aa3d388dfa6645d15eed3144fa5aa61b4af`. Measurements are noisy, not physical Zen 3 or controlled dedicated hardware.

## Exact head and FFN trial

The trial directly stored complete eight-row head vectors instead of the temporary/scalar scatter and rewrote the scalar SiLU negative branch to explicitly reuse its exponential. Neither change deliberately approximated arithmetic. Eight alternating process pairs on the original deterministic 4×32 workload: median of process medians **28.344 → 29.360 ms**, median paired difference **+0.385 ms**, candidate faster 4/8. [Samples](evidence/run42/exact-pairs.txt). This does not demonstrate a win, so **both experimental changes were removed**. Results do not establish whether either component independently helps. Further exact head layout, FFN and residual optimization is still needed; no exact sub-10-ms result is claimed.

## Approximate activation scheduling and end-to-end results

Existing, opt-in `set_ggml_q8_activations(true)` quantizes activations for supported matrix formats; unsupported formats use FP32 and KV remains FP32. It is not an all-INT8 model. For four-token batches with two workers, supported large Q8 projections now divide the four inputs between workers, and dense gate/up projections run independently on the two workers. Unsupported FFN formats preserve the preexisting per-token FP32 fallback. Worker threads do not write the trace. These changes affect the existing approximate modes and do not enable one by default.

Six alternating-order process pairs compare the old and new scheduling on the same public-text 4×32 workload, with integer packed head enabled, including per-decode activation packing and full logits but excluding model loading and one-time weight preparation. Median of process medians: approximate **109.882 → 82.492 ms**, median paired difference **−28.956 ms**, 6/6 candidate wins. Within the candidate process runs, the packed FP32-activation reference median was **24.893 ms**. These are paired within the process and show the approximate mode is still much slower on this CPU/fixture, not a deployable speedup over FP32. [Raw pairs](evidence/run42/int8-schedule-pairs.txt). Process order alternates; two independently prepared model objects reside in one process, so this is not a cold-start or production-serving benchmark.

Before the scheduling change, three processes per mode gave approximate process medians around 962–984 ms for unprepared Q8 head, 106–109 ms for prepared integer head, and 164–180 ms with Q8 body/FP32 head; corresponding FP32 process medians were about 24–31 ms. See `evidence/run42/precision-*.txt`. Different modes have different dispatch and preparation, so do not infer a precise isolated kernel cost. Candidate integer head uses **6,528,000 extra logical bytes** on this model; measured preparation in the paired runs is reported per process, typically ~7–8 ms. Reference packed FP32 head costs the same logical bytes (~5–7 ms in those processes). In the no-head mode the candidate may reuse the already-live shared FP32 prepared head; its observed preparation is not independent cold preparation. The original quantized GGUF weights remain resident. Activation packing occurs in each timed decode, not in the preparation figure.

### Teacher-forced text comparison

`bench/continuous_precision_bench.cpp` uses four disjoint 1,024-byte windows near the end of the public [Tiny Shakespeare text](https://github.com/karpathy/char-rnn/tree/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare), tokenized by the fixture's tokenizer. File SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`. The first 128 tokens in each window are evaluated against the next token, with identical teacher-forced histories, 512 predictions and 16,384,000 logits. This text was not used to tune these changes, but **model-training overlap is unknown**, so it is not a proven held-out training corpus. Four short windows and this small model are not a general quality assessment.

| Mode | Top-1 agreement | Ordered top-5 identical | Top-5 set overlap | Max logit error | Text PPL vs FP32 |
|---|---:|---:|---:|---:|---:|
| ggml Q8 + integer packed head | 494/512 | 385/512 | 2512/2560 | 0.364503 | 215.894 vs 215.930 |
| ggml Q8, FP32 head | 497/512 | 413/512 | 2525/2560 | 0.358139 | 215.983 vs 215.930 |

PPL is exponentiated mean next-token NLL on this short sample, not a claim of improved quality; it is sensitive to tiny differences and tokenization. The Q8 packed result's max/RMS logit errors are 0.364503/0.050229. No free-running generation quality or large held-out corpus was assessed. `evidence/run42/quality-128-*.txt` includes the unpacked Q8 mode as well. In the 32-tick scheduling comparison, **all 4,096,000 logits were bit-identical before/after scheduling** for each of Q8, Q8 + integer head, and Q8 with FP32 head. This does not mean Q8 equals FP32.

## KV compression: actual model states, offline attention

`bench/kv_planar_probe.cpp` captures a 1,024-token text stream from this model, layer 0, first query/KV head, head dimension 96, with FP32 model state. For positions 256, 512 and 1,024 it reconstructs the captured K and V and computes attention for the captured query. Baselines: FP16 roundtrip and symmetric per-32-value Q8 with FP32 scales. Comparator: an **independent PlanarQuant-inspired 4-bit MSE stage**, with seeded 2D rotations, per-vector FP32 norms, Gaussian Lloyd-Max centroids and inverse rotation. It is not the upstream implementation, a QJL-corrected estimator, an engine cache, or a packed/fused kernel. The exact random generator/codebook and quantization implementation differ from the upstream project. Reference: [project at pinned commit](https://github.com/scrya-com/rotorquant/tree/fcd76768650659cad2f40a45a330612a7af8f928), particularly `turboquant/planarquant.py` and `turboquant/lloyd_max.py`. No upstream speed claim is being reproduced.

| Context | Representation | Attention cosine | Attention RMS error | Same largest-score key? | Theoretical K+V payload bytes |
|---:|---|---:|---:|---|---:|
| 1024 | FP32 | 1 (reference) | 0 | reference | 786,432 |
| 1024 | FP16 | ~1.000000 | 0.00000886 | yes | 393,216 |
| 1024 | Q8 block-32 | 0.999990 | 0.000257 | yes | 221,184 |
| 1024 | Planar-inspired 4-bit | 0.995357 | 0.005927 | **no** | 106,496 |

[All three context results](evidence/run42/kv-planar.txt). Estimates assume packed 4-bit indices plus one FP32 norm per vector, or Q8 bytes plus one FP32 scale per 32 values; they **exclude** shared codebooks/rotations, alignment, allocator and temporary buffers. The probe actually reconstructs FP32 arrays; it does not implement or time a compressed cache. These are just **three queries from one head/layer**: no distribution, perplexity, retrieval suite, free-running generation or end-to-end speed is established. The model's declared training context is **1,024**, so a trained 4K/8K test requires a suitable fixture. A production evaluation must test fused attention and end-to-end prefill/decode, both K and V, setup, RSS, quality, and real long-context models; no default cache precision was changed.

## Correctness and hardware limitations

Release CTest 11/11, forced-scalar tensor/model 2/2, ASan+UBSan tensor/model 2/2 plus real packed comparator (leak detection disabled), TSan model test and real-model Q8-packed benchmark passed. See `evidence/run42/`. The real Q8 scheduling cross-build parity above covers one fixture and short inputs, not every quantized format, rounding corner case, or CPU. Synthetic model tests check traced two-worker approximate policies and FP32 unsupported-format fallback versus one worker. Independent oracle and long-context precision validation remain open.

This CPU exposes F16C conversion but not native AVX-512 FP16 arithmetic; no appropriate native FP16 arithmetic hardware is available, so **native-FP16 speed was not measured**. FP16 in the KV probe is only a storage roundtrip. Neither the KV probe nor the INT8 comparison supports a <10-ms claim.

## Reproduction

Build `continuous_precision_bench` and `kv_planar_probe` using the normal Release CMake build. Obtain the pinned public text at the commit and verify its SHA-256 above. Run:

```
continuous_precision_bench MODEL.gguf input.txt q8-packed
continuous_precision_bench MODEL.gguf input.txt q8-no-head
kv_planar_probe MODEL.gguf input.txt
```

The precision benchmark's optional fourth argument after mode writes candidate logits as raw floats. It reports quality over 4×128 positions and times 4×32 positions in alternating FP32/approximate rounds. Model load and prepared-weight setup are excluded from decode timings, printed separately, and the candidate's default policy remains unchanged.
