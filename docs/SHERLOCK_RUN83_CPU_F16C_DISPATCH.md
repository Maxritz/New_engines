# RUN-083: CPU half-scale dispatch optimization

The RUN-082 comparison exposed a large gap on a TinyLlama GGUF. A trace of a separate 32-token prefill + 16-token decode workload identified Q5_1 attention V and Q5_0 attention output projection among the decode bottlenecks. Eight-token prefill projections were also using software half-to-float conversion even on F16C CPUs. These are implementation choices, not inherent limits of the model.

`Matrix` now automatically uses the existing hardware-F16C FP32-activation Q5_0/Q5_1 GEMV path and the existing eight-token IQ4_NL/Q4_K/Q5_0/Q5_1 GEMM paths on supported CPUs. Unsupported CPUs retain the previous AVX2 or scalar fallback. Four-token dispatch was already hardware-enabled. This changes dispatch, not the quantized weights or activation policy. It is not a universal speedup claim, and not a new model, approximation, or speculative decoder.

## Measurement

Same 14,028,384-byte Drive TinyLlama model and pinned llama.cpp build/config as RUN-082; model/binary hashes `evidence/run83/input-and-binaries.sha256`. Shared 2-vCPU KVM x86 host, two threads, F32 KV, reference flash off, 128 forced prefix IDs and 32 forced decode IDs, context 256, two warmups and eight timed rounds per process. Alternating process order baseline/optimized/optimized/baseline; within each process the engines alternate. Individual samples and reference numbers are in `evidence/run83/final-{A1,B1,B2,A2}.txt`. A = unchanged engine executable, B = optimized. Engine measurements below are **per-process medians** in execution order:

| Phase | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| Prefill ms | 216.441 | 42.543 | 39.052 | 225.436 |
| Decode ms | 228.206 | 69.373 | 61.524 | 241.820 |

In these runs, a midpoint comparison of process medians is about 5.4x faster prefill and 3.6x faster decode than the prior code. Optimized-process llama.cpp medians were 31.340/28.825 ms prefill and 40.733/37.722 ms decode; the optimized engine was still slower. The reference uses different activation arithmetic on quantized tensors. This small model, synthetic forced token IDs, virtual host and noisy timing cannot establish target-hardware results, service throughput or gains on other architectures/model formats. A separate exploration of enabling F16C for all single-token formats showed overlapping results and was not adopted.

A real-weight eight-token kernel probe also found materially lower medians for F16C with zero difference on its tested values (`prefill-f16c-kernels.txt`). The trace instrumentation is invasive; trace durations are not additive and were not used as benchmark numbers (`trace.txt`, `trace-after.txt`).

## Correctness

For the real model's 128-token prefill and 32 forced subsequent tokens, separately built original and optimized engine binaries produced byte-identical FP32 logits at all 33 positions (1,056,000 values, SHA-256 `c1d2c3f8ca0cb7617a8732cf7c9ec46e298e29184ecbb20541b0c6a6677fb491` for each raw dump). This is limited to that workload/host. The unchanged external-reference comparison still showed max absolute error 0.63539 and 2 argmax mismatches out of 33; the optimization does **not** resolve llama.cpp parity or prove universal equality.

Tensor tests additionally cover automatically dispatched Q5_0/Q5_1/IQ4_NL/Q4_K batches, signed/zero/subnormal/normal half scales, row slices and scalar fallback. Release CTest passed 22/22; selected forced scalar and ASan/UBSan tests passed 4/4 each (leak detection disabled). Raw results are in `evidence/run83/`. Test on other processors and model weights, and use an independent FP32 reference for broader numerical validation before generalizing.
