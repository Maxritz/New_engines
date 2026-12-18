# RUN-058: review of supplied Zen3 sampler

## Decision

The supplied degree-9 AVX2/FMA exponential and inverse-CDF idea can reduce part of a large-vocabulary **rejection** calculation, but it is an approximation and does not accelerate model forwards. The production speculative schedulers remain unchanged and continue to use the existing FP64-based sampler. This run adds an explicitly opt-in research API, `engine/experimental_speculative.h`, not called by those schedulers. It uses actual double-precision proposal probabilities (not a float-cast replacement), the normal target logit validation, FP64 target normalizer and exact-path acceptance test; only rejection residual exponentials use the vector approximation. It preserves FP64 sequential residual accumulation and inverse-CDF scanning. No approximate activations, KV or weight changes are made.

On a rejection the API returns the token, residual mass, and a flag indicating whether approximate residual weights were used. Small estimated residuals (<= 0.001), unavailable AVX2/FMA, and small vectors use the scalar FP64 path; a computed zero is also retried scalarly. This threshold is an engineering heuristic, not an error bound: estimation itself is approximate, and approximation and accumulation can change a selected token. The polynomial clamps very negative FP32 deltas at -87; it does not reproduce the FP64 exponential for extreme tails. The function requires finite logits, normalized proposal probabilities matching the distribution actually used to sample the draft token, and independent uniforms. It does not support masks expressed as infinite logits. Do not use it when exact target-distribution sampling is required. No production flag silently selects it.

## What was reviewed

All eight relevant supplied source/report files matched the accompanying SHA-256 entries after accounting for the upload's flattened filenames. The supplied `zen3_residual_sampler_bench.cpp` includes an absolute path to an unsupplied source, and the supplied model probe uses an API absent from this checkout; those programs are not directly reproducible here as written. The model probe also has its own FP32 residual implementation, so its result is not a direct validation of the submitted hybrid header. The report itself acknowledges that the hybrid is not bit-exact and that its target machine was not physical Zen 3. The local implementation is an adaptation, not a claim to reproduce its benchmark or validation.

## Local correctness and quality

On a shared 2-vCPU Intel Xeon KVM, GCC 12.2, synthetic inputs only:

* 28,000 small-vocabulary decisions (vocab 7–257) had zero same-uniform selected-token differences versus the existing sampler, with 14,556 approximate rejected decisions. Acceptance decisions matched in this sample; this is not a proof of equivalence. Invalid inputs, uniform boundaries, extreme logits and near-zero residual fallback were checked.
* Reconstructed every inverse-CDF boundary via 40-step bisection for vocab 33 and 257 with uniform and near-target draft distributions. Maximum observed total-variation distance was **1.59e-8** under the final fallback; this is for these four synthetic distributions only.
* At vocab 151,936, 500 fixed-seed forced-rejection draws each with uniform and one-hot proposals had zero same-uniform token differences; approximate residual-mass relative errors were 3.54e-8 and 3.71e-8. The near-target case had an exact residual mass of 0.000960943 and used the scalar fallback: zero differences in 500 draws (`large-quality-final.txt`).
* Importantly, before increasing the supplied 0.0001 cutoff, our adaptation produced **3 differences in 500 near-target draws** at that same residual mass (`large-quality-threshold-1e-4.txt`). Increasing the cutoff to 0.001 avoids that particular case but does not establish correctness outside it, nor a universal TV bound. Same-uniform mismatches are not themselves total variation distance.

Release CTest **16/16**, forced-scalar sampler tests **2/2**, and selected ASan/UBSan sampler test **1/1**. No model file was available in this workspace, so there is no real-logit, model-quality or end-to-end speculative-generation validation for this API. Previous real-model results do not validate this new approximate sampler. Raw evidence is in `evidence/run58/`.

## Local performance

`experimental_speculative_bench` measures complete decision calls, including input validation and the exact target softmax normalizer, rather than the supplied report's precomputed-normalizer primitive. Nine alternating rounds after warmup, 12 calls per round, single calling thread; median ms/call:

| vocabulary | case | existing sampler | experimental |
|---:|---|---:|---:|
| 32,000 | accept | 0.258 | 0.268 |
| 32,000 | forced reject | 0.398 | 0.405 |
| 32,000 | near-target reject, scalar fallback | 0.399 | 0.525 |
| 151,936 | accept | 0.982 | 1.175 |
| 151,936 | forced reject | 1.893 | 1.741 |
| 151,936 | near-target reject, scalar fallback | 1.944 | 2.614 |

The one 151,936-token forced-rejection median is about 8% lower; the 32K case does not improve and acceptance and fallback are slower. Samples overlap and shared-host variation is substantial. All 100 fixed replacement-uniform grid outputs matched in these particular benchmark distributions; this does not establish distribution equivalence. These timings include neither model inference nor full speculative drafting, and do not establish an end-to-end speedup, physical Zen 3 speed, or progress toward the four-stream 50 ms target. Acceptance rate and fallback frequency determine overall impact; the extra normalization and fallback work can outweigh the rejection saving. Raw samples: `sampler-bench-final.txt`.

## Reproduce

Configure a Release build and run `experimental_speculative_test`, `experimental_speculative_quality`, and `experimental_speculative_bench`. `ENGINE_FORCE_SCALAR=ON` tests the non-SIMD fallback. SIMD code is compiled in an isolated target-attributed function and selected only when the runtime CPU probe reports AVX2 and FMA; no `-march=znver3` is imposed globally. For any proposal to use this in inference, first measure real target/draft workloads and end-to-end latency, quantify sequence-level quality and tail-sensitive distribution differences, test the actual target CPU, and obtain an explicit decision to accept the approximation.
