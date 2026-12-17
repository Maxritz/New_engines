# CPU-first plan

## Source review and scope

`ARCHITECTURE-1.md` and `ARCHITECTURE-2.md` call for a correctness-first dense CPU engine, GGUF support, independent reference comparisons, and separate prefill/decode measurements. The suggestion files contain competing, sometimes contradictory GPU recommendations and speculative performance claims; these are proposals, not established requirements or measured results. The HIP guide and RDNA2/RDNA4 ISA documents are GPU references, not a basis for claiming CPU performance; revisit them when implementing device backends. The model folders contain GGUF files including tinyllama-15M-stories Q3_K_M, several Tiny-LLM K-quants, and larger dense/MoE models, some split into parts. No model weights are included in this repository. Verify a file's metadata and compatibility before selecting it; names alone do not establish architecture or tensor formats.

## Next milestones

1. Extend tensor extent validation to additional GGUF types and inspect the small dense files; identify architecture, tokenizer, tensor shapes and *all* tensor types. Reject malformed or unsupported data rather than silently guessing.
2. Choose one confirmed dense model and implement its tokenizer, scalar tensor operations, RoPE, causal attention, KV cache and greedy decode. Compare token IDs, intermediate values and logits with llama.cpp on fixed inputs, including chunked versus unchunked prefill and cache reset.
3. Implement the exact GGUF quantization formats actually present in the chosen model, with block-level tests against an independent implementation. Add optimized AVX2/FMA decode kernels, then threaded execution and prefill GEMM; preserve scalar fallbacks and test tails. Tune on the target Zen 3 rather than assuming this virtualized Intel host represents it.
4. Expand architecture and quant support, then MoE and GPU backends only after dense correctness and repeatable measurements.

## Fair performance gate

Pin the llama.cpp revision and record both build commands and flags, OS, CPU, memory configuration, thread count/affinity, exact model file and SHA-256, quantization, context, batch sizes and warmup. Use the **same** model, token counts, context, CPU-only settings and threads for both engines. Repeat runs, report individual samples and medians/variability, and distinguish prompt processing (tokens/s and TTFT) from generation (tokens/s and per-token latency); measure memory as well. Compare logits/greedy output before comparing speed. Record the baseline before and after tuning to expose drift. No llama.cpp comparison is possible until this engine actually runs the same model.

## Current verification

Known-layout validation and scalar Q4_0, Q8_0 and Q3_K GEMV have synthetic tests. The inspector was also run against 19 vocabulary-only GGUFs from llama.cpp revision `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`. These are not full model tests. The scalar Q3_K implementation targets a format used by some files in the supplied inventory; model names alone do not guarantee that every tensor uses it. Independent real-model tensor and logit parity are still required.

The current layer is a synthetic single-head integration fixture, not a model adapter. The next critical work is a model-compatible tokenizer, actual model-family semantics (especially RoPE layout and GQA), quantized tensor binding, end-to-end logits, and independent real-model parity. Raw tensor loading requires an immutable file and currently re-inspects on every read.

Typed string, float32 and int32 metadata arrays now load under caller limits; the 32,000-token llama.cpp Llama SPM vocabulary file was used as a metadata smoke test. `Matrix` binds a limited set of GGUF tensor formats to scalar GEMV and row extraction; it has only synthetic weight tests so far. These components still need real-model weight and logit comparisons.

A restricted Llama SPM tokenizer now has synthetic tests and was compared with llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3` on 18 plain-text/BOS cases using its vocabulary-only fixture. This is not comprehensive tokenizer parity; special tokens, chat templates, normalization variants and real model-specific behavior remain to be addressed.

Q4_K, Q5_K and Q6_K row extraction and scalar GEMV now join Q3_K/Q4_0/Q8_0. An optional independent ggml harness compares 200 randomized blocks per format, including row values and matrix-vector results. These are kernel correctness tests, not evidence of end-to-end model parity or speed.

## First SIMD experiment

`quant_bench` measured on the sandbox's virtualized Intel Xeon @ 2.60 GHz, GCC 12.2, Release build, single thread, 4096 × 4096 synthetic weights, 7 alternating rounds × 5 iterations (warm cache). Median scalar → AVX2/FMA: Q4_0 20.38 → 2.16 ms; Q8_0 20.51 → 1.97 ms. These are within-engine kernel measurements on this host, not Zen 3, not llama.cpp comparisons, and not token-generation performance. SIMD changes accumulation order; results are checked with tolerances against scalar and ggml. Run `quant_bench` locally to collect the individual samples on the actual target hardware.

## First real model

The Drive model `tinyllama-15M-stories-Q3_K_M.gguf` (SHA-256 `58e4a0c44851897f4007f9c9018822348f7d74851790fa0ea1370ed82c36e003`) is a six-layer Llama architecture with width 288, six attention heads and 256-token training context. Its tensors actually use IQ4_NL, Q5_0, Q5_1, Q4_K, Q8_0 and F32. IQ4_NL and Q5 formats have been added. Against ggml at `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, three selected rows and GEMV per matrix passed for all 43 matrices, and 18 plain-text tokenizer cases matched. This does not establish full-model correctness or speed. Next is the actual model forward, KV cache, greedy generation and logit parity.

## First end-to-end CPU baseline (prototype)

On the Drive TinyLlama file identified above, the restricted model forward now consumes token IDs and produces logits with an FP32 KV cache. Against llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, five fixed positions matched greedy argmax. On the original quantized file, maximum absolute logit differences ranged from 0.36 to 0.61 (far from strict parity). On a generated F32 dequantized copy, the maxima ranged from 0.00059 to 0.0050. Different activation quantization and execution paths can contribute to the quantized discrepancy; its full cause and quality impact remain to be investigated.

A preliminary matched-input CPU baseline on the virtualized Intel Xeon @ 2.60 GHz used one thread, FP32 KV, context 64, 32 fixed prefill tokens followed by 16 forced decode tokens, one warmup and four alternating measurements. New engine: prefill median 488.4 ms (65.5 token/s), decode median 246.7 ms for 16 tokens (64.9 token/s). llama.cpp: prefill median 11.26 ms (2841 token/s), decode median 40.77 ms for 16 tokens (392.4 token/s). llama.cpp was built with `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`; new engine with GCC 12.2 `-O3`. Both run on the same host and model, but this is not yet a conclusive tuned Zen 3 comparison: llama.cpp batches prefill and computes the requested output logits, whereas the initial prototype processed tokens serially and computed the vocabulary head every time. Decode uses scalar IQ4_NL/Q5/Q4_K weight kernels. No tokenization/sampling, model load or rendering is timed. The large gap is the baseline to close, not a performance claim.

Priority: (1) investigate quantized logit error and add broader prompt/logit/greedy tests; (2) avoid intermediate prefill logits and implement real batched GEMM/prefill attention; (3) accelerate IQ4_NL, Q5 and Q4_K decode for Zen 3; (4) add threading and repeat on actual target hardware, reporting prefill and decode separately.

After that baseline, skipping intermediate prefill vocabulary projections reduced the prototype median to 433.3 ms for 32 tokens (73.9 token/s), with llama.cpp at 10.78 ms in the subsequent run. Decode remained 245.9 ms for 16 tokens versus 43.72 ms. The runs are separate and subject to host noise; prefill remains sequential and far behind, and the KV/logit accuracy limitations above still apply.

### IQ4_NL and Q4_K SIMD

Added runtime-dispatched AVX2/FMA kernels with scalar fallbacks. On the same virtualized Intel host and single-thread 4096 × 4096 synthetic matrix benchmark, IQ4_NL median scalar → AVX2 was 30.06 → 2.23 ms and Q4_K 67.42 → 2.77 ms. Randomized tests, sanitizers, and selected rows/GEMV for all 43 real model matrices passed against ggml. On the same 32-token prefill / 16-token decode protocol, the new model path measured 111.4 ms prefill and 77.9 ms decode; the contemporaneous llama.cpp samples measured 10.0 ms and 30.2 ms respectively. These timings are from separate runs and can drift; the new prefill is still sequential. Quantized logit differences remain at up to 0.61 on the five-token check, so this is not a claim of strict parity or production quality.


## Current status after tiled attention / Q5 prefill experiment

The sections above describe historical baselines, not current backend status. The current engine supports paired Q5_0/Q5_1, IQ4_NL and Q4_K prefill projections. It also has opt-in CPU tiled causal online-softmax attention (`PrefillAttention::TiledOnline`); this is not a GPU FlashAttention-2 implementation. The default remains strided attention because the CPU-only microbenchmark did not show an improvement. The design follows the architecture documents' ordering: correct scalar/reference behavior first, tiled online softmax next, architecture-specific GPU kernels and scheduling later. HIP/Vulkan/FA2 GPU backends, MoE, batching across requests and a server are still unimplemented; the GPU ISA guides do not establish performance on this host.

The latest 32-prefill/16-decode, one-thread, fixed-token comparison on a noisy virtualized Xeon measured new strided prefill 22.03 ms and decode 45.78 ms; llama.cpp auto-Flash prefill 11.04 ms and decode 45.98 ms. Individual samples varied substantially, and the engines use different activation/attention arithmetic. This is not a general decode win and prefill remains behind. A separate tiled run is recorded in the Sherlock log. More representative model sizes, prompt lengths, context lengths, actual Zen 3 hardware and matched-precision quality/performance evaluation are still required.


## Four-token GEMM and persistent workers

The current CPU path adds four-token quantized/FP32-activation GEMM for IQ4_NL, Q4_K, Q5_0 and Q5_1, and a persistent opt-in model thread pool. Fused gate/up scheduling remains opt-in; it is not a single fused GEMM. Isolated alternating real-weight benchmarks and native-optimized llama.cpp comparisons are in `.opencode/sherlock-analysis.md`. The latest best two-thread sample set is still above the 4 ms prefill target, and the reference was faster in the measured native two-thread run. No actual Zen 3 system was available. Expanded-F32 head weights were slower in the tested microbenchmark; the production FP32-activation path remains available and default. A four-prompt exploratory quantized-activation greedy probe is not a substitute for quality evaluation.


## Eight-token register tiles

IQ4_NL, Q4_K, Q5_0 and Q5_1 now also have eight-token AVX2/FMA GEMM tiles with four/two/one-token tails and scalar fallback. Real-weight kernel comparisons show further improvements for the tested shapes; two-thread end-to-end timing remains noisy and the 4 ms prefill target is not met. An experiment parallelizing small decode projections increased wall time and was reverted. See RUN-006 in the Sherlock log for actual samples and validation. No claim is made about actual Zen 3 scaling or wider model support.

### Q8 activation experiment (RUN-007)

Opt-in block-Q8 IQ4_NL/Q4_K integer GEMM and shared Q/K/V and gate/up packing
are implemented, but the default remains FP32 activation. Two real-weight
32-token microbenchmarks show the prepacked Q8 kernel is more than twice as slow
as GEMM8 FP32 on the available virtual Intel CPU. AVX2 packing improved markedly,
but does not fix the GEMM regression. At RUN-007 it did not cover Q5 or the Q8_0 vocabulary head; RUN-008 extends
format coverage. Representative-corpus perplexity and target Zen 3 remain untested. Integer
matrix tiles with less per-block horizontal reduction, broader format support,
attention/head tuning and actual Zen 3 comparisons remain open; no 4 ms or
llama.cpp performance claim is made.

### Follow-up (RUN-008)

The Q8 experiment now supports Q5_0, Q5_1 and Q8_0 including the vocabulary
head and attention output, with SIMD Q5 unpacking and vector-lane accumulation.
It is still slower end-to-end in current measurements and remains opt-in.
An optional combined Q/K/V dispatch and an AVX2 double-precision attention
dot path were added. Their isolated measurements and limitations are recorded
in RUN-008; representative quality and Zen 3 measurements are still needed.

### Suggestion review and CPU follow-up (RUN-009)

Prioritized the suggestion files' AVX2 Q5_K/Q6_K decode kernels, independent
scalar/reference tests, phase-specific decode scheduling, and chunked prefill
building block. Q5_K/Q6_K AVX2/FMA GEMV now dispatches with scalar fallback;
batched kernels remain future work. Independent synthetic GGUF fixtures with
ggml-quantized FFN-down weights were compared against llama.cpp F32 models
using independently dequantized weights. Decode gate/up can optionally share
one pool dispatch; chunked prefill can skip intermediate vocabulary heads.
The latter is not a scheduler or concurrent serving. Real Zen 3 and corpus
quality evaluation remain outstanding. See Sherlock RUN-009.

### Head, decode FFN and Q8 tiles (RUN-010)

At RUN-010 the transposed eight-output head prototype had slightly faster
medians but substantial sample overlap and required a duplicate head allocation,
so it was not integrated until the opt-in FP32 experiment in RUN-011. An optional decode-FFN variant performs SiLU inside each
worker's row tile; results depend on Q8 versus FP32 and remain opt-in. Q8
activation GEMM now specializes 8/4/2/1-token tiles and outperforms the
former dynamic loop in paired isolated measurements on this virtual CPU.
Neither the 4 ms target nor a general llama.cpp win is established; see
RUN-010 for full samples, precision limitations and correctness checks.

### FP32 activation head path (RUN-011)

FP32 activations remain the default. An explicitly enabled packed Q8_0 head
layout computes with FP32 activations and can reduce decode head cost on the
measured fixture. It retains an extra allocation and changes accumulation order;
it is not automatically enabled. Two-thread alternating 16-token decode medians
were 28.133 ms without versus 27.328 ms with the packed head; 10.368 MB extra
and 8.37 ms one-time setup in that run. This is one virtual Intel host and a
small model, not proof for Zen 3 or a general llama.cpp win. See RUN-011.

## Standing benchmark rule: llama.cpp CPU reference

Keep the pinned llama.cpp CPU build as the external reference for optimization
rounds. Compare the same model, token IDs, prompt/decode lengths, thread count,
KV configuration and timing boundaries; test reference Flash Attention enabled
and disabled when supported, and record the actual setting and raw samples.
Run paired before/after engine measurements as well: reference comparisons do
not replace them. Explicitly identify arithmetic or precision differences
(such as engine FP32 versus ggml quantized activations), packed-weight memory
and setup costs, and noisy or mismatched hardware. Do not present a reference
comparison as precision-matched when the implementation cannot provide that.
Report missing reference builds, unavailable Flash settings, or untested cases
rather than silently omitting the baseline.
