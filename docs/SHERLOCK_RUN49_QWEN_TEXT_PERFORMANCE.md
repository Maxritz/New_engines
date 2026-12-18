# RUN-049: Qwen text path, Q6 head, and neuron assessment

## Outcome and remaining gaps

Both limitations have been reduced, **not fully resolved**. The repository now has an optional llama.cpp-vocabulary adapter and an end-to-end, single-user greedy Qwen example. It is not a complete chat implementation or a native tokenizer. An exact-FP32-activation Q6_K head scheduling change improves this measured four-stream workload, but the engine remains substantially slower than llama.cpp. Neither the under-10-ms goal nor general superiority is demonstrated. The earlier pending flag pruning, stochastic speculation, trained sparse methods, and long-context end-to-end quality and speed evaluations remain unfinished.

## Text integration

`engine_llama_cpp_tokenizer` is built only when `LLAMA_REF_SOURCE` and `GGML_REF_LIBDIR` point to a separately built llama.cpp; it was tested against commit `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`. It loads the GGUF vocabulary without weights and exposes tokenization, detokenization and EOG checks. The engine model still runs in our own code. The caller owns llama.cpp backend initialization/lifetime. The library does not implement Jinja. `qwen_single_user_prompt` deliberately implements only explicit single-user ChatML with a default-thinking assistant prefix. The caller must verify template compatibility. The example does not offer system messages, history, tool calls, multimodality, configurable thinking, sampling, or streaming, and is not production-ready.

Untrusted text is encoded with special-token parsing disabled, separately from structural markers. Literal control strings therefore do not create control token IDs; this does not eliminate semantic prompt injection. The example checks prompt plus generation budget against context, stops on tokenizer EOG and detokenizes the generated sequence. It loads the vocabulary and model separately. See README for build and invocation.

Tests on the supplied Qwen GGUF: Unicode, embedded NUL, special-literal round trips; three benign single-turn prompt comparisons against whole-string llama.cpp tokenization; structural-token isolation under adversarial literal markers; bad token-ID rejection; and context-limit rejection. A separate Jinja2 3.1.6 rendering of the actual GGUF template extracted in RUN-048 matched the constructed single-user text in four cases (`evidence/run49/jinja-render.txt`). This validates this subset, **not** the rest of the template. The tokenizer adapter and its whole-string comparison use the same llama.cpp implementation, so they are not an independent tokenizer oracle. A 12-token real-model generation ran successfully; the truncated thinking output is a smoke test, not answer-quality evidence (`evidence/run49/generation.txt`).

## Exact head scheduling change

The Q6_K four-input AVX2/FMA routine now accepts an output stride. When a large Q6_K projection receives exactly four FP32 inputs and a worker pool is available, the projection is partitioned by output rows, allowing both workers to reuse the existing four-input calculation. No quantized activations, top-k output restriction, approximate pruning or extra packed weight copy are introduced. Other shapes, types, scalar CPUs, and Q8-activation paths retain their existing dispatch. The strided kernel preserves the original arithmetic order per output. Tests cover partition offsets, tails, output padding and bit-identical values relative to the existing batch kernel.

A preliminary trace identified the head and expert FFN as major costs; tracing is nested and changes timing (`evidence/run49/trace.txt`). Three alternating process pairs used the real 416,548,640-byte Qwen fixture, four streams × four ticks, two threads, FP32 activations/KV, all logits, no FlashAttention, one warmup and one measured round per process (`evidence/run49/benchmark-pairs.txt`).

| Process pair | Baseline engine ms | New engine ms | New-process llama.cpp ms |
|---|---:|---:|---:|
| 1 | 639.591 | 616.253 | 365.559 |
| 2 | 656.012 | 531.954 | 339.258 |
| 3 | 660.447 | 566.981 | 358.445 |
| Median | 656.012 | 566.981 | 358.445 |

The candidate won 3/3 pairs; median-of-process times decreased about 13.6%. The candidate median was still about 1.58× the candidate-process llama.cpp median. Different arithmetic and output handling limit interpretation. This is a tiny short-context sample on a shared 2-vCPU KVM host; other testing overlapped part of the trial, and process-to-process variation is substantial. It is not evidence for full 4×32, long-context, physical target hardware or general performance. One initial trace pair similarly showed head time falling from roughly 179–185 ms to 91–92 ms; tracing and later overlapping work prevent extrapolation (`evidence/run49/q6-pairs.txt`). Expert FFN and Q/K/V remain substantial bottlenecks.

## Correctness gates

- Release CTest: 13/13 existing tests passed; optional real-model tokenizer CTest separately passed. Forced-scalar tensor test and ASan/UBSan tensor test passed (`evidence/run49/`).
- Real Qwen continuous comparison against independently dequantized F32 llama.cpp: 19,751,680 logits, max absolute difference 1.90735e-5, zero tolerance failures; FP32 KV, no flash, two threads (`evidence/run49/f32-oracle.txt`). This verifies the changed large-head path under that workload, not universal bit identity with llama.cpp.
- The new strided kernel is bit-identical to the pre-existing batch-four kernel for the tested synthetic slices. Independent F32 comparison is within tolerance, not bit-identical to the oracle.

## Assessment of the neuron material

The [Neural Designer perceptron article](https://www.neuraldesigner.com/blog/perceptron-the-main-component-of-neural-networks/) describes a weighted sum plus bias and activation; stacking neurons forms a dense layer. This is useful intuition for the matrix operations already present in the FFN and attention projections. A classical perceptron typically uses a threshold/step activation; more general artificial neurons can use sigmoid, tanh, ReLU and other activations. In this checkpoint the FFN is gated and uses SiLU, so replacing it with a plain threshold, ReLU, or another neuron changes the function. No speedup follows merely from restating it as a neuron equation.

The [Neuromatch ODE tutorial](https://compneuro.neuromatch.io/tutorials/W0D4_Calculus/student/W0D4_Tutorial2.html) illustrates time-dependent membrane/population dynamics. LIF and Hodgkin–Huxley equations model different dynamical systems, not drop-in exact implementations of a pretrained transformer. Hebbian and spike-timing-dependent plasticity are learning rules; applying them at inference changes weights and model behavior. They may motivate separately trained spiking or adaptive models, but they cannot be claimed to accelerate this unchanged checkpoint while preserving its logits. Thresholding small activations is a plausible **approximation** only if a sparse kernel actually skips work and end-to-end quality and speed are measured against the exact all-logits baseline; the RUN-047 offline 50% FFN mask had substantial output error and established no speedup. The IIT Bombay page supplied with the material could not be fetched; it was not assessed directly.
