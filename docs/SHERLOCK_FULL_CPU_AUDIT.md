# Sherlock CPU inference audit — RUN-022

## Scope and reproduction

Target: current dense Llama CPU engine and pinned llama.cpp CPU reference `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`. This is a source-path audit of the engine and targeted inspection of reference kernels, not a hardware-counter profile or a full operator trace of llama.cpp. The current host is a KVM virtualized Intel Xeon, two logical CPUs reported on one core, GCC 12.2, Release, reference `GGML_NATIVE=ON` and OpenMP off. This is **not Zen 3**. `perf` is not installed, so cache-miss, memory bandwidth, IPC, CPU utilization and roofline claims cannot be verified here. CPU execution only; no GPU FlashAttention-2 implementation exists.

Workload: TinyLlama width 288, FFN 768, six layers, six query and six KV heads, vocab 32000, context 64, 32 fixed input tokens then 16 fixed decode tokens, F32 KV, two threads. Time excludes loading, tokenizer, sampling, rendering and optional weight packing. Reference Flash on and off are separate experiments; F32 KV configuration does not ensure every intermediate uses the same precision. The engine uses partial ggml-format activations, not identical reference arithmetic; quantized kernels, attention, RMS normalization, reductions and fallbacks differ.

Instrumentation: `sherlock_trace` has 256,000 empty scopes, recorded floor 25.6 ns/scope, wall 50.9 ns/scope. Four alternating traced/untraced rounds. Pool-wait is nested **inside** operator times; never sum it with them. Trace weights are logical accounting (batch scopes multiply original tensor byte size by token count), not measured memory transactions and not a bandwidth counter. Reported phase values are single traced runs, not causal proof of another engine's internals. Timing can drift from shared-host scheduling. Actual reference runtime kernel/repack dispatch is not established merely by finding upstream source.

## Full inference-path map

1. `gguf.cpp`: validates header, metadata, shape, offsets and bounds; `LlamaModel` loads/copies model tensors separately, enforces a GGUF-byte limit and rejects unsupported architecture and tensors. Loading is outside inference measurements. Optional head/FFN packed copies are **additional** to that limit; model context and scratch also consume memory.
2. `tokenizer.cpp`: supports a restricted Llama SPM tokenizer, priority-queue merges and byte fallback. Tokenization excluded from fixed-token benchmarks; unsupported models/tokenizers must be reported, not silently treated as dense Llama. No Qwen/MoE implementation.
3. `llama_model.cpp`: batch prefill builds per-call layer-major FP32 scratch, prepares RoPE, decodes embeddings, then for each layer executes RMS norm → Q/K/V projection → RoPE → append FP32 KV → causal attention → output projection → residual → RMS norm → gate/up → SiLU multiply → down → residual. Final norm and vocabulary projection are optional for chunked prefill. Multi-token work is tiled, and fused QKV/FFN switches combine pool submissions; Q8 modes pack activations by consumer type.
4. Decode uses the same mathematical order one token at a time. Q/K/V and output are typically too small for the >=1024-row pool threshold on this fixture. Gate/up share one dispatch if enabled; down is normally serial; the 32000-row head is parallel. A per-call scratch vector set and token output are allocated. Errors rewind committed cache entries; the model is not thread-safe.
5. `tensor.cpp` validates formats and shapes and selects scalar/SIMD, original/packed and Q8/FP32 kernels. `quant.cpp` decodes quantized weight formats, creates activation blocks and contains separate FP32 GEMV/GEMM and integer tiled kernels. The old Q8 path loops over output rows and decodes each weight block, while its small output-row/tokens shape limits reuse. Partial ggml Q8_0/Q8_1/Q8_K routing has FP32 fallbacks; Q8_K `-128` is valid only for Q4_K's nonnegative codes in the current signed-dot helper.
6. `ops.cpp`: RMS statistics and attention scores/value accumulation use double-precision work; softmax and SiLU call scalar transcendental functions. These choices are accuracy/performance tradeoffs, not proven bottlenecks in this short-context measurement. CPU online-softmax tiling is not GPU FA2 and earlier tests found it slower for tested shapes. KV storage is F32, contiguous per token and layer.
7. `thread_pool.cpp` uses persistent workers, condition-variable wakeups, caller participation, contiguous partitions and a completion barrier. One submitter, no nested runs. Timed idle dispatch here: median 46.9 µs with two threads, 58.6 µs with four on this noisy/possibly SMT-shared VM; this is a synthetic test, not the cost of every real dispatch.
8. `decoder.cpp` and `cpu.cpp` are generic dense-F32 layer/matvec paths; the benchmarked GGUF `LlamaModel` instead routes through `Matrix`, quant kernels and ops. They cannot explain traced GGUF projection times. Parser, tokenizer, fixtures and independent comparator matter for correctness but are not part of the timed fixed-token model execution. `trace.h` is optional single-submitter wall-clock instrumentation, not a worker-level profiler.

## Measurement and hypothesis debate

| Hypothesis | Evidence for | Evidence against / unresolved | Decision |
|---|---|---|---|
| Gate/up weights are decoded repeatedly and fail to exploit row reuse | Original `gemm_q8_avx_tile` is row-major; actual IQ4 gate microbenchmark 1-token 0.0270→0.00669 ms, 32-token 0.4177→0.2042 ms with packed rows | Extra copy/packing, host noise, model gain much smaller; only IQ4 gate/up | Implement opt-in packed exact-order IQ4 tiles; retain fallback and compare end-to-end |
| Quantization formatting alone makes us faster | Q8 integer instructions reduce some operations | RUN-020 model Q8 path slower than FP32; pack, decoding, head and tile shape are separate costs | Rejected; measure each kernel and packing separately |
| All CPU latency is pool dispatch | Synthetic 2-thread no-op dispatch is slow; 112 nested waits per 16-token run | Wait scope overlaps kernel scopes, includes load imbalance and scheduling; no worker timestamps or counters | Treat as suspected contributor, not additive cost; avoid more fine-grained dispatch |
| Head is the remaining dominant component | It was the largest decode component before integer packing | After integer head, RUN-022 traced head 4.854 ms vs gate/up 5.932 and down 5.973 | Head fix helped, focus FFN and Q4_K down next |
| Attention/FA explains all slowdown | Reference Flash-on prefill is substantially faster in this fixture | Reference operation timings/dispatch uninstrumented; QKV, FFN, quant packing also expensive; Flash can use different precision | Unproven; inspect a matched reference graph and profile; do not conflate with GPU FA2 |
| Aggressive summation reordering is harmless | Fast packed-dot microbench passes local per-layer tolerances | Initial packed IQ4 reduction yielded 0.535 maximum model-logit drift and 119/120 top-1 vs previous Q8 mode on tiny teacher-forced smoke, caused by subsequent quantization sensitivity (causal mechanism strongly plausible, not formally isolated) | Rejected that version; preserve original lane-wise accumulation order |
| llama.cpp uses a specific multi-row repack on this exact host | Upstream source exposes AVX CPU vec-dot traits and several IQ4/Q4_K repacked kernels | Runtime dispatch has not been instrumented; kernel availability is not proof of use | Do not claim exact upstream implementation as cause |

## Current trace snapshot

RUN-022, 2 threads, packed integer head + exact-order packed IQ4 gate/up, reference-format activation mode, trace run 4. Prefill ms: fused QKV 2.341, fused gate/up 2.184, down 1.792, activation packing 1.091, attention 0.730, output 0.765, head 0.583. Decode 16 tokens ms: gate/up 5.932, down 5.973, head 4.854, Q/K/V 1.123/1.060/1.553, attention 1.114, output 1.360, activation pack 0.538. Nested submitter pool wait decode 3.236 ms overlaps these operations. Scratch and norm each about 0.10 ms decode; they are not primary on this fixture. Corresponding traced/untraced prefill 9.984/10.435 and decode 24.241/24.482 ms, but other paired rounds varied substantially. Earlier baseline and this snapshot are separate runs and must not be subtracted as an A/B.

## Actual change and guardrails

`set_integer_iq4_ffn(true)` optionally expands IQ4_NL gate/up weight codes to signed bytes in an eight-row × four-column interleaved layout and reuses each activation across rows, using AVX2/FMA/F16C. Original weights remain. It skips unsupported FFN formats, returns false when no IQ4 matrices or no suitable ISA, and leaves FP32 math unchanged. The exact kernel preserves the original Q8 lane accumulation and sequential horizontal sum; model fixtures match bit-for-bit to the unpacked Q8 engine. TinyLlama extra copy is 2,820,096 bytes and setup measured ~3.9–4.3 ms. Combined with integer head the two copies cost 12,612,096 bytes, in addition to original GGUF weights. These copies are opt-in and outside `max_weight_bytes`.

12-round paired repeat on this noisy host, TinyLlama two-thread partial-ggml, packed head present in both: prefill 10.618→10.252 ms and 16-decode 26.645→25.002 ms. Another run was 11.635→10.836 and 35.603→32.094 ms, with substantial overlapping samples. A microkernel gain is real for the tested matrix; whole-model magnitude is uncertain. Test data are not representative of large models or longer contexts.

## llama.cpp CPU comparison — current packed configuration

Two threads, 4 alternating rounds, median ms; packed IQ4 FFN is only active on TinyLlama because Tiny-LLM's gate/up are Q5_0, so that model uses integer head only.

| Model | Reference Flash | Prefill engine / llama.cpp | 16 decode engine / llama.cpp |
|---|---|---:|---:|
| TinyLlama | on | 10.212 / 5.147 | 25.822 / 19.591 |
| TinyLlama | off | 10.130 / 10.895 | 26.625 / 19.926 |
| Tiny-LLM | on | 2.307 / 0.940 | 5.857 / 7.796 |
| Tiny-LLM | off | 2.418 / 1.442 | 5.613 / 7.593 |

This is a small noisy benchmark, not matched arithmetic; the close TinyLlama prefill-off gap and Tiny-LLM decode results need replication. TinyLlama prefill32 4 ms goal remains unmet; we do not generally beat llama.cpp.

## Correctness, limitations, next decisions

The CTests cover random IQ4/Q8 matrices, batch and row tails/slices; ASan/UBSan and disabled-SIMD builds are checked separately. Real-model comparison covers 1/2/3/4 threads, prefix 0/3/17 and following 8 decode logits: exact against same Q8 engine with packed head. Four-passage teacher-forced quality smoke: packed IQ4 vs otherwise identical packed-head engine max difference 0 on 120 TinyLlama positions. This does not establish parity against llama.cpp, representative model quality, or behavior on other architectures.

Remaining priority: (1) exact-order Q4_K down multi-row integer kernel and attention/QKV quantized kernel improvements, each with memory and quality accounting; (2) instrument llama.cpp per operation and active kernel dispatch, with like precision and no Flash first; (3) improve activation-format coverage and test representative datasets; (4) optimize measured pool barriers and attention for realistic sequences, using physical Zen 3 with counters; (5) implement MoE/Qwen and GPU FlashAttention-2 separately. Do not infer full-engine or GPU completion from a dense Llama CPU microbenchmark.

## RUN-023 — reference-graph trap and Q4_K down experiment

To answer which reference graph executes, `bench/llama_graph_trace.cpp` uses
the public scheduler callback in a separate llama.cpp context. With Flash on,
the observed graph contains `FLASH_ATTN_EXT`; off, it contains separate
`kq` matrix multiplies and softmax/value operations. TinyLlama graph weight
nodes include IQ4_NL gate/up 288×768, Q4_K down 768×288, Q5_1 or Q5_0 V,
Q5_0 attention output, and Q8_0 288×32000 vocabulary output. This establishes
graph node types/shapes, **not the active CPU microkernel, repack choice or
memory bandwidth**. Source inspection shows the Q4_K/Q8_K x86 routine can
combine block integer sums and scales; mere source availability does not prove
its runtime dispatch.

Critical trap result: asking to observe every node forces a separate graph
view and synchronization per node, disabling normal graph batching. In the
final Flash-on trap, 16-decode uninstrumented reference rounds were
27.8–29.3 ms versus 161.7–178.0 ms instrumented; Flash-off 29.4–31.4 vs
164.1–184.1. These node timings are heavily perturbed and **must not** be
ranked as native operator costs or compared to our tracing. Use the trap for
topology only. Traced and untraced contexts are separate; graph callback
activity is excluded during graph creation. Raw files are transient in
`build/run23-graph-final*`.

Our Q4_K Q8 integer loop decoded the same FP16 weight scale and minimum once
for every 32-value group—eight times per 256-element block per output row.
A controlled opt-in `set_q4k_scale_cache(true)` loads each once per block for
FFN down and reuses it, preserving the existing FMA/reduction sequence and
introducing no extra packing or thread dispatch. Actual TinyLlama down matrix,
prepacked Q8_K, 12 paired rounds, one-thread median old/new: 1 token
0.05856/0.03357 ms, 4 tokens 0.08576/0.05593, 8 tokens 0.11554/0.11228,
32 tokens 0.47491/0.46063; exact fixture results. The gain depends strongly on
tile size. Two-thread end-to-end paired run, both with integer head and IQ4
FFN, partial-ggml activations: prefill32 9.947/10.020 ms and decode16
27.188/24.914 ms; samples overlap, so do not generalize or claim prefill win.
New run-4 engine trace decode FFN gate/up 6.306 ms, down 3.548, head 4.978,
activation pack 0.579; nested pool wait 3.227 overlaps operation scopes.
This is a separate trace from RUN-022, not a paired operator experiment.

4-round pinned llama.cpp CPU comparison, 2 threads, 32/16 tokens, F32 KV,
partial-ggml activations and original reduction; still not fully matched
arithmetic. Engine/reference median ms:

| Model | Reference Flash | Prefill | Decode |
|---|---|---:|---:|
| TinyLlama | on | 11.197 / 5.950 | 25.900 / 26.428 |
| TinyLlama | off | 11.783 / 11.601 | 26.776 / 23.924 |
| Tiny-LLM | on | 3.184 / 1.214 | 6.863 / 8.146 |
| Tiny-LLM | off | 3.188 / 1.819 | 7.175 / 9.251 |

TinyLlama Flash-on decode differs by only 0.53 ms while samples overlap: no
credible claim of a win; relative results drift against RUN-022. Tiny-LLM
has no IQ4 FFN packing; scale-cache is applied only if its down type is Q4_K.
No setup cost was included for the optional packed head/FFN, and their memory
copies remain. **12/12 CTests**, randomized Q4_K/Q8_K blocks and n=1/2/3/4/7/8
including -128 and exact cache-on/off equality, 1–4-thread TinyLlama model
prefix/decode parity, ASan/UBSan, and SIMD-disabled fallback pass. Parity is
not the same as corpus quality or full llama.cpp equivalence. Still needed:
low-overhead reference node/kernel instrumentation without graph splits,
physical Zen 3 counters and repeated baseline, QKV/FFN kernels and packed
layouts for more types, representative quality, MoE and GPU FA2.
