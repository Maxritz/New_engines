# RUN-031 — continuous batches, Llama top-k and Q8/Q6 tiles

## Continuous execution and lifecycle

`LlamaModel` now has caller-owned sequence IDs: create, reset, remove, inspect position/KV and submit a batch containing **one token per distinct live sequence**. Each step runs layer-major matrix projections across the batch, not a loop over model instances, then applies RoPE and causal attention against each sequence's own KV cache and position. Logits are returned for every submitted token in input order. IDs may be admitted, reordered, cancelled or reused between steps; invalid tokens, duplicate or unknown IDs and full contexts are rejected before mutation. An exception during processing rewinds all participating KV lengths, and positions commit only on success. The old `reset()` resets only the legacy default sequence. Activation precision cannot change while either kind of sequence has committed tokens.

This is a **single-submitter execution primitive with caller scheduling**, not an autonomous serving scheduler, paged KV, chunked multi-token-per-request prefill, sampling, EOS policy or concurrent/reentrant API. Prompts can be submitted token-by-token, but that is not a claim of efficient chunked prompt scheduling. Batch observer callbacks contain every participating row, including final logits, in input order. Continuous execution uses standard FFN/QKV scheduling, not all optional fused-prefill/decode scheduling knobs. Supported approximate activation policies retain their existing experimental status; only FP32 activation is validated below.

Each admitted sequence eagerly allocates full-capacity F32 K and V for every layer: `2 * layers * context * kv_width * 4` bytes, excluding vector/allocator overhead, shared weights, default sequence, scratch and logits. For context 256 that is 196,608 bytes per Tiny-LLM sequence or 18,874,368 bytes per Tiny-MoE sequence, plus one legacy default cache. Removing a sequence releases its KV; reset retains it. The weight byte limit does **not** bound these allocations. Scratch and logits grow with batch size; general top-k additionally holds `batch * selected_experts * width` floats plus routing/group buffers.

## MoE and correctness

Restricted **Llama** MoE now supports 2–1024 experts with scalar top-k from 1 to expert count, softmax selection and normalized selected weights. Tokens are grouped by selected expert for matrix projection and results are combined in selected order. Experts stay independent and router/expert activations stay FP32 even under optional Q8 policies elsewhere. Other architectures, biases, extra expert metadata/routing variants and unsupported shapes still reject; this is not universal Qwen/DeepSeek MoE. Large expert counts/top-k have not been validated and can consume substantial scratch memory. For tied or near-tied routes, numerical differences can affect selection.

The pinned llama.cpp F32-oracle interleaving test exercised 20 steps, up to eight active sequences, unequal positions, reorder, removal and ID reuse, comparing **every output logit** (F32 KV, Flash off, quantized engine weights vs separate ggml-dequantized F32 oracle, atol 0.0005 + rtol 0.0002):

| Fixture | Values | Max abs | Failures |
|---|---:|---:|---:|
| Tiny-LLM dense | 4,160,000 | 0.0000143051 | 0 |
| Tiny-MoE, actual 2-of-2 | 532,480 | 0.0000481606 | 0 |
| Tiny-MoE, test-only 1-of-2 | 532,480 | 0.0000190735 | 0 |
| test-only 2-of-3 | 532,480 | 0.0000414848 | 0 |

The top-1 fixture changes metadata of the actual model; the 3-expert fixture duplicates expert 0 as the third expert and transforms its router row. They are **modified correctness fixtures**, not independently trained MoEs or quality evidence. Reproducers are `tests/make_topk_fixture.py` and `tests/make_three_expert_fixture.py`; independently convert each output to F32 using `tests/make_reference_f32.py`. The general gate checks all dequantized 2-D and 3-D matrix values, including 204,499,968 values in the 3-expert fixture. On that fixture 23 mixed prefill/decode cases, 18,027,776 intermediate values: scalar max abs **0.000152588**, optimized **0.0000457764**, no tolerance failures. Dense optimized 23-case max **0.00000953674**, no failures. Batched prefill logits are checked only at the last input token, sequential logits at each position; engine KV is checked against separately executed engine KV, not independently read from llama.cpp. The multi-sequence test compares logits, not reference KV contents or MoE routing IDs.

Synthetic tests cover varied population sizes, nine-token tiles, independent KV and sequential references, admission/reuse, default-sequence separation, reset, context exhaustion, invalid inputs, precision-switch rejection and observer-injected failure/rollback, for dense, 2-of-2, 1-of-2 and 2-of-3 fixtures. Normal CTest **13/13**; scalar tensor/model and ASan/UBSan tensor/model passed (leak detection disabled). An initial simultaneous scalar/ASan invocation collided on the test's fixed fixture filename; rerunning ASan from a separate working directory passed. These tests do not cover arbitrary concurrent use, every route tie, architecture, batch size or CPU.

## Q8_0 and Q6_K

Added AVX2/FMA four-token FP32-activation kernels that expand each quantized block into vector lanes and reuse it across tokens; independent GEMV handles short tails and scalar/unsupported CPUs. Accumulation order changes, so results are tolerance-based, not bit-exact. Real Tiny-LLM tensor, one-thread alternating paired microbenchmark (20 rounds x4, warmup, four tokens):

| Tensor | 4 GEMVs median | GEMM4 median | Max abs difference |
|---|---:|---:|---:|
| Q8_0 output, 32000 x 192 | 2.954 ms | 1.675 ms | 0.000000477 |
| Q6_K down, 192 x 1024 | 0.1534 ms | 0.0510 ms | 0.000000715 |

These kernel timings are not a full-model llama.cpp comparison. A one-thread batch-dispatch audit of Tiny-LLM 32-token prefill reports all 224 observed projection tokens in 4/8-token tiles, including Q8_0 and Q6_K, with zero observed fallback; the audit does not cover final single-token head or arbitrary dimensions. Samples and all-position oracle results are in `docs/evidence/run31/`.

Removed the unused `Matrix::multiply_batch` rows2 opt-in branch after RUN-013's large observed model regression; the separate research kernel/benchmark remains. The F16C selector is now a typed `BatchConversion`, so old ambiguous boolean calls fail to compile rather than silently changing meaning. RUN-030 had already removed the regressing `ENGINE_EXPERIMENTAL_DEQUANT_GEMM` option. This is **not comprehensive pruning**: other opt-in flags remain and require workload-specific evidence before removal.

## End-to-end timings

Release, shared 2-vCPU Intel Xeon VM, two threads, F32 KV, context **256 per sequence**, four simultaneous streams x 32 ticks (128 output positions), four measured rotating-order rounds after two warmups. Model loading and sequence resets excluded; all logits are requested. Median milliseconds:

| Model | Reference Flash | Engine batched | Engine serial sequence calls | llama.cpp batched |
|---|---|---:|---:|---:|
| Tiny-LLM | on | 66.883 | 118.485 | 35.505 |
| Tiny-LLM | off | 66.839 | 116.511 | 29.843 |
| Tiny-MoE | on | 1368.77 | 3502.32 | 1315.52 |
| Tiny-MoE | off | 1427.83 | 3603.57 | 776.906 |

Engine uses FP32 activations; reference quantized matrix paths use ggml quantized activations and its Flash path internally casts K/V to F16. Thus these are not matched-arithmetic quality measurements. The engine serial comparison uses the same sequence API, four calls per tick; it is not four separate models. Rotating three-way order and four samples on a shared VM limit conclusions. No controlled A/B across all workloads, production throughput, Zen 3 or GPU FA2 claim is made.

For the separate standard single-sequence workload, 32-token prefill / 16 decode, 2 threads, context256, median engine/llama ms:

| Model | Flash | Prefill | Decode 16 |
|---|---|---:|---:|
| Tiny-LLM | on | 2.066 / 1.057 | 10.763 / 7.539 |
| Tiny-LLM | off | 2.326 / 1.292 | 11.055 / 7.779 |
| Tiny-MoE | on | 253.773 / 94.694 | 452.832 / 200.834 |
| Tiny-MoE | off | 257.037 / 84.090 | 439.949 / 134.447 |

Same arithmetic and noise caveats; reference debug logging was suppressed in timing loops. The engine does not generally beat llama.cpp. Trained 4096-context **engine** validation is still missing; see RUN-030 for the incompatible Falcon-H1 reference-only probe. Raw samples, test outputs, and the pinned llama.cpp commit (`b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`) are recorded in the evidence folder.
