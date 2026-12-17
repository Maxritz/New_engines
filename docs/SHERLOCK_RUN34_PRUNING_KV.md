# RUN-034 — flag pruning audit and KV admission

## Scope and decisions

Audit scope is all current public configuration controls in `include/engine/llama_model.h`, `tensor.h`, `thread_pool.h`, `quant.h`, engine CMake cache/compile options, and named CLI options in `bench/*.cpp` and `tests/*.cpp`. A complete inventory and disposition is below. This is an audit and evidence-based pruning pass, not a claim that every retained experimental option has proven value on every CPU or that every possible flag combination was tested. Historical APIs have breaking changes; consult prior reports for historical experiments, not current API documentation.

Removed in RUN-033: model-level decode IQ4 two-row and decode-F16C flags, IQ4 two-row implementation, FP32 rows2 GEMM4 and Q4_K/Q8_K rows2 research prototypes and their isolated benchmarks/tests. Removed in RUN-034:

* `set_pool_spin_iterations`, `ThreadPool` spin argument and active-wait loops, plus `--pool-spin` and `--spin`. Six prior alternating pairs on this same four-sequence workload did not establish reliable latency improvement (some improved, some regressed); spinning consumes CPU. Sleep-based workers remain. See `docs/evidence/run33/run33-spin-*`.
* `set_packed_head_f16c` and `Matrix::set_q8_rows8_f16c`, associated switch state and old comparison benchmark. F16C conversion was already the default and falls back automatically using runtime CPU detection. No-F16C support remains in code; this VM cannot physically validate AVX2/FMA without F16C, and the scalar build cannot exercise the packed layout. `set_packed_head_four` remains separately selectable because it changes reduction order and has measured model-specific value.

Old `--pool-spin`, `--decode-f16c` and `--decode-iq4-rows2` are rejected with exit 2 by `llama_compare` (recorded). Removed C++ methods/constructor arguments fail at compile time; they are not silently ignored. The old no-op dispatch benchmark is retained but no longer exposes spin. Other positional parameters in specialized benchmarks are input sizes, model paths, or workload/precision comparisons rather than engine-wide feature flags.

### Model controls: retained intentionally

| Controls | Disposition |
|---|---|
| `set_threads` | Keep: essential execution/resource control. |
| `set_trace`, `set_tensor_observer`, `set_observe_all_prefill_tokens` | Keep diagnostics; not performance claims. |
| `set_fused_ffn`, `set_fused_qkv`, `set_short_prefill_parallel` | Keep workload-dependent scheduling controls; the short-8 path showed a measured benefit in RUN-017. Off by default. |
| `set_prefill_f16c` | Keep opt-in: this pass's TinyLlama 1-thread 32-token median 13.791/13.001 ms off/on; 2-thread 8.466/8.783 ms, noisy, 7 pairs. Not a universal gain; changing it can affect portability and measurement. |
| `set_decode_ffn_parallel`, `set_decode_ffn_tile_activation` | Keep opt-in: parallel path improved the tested decode in RUN-009; tiled activation results in RUN-010 were precision/workload dependent. |
| `set_packed_q8_head`, `packed_q8_head_bytes`, `set_packed_head_four` | Keep: opt-in FP32 packed-head batch improved the actual four-stream target (RUN-032), with explicit memory/setup cost; four-chain single-vector reduction changes rounding and had model-specific gains (RUN-018). |
| `set_integer_iq4_qkv`, `integer_iq4_qkv_bytes` | Keep, contrary to RUN-033's tentative removal candidate: fresh 12-pair TinyLlama 2-thread partial-ggml decode16 medians 23.397/21.656 ms unpacked/packed, zero difference on 17 tested logits, 1,057,536 extra bytes and ~1.54 ms setup excluded; prefill 9.860/9.985 ms. Shared-host samples overlap and do not prove benefit elsewhere. Legacy activation and single-thread samples also in raw log. |
| `set_integer_iq4_ffn`, `set_integer_q5_attention`, `set_integer_q8_head` and byte queries | Keep optional packed layouts: model-specific performance evidence in RUN-021–025; extra memory and activation-policy restrictions apply. |
| `set_q4k_scale_cache` | Keep optional: RUN-023 real Q4_K/Q8_K decode kernel 0.05856/0.03357 ms and noisy 2-thread model decode 27.188/24.914 ms off/on. |
| `set_q8_activations`, `set_ggml_q8_activations`, `set_ggml_q8_head`, `activation_policy` | Keep explicit precision/quality comparisons, not promoted to FP32-equivalent performance defaults. Partial formats and numerical caveats remain. |
| `set_prefill_attention` | Keep choice between validated strided and experimental tiled online CPU attention; no GPU FA2 claim. |

Sequence lifecycle, KV-copy, context, weight-limit and `prefill(..., want_logits)` APIs are semantic/resource controls, not optimization flags. `want_logits=false` skips actual vocabulary projection, so its timing is not comparable to a logits-producing workload. Unknown or unsupported architectures still reject.

### Lower-level and build controls

* `BatchConversion`, `Matrix::multiply_rows(..., f16c)`, `gemv_fp32_f16c` and `gemm8_fp32_f16c`: retain explicit low-level research/benchmark access; model prefill still uses the batch conversion choice. RUN-034 removed the redundant *packed-head* conversion override, not these separate operations. No claim of a production decode benefit from the low-level F16C option.
* `prepare/clear` FP32 and integer rows8 layouts, `set_q8_rows8_four`, `set_q4k_scale_cache`, `cache_q4k_scales`, and Q8 `k_format`: keep as implementation dependencies of retained model features or quantization correctness/format semantics. Unsupported ISA has runtime fallback. `ENGINE_BATCH_AUDIT` and its per-thread sink are diagnostics; `ENGINE_FORCE_SCALAR` is a correctness gate. `ENGINE_EXPERIMENTAL_DEQUANT_GEMM` is rejected if enabled after earlier regression.
* `GGML_REF_LIBDIR`, `LLAMA_REF_SOURCE`, `ENGINE_REFERENCE_MODEL`, `ENGINE_F32_ORACLE_MODEL` are external reference/model paths for optional gates, not runtime acceleration flags. Standard CMake `BUILD_TESTING` and build/compiler settings are infrastructure.
* CLI audit: `llama_compare`/`sherlock_trace` feature switches mirror retained model controls; its thread, round, length, context, memory limit and reference Flash flags are benchmark parameters. `continuous_llama_bench` uses `--flash`, `--no-flash`, `--ggml-q8`, `--packed-head`, `--reference-f32`; trace uses `--packed-head`; `head_bench` uses `--compare-f32`; reference graph/quality tools use Flash toggles; correctness tools use `--packed-head`, `--threads`, `--optimized`, `--fused`, or `--no-flash`. These were inspected, and retained as measurement/reference or quality controls, not advertised as generally faster. Raw grep inventory is generated from tracked source; these decisions do not prove all combinations or future flags safe.

## Resource-management experiment inspired by MFlashKV

MFlashKV is a GPU-initiated, batched NVMe I/O system: its queue/buffer ownership and resource granularity suggest paying for backing resources only as required. This engine has no GPU NVMe transport and no SSD offload. Independently implemented contiguous in-memory KV growth, no code copied: a sequence retains its context limit, but each layer now allocates at first append, starts at up to eight token slots, doubles as necessary, and caps at context. Rewind/reset retain allocated storage for reuse; removing a sequence frees it. Pointers returned by `KVCache::keys/values` may be invalidated by append. Empty KV snapshots are handled explicitly. Append allocation failure propagates and does not commit a new length; memory allocation is now deferred from admission to decoding. This can shift failure and increase first-use latency; it is not a hard global memory quota or paged/offloaded cache.

Six alternating process pairs, 128 independently admitted sequences, context 256 and four tokens/sequence, two threads, Tiny-LLM, shared Intel 2-vCPU VM. Median eager/lazy: admission **10.873/0.0145 ms**, admission peak RSS **39,390/14,466 KiB**, final peak RSS **40,798/16,754 KiB**, four-tick decode **207.923/199.902 ms** (noisy; not a claimed decode speedup). RSS is process peak including model and scratch, not KV-only, and timings exclude model load. Checksums matched. At full context this approach may use the same memory as eager; reset does not shrink. Four paired 4×32 steady-state runs per Flash mode showed no reliable change: Flash-on medians of run medians 29.068/29.085 ms eager/lazy, Flash-off 29.790/30.037 ms; no 10–15 ms claim.

## Other requested projects

* [MFlashKV](https://github.com/MiniMax-AI/MFlashKV/tree/839b4521682330b5d88a4cdbbef593831fce250f), [design](https://github.com/MiniMax-AI/MFlashKV/blob/main/DESIGN.md): batched accelerator-to-NVMe queue pairs. Useful ownership/batching inspiration only here; GPU transport, NVMe controller takeover, and SSD writes are inapplicable and were not run.
* [Proton](https://github.com/ValveSoftware/Proton/tree/e78e12322b45bb31e95420a98d41e9aa13c2c07f): Wine-based Windows game compatibility and coordinated components, not a CPU LLM kernel. Its portability/compatibility discipline motivates keeping scalar and reference gates; no Proton code or runtime added.
* [FEX](https://github.com/FEX-Emu/FEX/tree/9e48af430ede0a47ed31fad0d76e1aebe8e1549e): x86-on-ARM translation, library thunks and code cache. Relevant to a future ARM backend/runtime dispatch and reuse, not a proven acceleration for native x86 inference. No ARM machine or FEX integration tested.
* [vramshare](https://github.com/Cinderella-Man/vramshare/tree/eaf8ca2abe09f2c5eab87494810daed8de32a677): direct Linux multi-GPU memory sharing, topology dependent. This engine/benchmark has no GPU backend or peer transfer, so driver changes cannot improve the measured CPU workload. No driver or system changes made.

Repositories were consulted as design references, not copied or linked. These applications and their own performance claims do not establish engine performance.

## Validation and artifacts

CTest 12/12; scalar pool/ops/model/tensor/quant; ASan+UBSan pool/ops/model/tensor and real Tiny-LLM packed workload (leak detection disabled); TSan pool and packed workload all passed. KV tests include 8/16/17 growth, pointer aliases during reallocation, rewind, reset, capacity and empty model snapshots; the tests do not inject allocator failures. Pinned independent llama.cpp F32 oracle: Tiny-LLM 4,160,000 logits max abs 1.43051e-05, Tiny-MoE 532,480 max 4.81606e-05, zero failures; 23-case dense intermediate gate 1,735,744 values max 9.53674e-06, zero failures. Tolerances and Flash/KV conditions as in RUN-033. No physical Zen 3, trained 4096-context engine, arbitrary model or failure-injection validation. Raw A/B samples, gate summaries and test logs in `docs/evidence/run34/`.
