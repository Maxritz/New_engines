# RUN-028 — infrastructure, dispatch and remaining architecture gaps

## Status

This run implements part of the requested work. It does **not** implement real continuous batching or MoE inference. The engine still accepts only restricted dense Llama architectures and one request per model instance. It does not establish a trained-model 4096 result, GPU performance, Zen 3 performance, or representative-corpus quality. See RUN-027 for the earlier FP32 work included in this branch.

## Changes and correctness

- Per-model reusable scratch vectors replace repeated allocation of the main prefill/decode intermediates. RoPE sin/cos factors are lazily cached by absolute position and reused across reset; growth is bounded by configured context and checked for overflow. KV and output logits remain separate. This is a per-instance scratch **buffer set**, not a shared concurrent allocator; the model is not thread-safe or reentrant. Peak scratch and RoPE capacity remain retained, are not part of the weight limit, and can increase memory versus releasing buffers after each call. Q8 activation packing and returned logits can still allocate.
- `cpu_features()` is the one process-wide AVX2/FMA/F16C probe; scalar builds explicitly report no SIMD. Packed Q8-head variants now share one implementation parameterized by conversion and reduction order; F16C conversion remains isolated behind a separately targeted helper to avoid executing that ISA on unsupported CPUs. Only these variants were consolidated; other kernel families remain.
- GGUF metadata retains a typed scalar variant, including exact signed/unsigned boundaries, float/double, boolean and string. Human-readable `value` remains for compatibility; model/tokenizer loaders, alignment and comparison tools use typed values. Arrays are still lazy metadata, not materialized typed values.
- Removed the model-level `set_prefill_rows2` option after RUN-013's substantial regression. The standalone low-level research kernel and its benchmark remain. Other experimental controls have **not** been comprehensively pruned; removing reproducibility knobs without renewed A/B/quality evidence would hide prior experiments.
- Added bounded spin-then-sleep to the pool; `set_pool_spin_iterations` / `--pool-spin` is **opt-in**, default zero. Spinning consumes CPU/power, particularly on oversubscribed hosts. Exception propagation, idle wakeups, rapid changes in job sizes and worker shutdown are tested; this is not proof of behavior under every scheduler/workload.
- Added a synthetic 4-wide/two-layer GGUF fixture to exercise both 32 prefill / 16 decode with context 4096, and a 4096-token prefill with 4128 context, followed by decode. It compares whole versus chunked prefill, checks finite outputs/KV and exercises RoPE cache reuse. This is an operational boundary test only: not a trained 4096-context model, external llama.cpp comparison, quality test, or 4096 performance claim.

Expanded all-position scalar/reference gate from RUN-027 passed again on TinyLlama and Tiny-LLM, as did the optimized, fused, two-thread, 512-spin gate: scalar maxima **0.0000706 / 0.0000268**; optimized **0.0000573 / 0.00000954**, zero tolerance failures. KV comparison is against separate sequential engine execution; projected all-position K/V are compared to llama.cpp graph intermediates, not reference KV storage directly. Normal/scalar CTest **13/13**; ASan/UBSan GGUF, tensor, quant, pool and model tests passed with leak detection disabled; TSan pool stress passed. An initial ASan run caught an out-of-bounds access in the newly added **test** (job count could exceed its vector length); it was fixed, and the final sanitizer runs above passed. These tests do not cover every model or thread schedule.

## Pool dispatch and end-to-end comparison

Two-vCPU shared Intel VM, GCC Release. Diagnostic no-op 2-thread dispatch median was **53.17 µs** sleeping vs **2.50 µs** with 512 spin iterations (9 samples of 2,000 calls; final spin sample was noisy). This is the instrumentation floor for that microbenchmark, not a claim that all model waits cost 53 µs. Results on real models were mixed and order-sensitive; 512 stays opt-in. For example, separate alternating-order runs with 8 pairs, TinyLlama Flash-off 32/16, engine prefill/decode16 ms were sleep **12.954/35.822**, spin **9.156/30.279**, spin **9.132/29.245**, sleep **10.223/29.078**. No independent-pair claim or causal attribution should be drawn from those separate runs. Scratch/cache results were similarly noisy and not isolated from metadata changes.

Latest 12-pair matched reference comparisons, pool spin 512, FP32 activations, quantized weights, 32 prefill/16 decode, requested/actual context 256, F32 stored KV; **engine / pinned llama.cpp milliseconds**:

| Model | Reference Flash | Prefill | Decode 16 |
|---|---|---:|---:|
| TinyLlama | on | 11.179 / 5.585 | 34.764 / 22.741 |
| TinyLlama | off | 9.760 / 11.271 | 37.448 / 22.714 |
| Tiny-LLM | on | 2.522 / 0.979 | 10.314 / 7.044 |
| Tiny-LLM | off | 2.442 / 1.302 | 10.530 / 7.767 |

Reference Flash internally converts parts of F32 KV to F16, while engine attention is FP32, so this is not identical arithmetic. Only TinyLlama Flash-off prefill median is faster in this run; decode and the other medians are slower. Model, inputs, execution order, samples and variability are in `docs/evidence/run28/`; do not generalize to physical Zen 3.

## Q4_K down experiment

`gemv_q4k_q8_rows2_experimental` processes two Q4_K output rows while reusing each loaded Q8_K activation vector. It retains each row's original cached-scale AVX2 accumulation lane, FMA and offset order; randomized 1/2/3/7/8/9-row tests, 256/512/768 columns, -128 activation values and the actual TinyLlama down matrix agree exactly with the existing cached-scale kernel on this host. The kernel is a standalone experimental low-level function, **not selected by model inference**. On the real 288×768 down matrix, 50 alternating microbenchmark samples, cached reference vs rows2 median **0.03533 / 0.04056 ms** (prepacked activation, packing excluded). It regressed, so it was not promoted; no end-to-end or cross-ISA speed claim. Q8_0/Q6_K batch prototypes from RUN-027 also remain experimental/off by default after regression.

## Broader teacher-forced smoke

`ggml_flash_quality` accepts an optional bounded UTF-8 line corpus, splitting encoded lines into independent windows up to 64 tokens; it rejects non-finite logits. For a reproducible technical-text excerpt of `suggestion1.txt` (`docs/evidence/run28/corpus.txt`, SHA256 `120b7e85fe790dac27cf9348a9278722d73efdcd6dc99b67751c1b6675bdfd12`), TinyLlama produced 39 windows, 822 input tokens and 783 scored next-token positions. This is wider than the previous four passages but is not a representative held-out corpus.

Engine FP32 mean NLL **10.73931**. Experimental Q8 activation mean NLL **10.74565** (delta +0.00634), top-1 **738/783** vs FP32; partial ggml Q8 mean NLL **10.74082** (delta +0.00150), top-1 **726/783**. llama.cpp Flash-off mean NLL **10.74111** and top-1 **724/783** against engine FP32; Flash-on **10.74209**, **728/783**. Original quantized weights are the same but activation policies and Flash internal precision differ; this is descriptive, not a quality approval or strict numerical parity gate. Full outputs and packing memory bytes are in the evidence directory.

## Reproduce

Build using pinned reference paths as in RUN-027, then:

```sh
cmake --build build -j 2 && ctest --test-dir build --output-on-failure
build/pool_dispatch_bench 0 && build/pool_dispatch_bench 512
build/q4k_rows2_experiment "$MODEL"
build/scalar_intermediate_llama_compare "$MODEL" "$ORACLE" --optimized --fused --spin
build/llama_compare "$MODEL" --flash --threads 2 --pool-spin 512 --prefill 32 --decode 16 --context 256 --strict-context --rounds 12
build/ggml_flash_quality "$MODEL" --no-flash docs/evidence/run28/corpus.txt
```

The connected Drive inventory contained a 90 MB Tiny-Moe GGUF, but the connector reported `file_transfer_failed`; no MoE weights were saved or tested. Do not substitute a synthetic or dense result for exact MoE parity. Remaining priorities: actual shared-weight multi-request scheduling and per-request KV; exact supported MoE router/expert execution and llama.cpp parity; faster Q8_0/Q6_K and Q4_K kernels with model-level A/B; deeper flag pruning; more independent corpus quality; real 4096-capable model and hardware validation.
