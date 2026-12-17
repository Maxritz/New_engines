# RUN-027 — all-position gates and FP32 CPU kernels

## Status

This is partial progress, **not** completion of the six requested tracks. FP32 prefill now selects a four-token AVX2/FMA matrix-matrix tile, and FP32 single-vector projections use an AVX2/FMA kernel on supported x86 CPUs. Both retain a scalar fallback. Experimental Q8_0/Q6_K weight-format four-token GEMM exists behind `ENGINE_EXPERIMENTAL_DEQUANT_GEMM=ON` (default OFF): its measured model prefill regressed, so it was not promoted. Activation arithmetic stays FP32 in both cases.

Continuous multi-request batching and MoE model support are **not implemented**. The existing restricted model still has one sequence per instance; do not confuse vector batching across prefill tokens with continuous request batching. Approximate expert folding and speculative execution remain unimplemented. No representative corpus quality or 4096-context test is claimed. FP32 activation reference remains the default.

## Correctness gates

The tensor observer can opt into all-token prefill stages. The llama.cpp callback requests logits for every input position, avoiding last-layer graph pruning; it compares all tokens for the 12 named layer stages, final-position final norm/output and returned logits. Also, each token's *sequential engine decode* logits are checked against the corresponding reference logits; full intermediate comparisons cover actual batched prefill execution. The current prefill API still returns only the final token's logits.

`copy_kv_cache` copies committed token-major K/V for diagnostics. After every case and every layer, actual prefill/decode KV is checked against a separate sequential execution of the same engine; it is **not a direct read of llama.cpp's KV allocation**. The captured K/V projections are independently compared to llama.cpp intermediate nodes for all positions. Fused prefill and fused decode now preserve pre-activation FFN gate values for the observer without modifying the math; an explicit `--fused` check uses two engine threads. Observer capture allocates and copies data and must not be used for timing.

Each run verifies every 2-D engine weight against the corresponding F32 oracle matrix element, decoded independently by the engine and the reference conversion tool. That tool uses pinned ggml's dequantizer; this tests engine row decoding against it, not independent verification of ggml itself. A deliberate embedding change fails immediately. The oracle and tests do not yet cover arbitrary models, all optimizer settings, or model quality on a representative corpus.

Pinned llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, Flash off, F32 KV, `atol=0.0005`, `rtol=0.0002`, 23 cases including prefill lengths 2/3/8/16/32/48/60 and a mixed existing prefix. Scalar gate, original quantized weights or F32 weights against equivalent F32 oracle:

| Model | Each weight values | Each observed tensor values | Maximum absolute difference | Failures |
|---|---:|---:|---:|---:|
| TinyLlama | 15,187,968 | 7,087,840 | 0.0000706 | 0 |
| Tiny-LLM | 12,988,416 | 1,735,744 | 0.0000268 | 0 |

Default optimized and explicit fused optimized tests pass for original and F32 weights in both models. Fused maximum errors: TinyLlama 0.0000573, Tiny-LLM 0.00000954. KV and per-position logits are additional checks, not included in the tensor-value counts. FP32 kernels have randomized row/column/token tail tests versus double accumulation; quantized experimental kernels have randomized Q8_0/Q6_K matrix and token tails. Full normal and scalar CTests 13/13; ASan/UBSan fixture and tensor tests pass with `detect_leaks=0` (no leak claim).

## Sherlock measurements

Hardware: two-vCPU Intel Xeon VM, GCC Release, shared and noisy, native pinned llama.cpp CPU, two threads, 32 prefill and 16 decode tokens, strict context 256, F32 stored KV, alternating execution order, two warmups. Reference Flash-on may internally convert K/V to F16; engine remains FP32. Below are medians in **milliseconds, engine / llama.cpp**; original quantized weights use FP32 activations. All samples and paired diagnostics are in `docs/evidence/run27/`.

| Weights / model | Reference Flash | Prefill | Decode 16 |
|---|---|---:|---:|
| F32 TinyLlama | On | 11.874 / 7.383 | 55.631 / 61.241 |
| F32 TinyLlama | Off | 12.198 / 14.156 | 59.865 / 61.697 |
| F32 Tiny-LLM | On | 2.913 / 1.595 | 14.073 / 12.955 |
| F32 Tiny-LLM | Off | 2.818 / 2.108 | 18.638 / 16.708 |
| Original TinyLlama | On | 10.308 / 5.595 | 30.382 / 20.764 |
| Original TinyLlama | Off | 11.612 / 11.038 | 31.544 / 18.480 |
| Original Tiny-LLM | On | 3.046 / 1.120 | 13.114 / 8.622 |
| Original Tiny-LLM | Off | 3.520 / 1.749 | 15.246 / 9.097 |

Ten pairs. Separate pre-change six-pair F32 TinyLlama runs were Flash on **122.206 / 8.336 ms prefill, 213.413 / 64.653 ms decode**, and off **117.605 / 13.630, 207.637 / 63.973**. This is a large engine improvement, but the before/after measurements were not interleaved: host drift can affect the exact gain. An initial post-change benchmark run overlapped a parallel build and is deliberately discarded. TinyLlama F32 decode medians are faster than reference in these runs, but sample overlap, VM noise, differing Flash precision, and only two small models mean this is not a universal win. Quantized default remains generally slower.

Hypothesis: repeated F32 GEMV caused the observed F32 prefill gap. The dispatch trap confirms all 42 observed TinyLlama F32 layer projections now use batched tiles at 32 tokens, versus zero before. This establishes a dispatch change, not a hardware-counter attribution of the entire speedup. FP32 vector decode previously decoded individual byte-backed floats in the inner loop; the new SIMD kernel uses byte-safe vector loads and separate accumulation chains. It also improves the final vocabulary projection after prefill, so prefill timings include both changes.

For the Q8_0/Q6_K experimental path, block dequantization occurs once per four-token tile and is reused for all four token dots; no persistent packed weight copy is kept. Despite eliminating the diagnostic GEMV fallback, three alternating-order Tiny-LLM Flash-off model runs reported default / experimental prefill medians **2.564 / 4.859**, **2.768 / 4.822**, **2.647 / 4.742 ms**. These independent process runs are not formal paired per-round statistics, but consistently disfavor the experimental approach; scalar dequantization and scratch traffic are plausible contributors, not separately attributed. Consequently the default still falls back for these formats. A faster vectorized decode/packing strategy is needed; the audit passing alone is not an optimization.

## Reproduce

```sh
# CMake >= 3.16 and locally built pinned llama.cpp CPU libraries required
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_REF_SOURCE="$REFSRC" -DGGML_REF_LIBDIR="$REFLIB"
cmake --build build -j 2
ctest --test-dir build --output-on-failure
cmake -S . -B build/scalar -DCMAKE_BUILD_TYPE=Release -DENGINE_FORCE_SCALAR=ON -DLLAMA_REF_SOURCE="$REFSRC" -DGGML_REF_LIBDIR="$REFLIB"
cmake --build build/scalar --target scalar_intermediate_llama_compare -j 2
python3 tests/make_reference_f32.py "$MODEL" "$ORACLE" "$REFLIB/libggml-base.so"
build/scalar/scalar_intermediate_llama_compare "$MODEL" "$ORACLE"
build/scalar_intermediate_llama_compare "$MODEL" "$ORACLE" --optimized --fused
build/llama_compare "$MODEL" --flash --threads 2 --prefill 32 --decode 16 --context 256 --strict-context --rounds 10
# Repeat with --no-flash. Experimental Q8_0/Q6_K GEMM build:
cmake -S . -B build/experiment -DCMAKE_BUILD_TYPE=Release -DENGINE_EXPERIMENTAL_DEQUANT_GEMM=ON -DENGINE_BATCH_AUDIT=ON
```

Models, locally generated F32 oracles, and reference libraries are not bundled. User-provided models may have different context limits, tensor formats, and hardware support. See RUN-026 for hashes and model details.

## Remaining work

1. Test additional optimized flags, direct llama.cpp KV and actual all-position batched logits, and larger/representative models and quality corpora.
2. Replace experimental block-dequant Q8_0/Q6_K GEMM with a genuinely faster format-aware tile; compare packing cost and memory, not just dispatch counts.
3. Continue measured quantized decode/head/FFN and dispatch tuning against llama.cpp.
4. Build actual continuous batching: shared immutable model weights, independent request KV/positions, batched cross-request projections, lifecycle, cancellation and parity tests.
5. Implement an exact supported MoE architecture, routing and expert execution and compare against llama.cpp before any approximation.
6. Reassess experimental activation Q8 and attention one variable at a time, including full-model quality, memory and setup costs. Acquire a compatible 4096-context model and physical Zen 3 measurements.
