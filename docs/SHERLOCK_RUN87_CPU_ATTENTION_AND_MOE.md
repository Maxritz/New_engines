# Run 87: CPU attention and two-expert decoding

## Changes

* The existing **opt-in** tiled causal online-softmax attention now uses the same AVX2 double-precision Q·K kernel as strided attention on supported x86 CPUs (scalar elsewhere). This is a CPU online/tiled algorithm, **not** a GPU FlashAttention implementation. It does not change the default attention selection.
* With exactly two selected experts, one token, two CPU threads, resident weights, and no partial-expert split, compute each independent expert in parallel. Preserve the expert kernels and the order in which the two weighted results are added. Other counts, thread counts, file-backed experts, split experts, and batch sizes keep their existing paths. No claim is made for general MoE scheduling.

## Validation

* Release CTest 21/21; scalar ops/model 2/2; ASan+UBSan ops/model 2/2 (`detect_leaks=0`). Synthetic tests compare serial/parallel two-expert logits and KV across resets and prefill/decode, and tiled attention against strided reference at tile boundaries, extreme scores, nonzero prefixes, and SIMD/tail widths.
* Real Tiny-Moe Q4_K_M, same exact file on both binaries: 16 forced decode positions and all vocabulary logits at every position were **byte-identical** across all four process runs. SHA-256 `fe9f889e08f3fdbb894ea057babef020b888e70210f8ad40f85a9352ea0cc062`. Model SHA-256 is recorded before/after in `evidence/run87/model-hash.txt`.
* Real TinyLlama Q3_K_M: strided and tiled prefill logits plus 8 following decode logits, 15/16/33/128 prompt lengths and prefix 0/7, **15,232,000 values**, max observed absolute difference 0, gate `0.0005 + 0.0002*abs(reference)`. This compares the two engine attention paths, not llama.cpp. See `tiled_attention_model_test` and evidence.

## Measurement

Two-thread Tiny-Moe Q4_K_M, CPU-only resident weights, 16 forced serial decode tokens from empty KV, one warmup and six samples in each separate process, A=old B=new A1/B1/B2/A2: median total times **791.62 / 484.80 / 525.97 / 793.18 ms**. Raw samples and full-logit hashes in `evidence/run87/`. The shared two-vCPU VM and background work were uncontrolled; there was considerable variation (especially B2), so this indicates a gain for this specific workload, not universal speedup or llama.cpp parity. This does not test prefill, offload, or larger expert counts. Compile `bench/moe_single_decode_bench.cpp` against separately built original and candidate engine libraries to repeat.

Single-thread synthetic tiled-attention probe, 256 queries, prefix 32, width 128, three timed repetitions per process, A1/B1/B2/A2 median **6.840 / 3.579 / 2.734 / 4.329 ms**. CPU scheduling was uncontrolled, measurements are short and noisy, and results don't establish end-to-end speedup. See all widths in `attention-{A1,B1,B2,A2}.txt` and the reproducible `attention_tiled_probe` target.

Drive originals were not changed; each local model was removed after its test and before the next model was downloaded.

## Remaining work

This does **not** implement BitNet, Falcon-H1, Qwen3.5, Bonsai, or their architecture-specific weight formats and hybrid state. Those models remain unsupported. Neither native MTP nor full GPU FlashAttention is implemented here. Same-file quantized llama.cpp output mismatches remain unresolved; a broader CPU MoE performance gap also remains. All require separate graph-level implementations and reference validation; accepting metadata without executing the correct model would be unsafe.
