# RUN-048: Qwen3 MoE token-ID forward support

## Outcome and scope

The CPU forward engine now accepts the **restricted `qwen3moe` GGUF architecture** exercised by the user's Qwen3-0.6B-MoE-A0.5B Q4_K_M model. This is model-forward support for externally supplied token IDs, not complete Qwen chat/text support. The included tokenizer handles Llama SPM, **not** Qwen's GPT-2/Qwen2 pre-tokenization, byte-level BPE, special tokens or chat template. Callers need a separately validated tokenizer and generation/stop logic; no quality or chat capability is claimed here. Unsupported Qwen-specific metadata, tensor/bias variants, partial/scaled RoPE and unsupported weight types fail closed. This is not support for all Qwen families, Qwen3.5 hybrid models, or arbitrary Qwen3 MoE variants.

Changes in `src/llama_model.cpp`:

* Read `qwen3moe.*` architecture dimensions, expert count/used and expert FFN width; explicitly allowlist semantic metadata and validate shapes, counts, context, supported full-head RoPE and equal K/V head widths. Other tensors and unfamiliar architecture-specific metadata reject.
* Separate embedding width from query/attention width and KV width throughout single decode, layer-major prefill, tiled attention and continuous batching. This model uses embedding 1,024, 16 query heads of 128 dimensions (query width 2,048), eight KV heads of 128, and attention output projection 2,048→1,024.
* Load per-head Q and K norm weights and apply RMSNorm before **NeoX-style** RoPE for Qwen3 MoE; existing Llama continues using interleaved RoPE. Existing softmax top-k normalized expert execution is reused. The checked model has 32 experts, 16 used, width 96 per expert, and 28 layers.
* The default FP32-activation/all-logits path is unchanged in precision, and no approximate features were silently enabled. Existing tokenizer rejects the Qwen vocabulary instead of silently applying SPM.

The Qwen model declares 40,960 context tokens; that is metadata, not proof of long-context quality or performance. Tests below use at most 17 positions. `LlamaModel` retains its historical name and API.

## Fixture and validation

Drive provided five numbered parts. Their SHA-256 values match the split metadata and the concatenated 416,548,640-byte model hashes to **`4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`**. The downloaded parts, reassembled GGUF and generated F32 oracle live under ignored `build/models/`; they are not committed or guaranteed to persist across sandboxes. [Part hashes](evidence/run48/part-hashes.txt); [metadata/tensor inspection](evidence/run48/gguf-inspect.txt).

* Independent oracle: pinned llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, a separate F32 GGUF dequantized from this model with pinned ggml, F32 KV, Flash off. Two threads, 20 interleaved steps with sequence join/remove/rejoin and up to eight sequences: **19,751,680 logits**, max absolute error **1.90735e-5**, **0 failures** with tolerance `0.0005 + 0.0002*abs(reference)`. [Raw](evidence/run48/f32-oracle.txt). Engine FP32 activations and original quantized weights are compared to reference dequantized weights and F32 arithmetic; this is not quantized llama.cpp's usual arithmetic path.
* Independent prefill/continuation: lengths 2, 8 and 16, each at empty prefix and after one decoded token, with both strided and tiled online attention. **30 compared outputs, 4,558,080 logits**, max absolute **1.00136e-5**, zero tolerance failures. [Raw](evidence/run48/prefill-oracle.txt). The optional test is `tests/qwen3_moe_prefill_compare.cpp` and needs separately built reference libraries/F32 fixture.
* Synthetic two-layer Qwen3 MoE fixtures exercise unequal embedding/query widths, normalized Q/K, NeoX RoPE, both attention modes, nonempty-prefix prefill, dense-vs-sequential logits/KV, continuous sequence lifecycle, speculative greedy primitive and unknown semantic metadata rejection. Release CTest **13/13**; forced-scalar and ASan+UBSan model tests **1/1** each (leak detection disabled). These do not prove all shapes, allocator failures or model families. Logs: [Release](evidence/run48/ctest.txt), [scalar](evidence/run48/scalar.txt), [ASan](evidence/run48/asan.txt).
* Regression: prior Tiny-LLM Llama packed-path oracle **4,160,000 logits, 1.43051e-5 max abs, zero failures**. [Raw](evidence/run48/llama-oracle.txt). The revised `tests/make_reference_f32.py` streams F32 tensor outputs rather than retaining all F32 tensors in RAM; its Tiny-LLM output was byte-identical to the prior converter. It still reads the input file into memory and supports only documented formats.

## Larger-model speed comparison — baseline only

A short check on the shared two-vCPU Intel Xeon VM used the same Qwen quantized model, four independent sequences × **4** teacher-forced decode ticks, all logits requested, FP32 KV, two threads, three measured rounds after one warmup. Model load/reset excluded. In one process with rotating order, engine batched median **634.983 ms**, pinned quantized llama.cpp (Flash off) **352.153 ms**, engine serial **1,548.92 ms**. Engine is about **80% slower** than this reference in this short test. [Raw](evidence/run48/benchmark-short.txt).

These are whole 16-token-step workload times, not one-token latency. Quantized llama.cpp may quantize activations internally while this engine uses FP32 activations, and output handling differs; this is not a same-arithmetic benchmark. Samples and single shared VM/process are insufficient to generalize. A full 4×32 comparison was started but stopped before completion due to its runtime; no result is claimed. The existing Q8_0 packed-head layout cannot be enabled for this model's tied Q6_K embedding/head. No <10 ms or faster-than-llama.cpp result was achieved. There is substantial head/FFN/MoE work left.

## Reproduction

Obtain and verify all five original parts, concatenate in numeric order to a local ignored model path, and verify the model SHA-256 above. Build this project in Release with `GGML_REF_LIBDIR` and `LLAMA_REF_SOURCE` pointing to a matching pinned llama.cpp build. Generate the F32 copy using `python3 tests/make_reference_f32.py INPUT OUTPUT /path/to/libggml-base.so`. Run:

```
LD_LIBRARY_PATH=REFERENCE_LIB_DIR continuous_llama_compare INPUT F32_ORACLE --threads 2
LD_LIBRARY_PATH=REFERENCE_LIB_DIR qwen3_moe_prefill_compare INPUT F32_ORACLE
LD_LIBRARY_PATH=REFERENCE_LIB_DIR continuous_llama_bench INPUT --no-flash --ticks 4 --rounds 3 --warmup 1
```

The new benchmark length/round controls default to the original 32 ticks, 12 rounds, 2 warmups. Generated multi-gigabyte weights and downloaded pieces are intentionally excluded from Git and snapshots.

## Remaining

Qwen text/tokenizer and chat integration, broader Qwen variant compatibility and independent validation, actual generated-text quality, native long-context serving, dense-vs-sparse head/FFN experiments on this model, physical target hardware measurements and performance optimization are unfinished. Previous RUN-047 speculative verifier remains serial over draft positions; it was not made into a parallel speculative generation engine here. No top-k-only API was added.
