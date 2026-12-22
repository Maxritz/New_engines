# Run 88: explicit llama.cpp compatibility backend

## What this is

`engine::LlamaCompat` is an **opt-in external llama.cpp backend**, not a native implementation of the BitNet, Falcon-H1 or Qwen3.5 graphs. It can load and execute model families and GGUF tensor types supported by the linked llama.cpp. It offers one sequence, token-ID prefill, one-token decode, last-token logits and full reset. It does **not** implement the native engine's tokenizer, multiple sequences, snapshots, speculative decoding, weight allocation limits, or expert offload API. Callers must select it explicitly; there is no automatic fallback and the default build is unchanged.

The test build used unmodified llama.cpp commit `de66854b32405bd7a174e32a4b7f6782cc960ed9` (Release, `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`, shared libraries). This source/build is not bundled. Builds using other commits are not verified: llama.cpp's C API changes over time. The adapter validates token IDs, context and batch size before inference and refuses further inference after a backend processing failure until reset, since partial rollback of hybrid state isn't guaranteed. Reset clears llama.cpp's entire memory, including recurrent state.

CPU is default. GPU layer offload and FlashAttention are explicit options passed to the external library, and GPU layer requests fail if the library reports no GPU offload. **No GPU device or GPU-enabled reference build was available here**; these options have not been validated, do not prove that GPU FlashAttention ran, and are not a native GPU kernel.

## Real-file CPU checks

Direct llama.cpp calls and the adapter used two separate contexts with the same library, CPU threads=2, F32 KV, FlashAttention disabled, context 64, batch 32. Tested seven-token prefill, eight forced decode calls, one more token, reset and replay, comparing every returned logit. This is an adapter integration/sequence-state test against the library the adapter calls, **not an independent numerical oracle or proof of model quality**.

| Drive model | Result | Logit values | Max absolute difference |
|---|---|---:|---:|
| Falcon-H1 Tiny Coder Q4_K_M | ran via compatibility backend | 655,360 | 0 |
| Qwen3.5-0.8B Q8_0 | ran via compatibility backend | 4,966,400 | 0 |
| Ternary Bonsai 2-2B PTQ1_0 | ran via compatibility backend | 4,966,400 | 0 |
| Tiny-LLM Q4_K_M (expanded context-limit test) | ran via compatibility backend | 768,000 | 0 |
| Bitnet-SmolLM-135M Q8_0 | rejected by both native engine and llama.cpp | — | — |

The Bitnet-SmolLM file declares `general.architecture=llama`; the actual failure from llama.cpp is `tensor 'blk.0.attn_norm.weight' not found`. That file cannot be correctly repaired by inventing the missing learned weights. This does not demonstrate a valid true-BitNet GGUF on this backend; such a model still needs testing. The other model families are supported **through the specific external backend and tested files only**, not through our native forward engine. Bonsai's 151 `ptq1_0` tensors are handled by the external library.

Qwen3.5 and Bonsai were reassembled from Drive's numbered chunks, one chunk at a time, verifying each chunk's Drive MD5; the assembled Bonsai MD5 also matched its unsplit Drive original. Full-file SHA-256 before and after each trial, full outputs and build/test logs are in `docs/evidence/run88/`. Only temporary local copies were removed; Drive originals were not modified.

## CPU speed and native numerical gap

Tiny-Moe Q4_K_M, two threads, context 128, 16 forced single-token decodes from empty state, one warmup and six measured rounds per process; A=native engine, B=compatibility backend; A1/B1/B2/A2 process medians **491.86 / 91.94 / 83.06 / 483.16 ms**. This reflects **llama.cpp execution**, not an optimization to our native graph. Shared 2-vCPU VM, uncontrolled scheduling and page cache; small sample, short workload; no generalized speed claim. FlashAttention off and F32 KV for both. Each backend returned stable byte-identical outputs across its own runs.

The engines still use different quantized arithmetic: 65,536 observed native versus compatibility logits, max absolute difference `0.746307`, relative RMS `0.028057`, **1/16 argmax mismatch**. Choosing the compatibility backend produces llama.cpp outputs because it *is* llama.cpp, not because the native quantized mismatch was fixed. See `moe-parity.txt`, `moe-logit-hash.txt` and raw timings.

## Build and use

```sh
# Obtain and build an external llama.cpp checkout at the tested commit.
cmake -S /path/to/llama.cpp -B /path/to/llama-build \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF
cmake --build /path/to/llama-build --target llama -j2
cmake -S . -B build/compat -DENGINE_LLAMA_COMPAT=ON \
  -DENGINE_LLAMA_COMPAT_SOURCE=/path/to/llama.cpp \
  -DENGINE_LLAMA_COMPAT_LIBDIR=/path/to/llama-build/bin
cmake --build build/compat --target llama_compat_model_test llama_compat_decode_bench
build/compat/llama_compat_model_test /path/to/model.gguf
```

Link `engine_llama_compat` and include `engine/llama_compat.h`. The model test and benchmark are separate CLI targets and require a local model. Release CTest 22/22 and adapter options test under ASan/UBSan 1/1 passed; the external llama.cpp binary itself was not sanitizer-instrumented. The expanded model test also checks invalid tokens/batches, the configured context limit, and reset.

## Seppia review and remaining gaps

[Seppia](https://github.com/sfumato-ai/seppia) describes CUDA-focused model-specific kernels, caching and speculative execution; its published GPU numbers are external claims and cannot be compared directly to this CPU VM. Its repository advertises BUSL-1.1 terms; no Seppia code was copied. Native hybrid architectures, native BitNet, native PTQ1_0, GPU FlashAttention and native same-file quantized parity remain open. This change supplies a usable external execution path where the linked library supports the model, rather than claiming those native implementations exist.
