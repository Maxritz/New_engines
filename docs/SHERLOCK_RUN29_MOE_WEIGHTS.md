# RUN-029 — Tiny-MoE acquisition and expert weight gate

The retry succeeded. `Tiny-Moe.Q4_K_M.gguf` is 90,008,224 bytes; MD5 `42686b875636d57e93d1b4d5c11ddcbe`, SHA-256 `c70f8bce32ee5fba3c78e176313579dc21f68ef5c4379929e06f521be9c70cb2`. The MD5 matches Drive metadata. The model is local and ignored by Git. GGUF metadata reports Llama, 12 layers, width 768, FFN 2048, two experts both used, and training context **2048**, not 4096. Its expert gate/up/down tensors are 3-D; the router is F32. These metadata are not independent proof of training history.

Extended the optional ggml tensor gate to flatten 3-D expert planes without changing bytes, support Q6_K and F32, and verify three rows per expert and corresponding FP32-input GEMV against pinned ggml dequantization and a double dot (F32 rows copied directly). This checks 98 tensors, including 36 expert tensors and 72 expert planes, but only three rows per plane and only one input vector. It does not establish routing, full expert outputs, all-weight parity, model logits, or MoE inference. No model inference support was added; the loader still explicitly rejects MoE. Regular optimized CTest passed 13/13. Raw output is in `docs/evidence/run29/`.

Reproduce against independently built llama.cpp at commit `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_REF_LIBDIR=/path/to/llama-build/bin
cmake --build build --target model_tensor_llama_compare
build/model_tensor_llama_compare /path/to/Tiny-Moe.Q4_K_M.gguf
```

A Drive download attempt for `smollm-135m-instruct-add-basics-q8_0.gguf` (144,811,552 bytes) was rejected by the connector's 100 MiB per-file workspace transfer limit. Its context/architecture were not inspected, so it is not established as a valid 4096-context candidate. Drive link: https://drive.google.com/file/d/1fjBIlEOZlZujEfS4EgcQQ6tThlD_5Yr9/view

This run does not implement continuous batching, exact MoE routing, new fast Q8_0/Q6_K kernels or comprehensive flag pruning; nor does it benchmark engine versus llama.cpp on this unsupported model. The earlier dense comparative results and caveats remain in RUN-028. No physical Zen 3 or trained-4096 model result is claimed.
