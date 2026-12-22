# Run 86: sequential CPU model validation and Q3_K/IQ4_XS fixes

## Scope and method

Downloaded one model at a time from Drive, hashed it, ran the CPU comparison, and removed its local copy before downloading the next. Drive files were not modified. Identical Drive copies with the same MD5 were treated as duplicates. The split Qwen3 model was reassembled one part at a time; each part matched Drive's MD5 and the assembled SHA-256 matched `4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`. Header-only investigations below are not full-model tests.

Same host and reference family as RUN85: shared 2-vCPU VM, pinned llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3` built with `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`; two threads, 128 forced prefix + 32 decode IDs, context 256, F32 KV, flash disabled. For each model: two warmups then four timed pairs in each of A1/B1/B2/A2 processes (Qwen3: two pairs per process); A disables automatic prefill fusion and B uses it. Table shows **B1 process medians**, not a statistical aggregate. Each process alternates the engine/reference order. Page cache, CPU scheduling, thermal state and sharing are uncontrolled; no controlled-cold test was possible. Different quantized activation arithmetic means the two engines are not precision-identical. These are small-sample diagnostics, not general production speed claims. Complete outputs, timing samples, checksums and actual arguments are in each evidence directory.

## Model sweep

| Drive file | Engine prefill ms | llama prefill ms | Engine decode ms | llama decode ms | Same-file argmax disagreements / 33 |
|---|---:|---:|---:|---:|---:|
| tinyllama-15M-stories-Q3_K_M.gguf | 35.4059 | 31.4162 | 66.4276 | 42.7955 | 2 |
| tinyllama-15M-stories-Q2_K.gguf | 364.648 | 23.5656 | 231.853 | 34.4361 | 5 |
| Tiny-LLM.Q3_K_M.gguf | 4.39445 | 1.80668 | 20.2732 | 15.2491 | 2 |
| Tiny-LLM.Q5_K_S.gguf | 20.8596 | 2.62215 | 32.5802 | 18.2072 | 2 |
| Tiny-LLM.Q3_K_L.gguf | 20.2114 | 2.41277 | 33.8087 | 19.1991 | 2 |
| Tiny-LLM.Q2_K.gguf | 22.0098 | 2.02341 | 33.2129 | 17.2992 | 6 |
| Tiny-LLM.Q3_K_S.gguf | 22.2544 | 2.10919 | 31.9294 | 17.1349 | 6 |
| Tiny-LLM.IQ4_XS.gguf | 17.5793 | 1.93019 | 30.3625 | 16.8998 | 2 |
| Tiny-LLM.Q4_K_M.gguf | 5.87548 | 2.26862 | 30.1647 | 19.0824 | 1 |
| Tiny-LLM.Q4_K_S.gguf | 5.20255 | 2.19321 | 23.0873 | 17.5016 | 1 |
| Tiny-LLM.Q6_K.gguf | 6.01352 | 1.92611 | 27.7849 | 16.6631 | 2 |
| Tiny-LLM.Q5_K_M.gguf | 5.43068 | 2.26079 | 27.8953 | 17.6867 | 2 |
| Tiny-Moe.Q4_K_M.gguf | 960.375 | 341.173 | 1339.31 | 170.345 | 0 |
| qwen3.gguf | 1517.59 | 979.818 | 3663.95 | 885.71 | 0 |

TinyLlama Q2_K's sweep measurement was **before** the Q3_K optimization below; the dedicated controlled before/after experiment provides the post-change result. Tiny-LLM Q2_K and Q3_K_S entries are post-change; other entries use earlier builds but their tensors do not use Q3_K, except the unsupported BitNet file. The Tiny-MoE original `auto-correct` failed because the test mistakenly treated MoE's own traced FFN scope as dense auto-fusion. After correcting the test, all 15/16/17/128-prefill plus 32-decode comparisons passed with byte-identical tested outputs; see `tiny-moe/auto-correct-fixed.stdout`. The failed original is retained as evidence. Qwen3 auto-off vs auto-default passed the same test, but its restricted MoE architecture does not use dense auto-fusion. These tests do not establish quantized llama.cpp parity.

## Implemented fixes

* **Q3_K redundant work:** hoist six-bit scale and lane/mask calculations once per group of 16, preserving FP32 element accumulation order. On TinyLlama Q2_K, separate original/candidate binaries alternated A1/B1/B2/A2 with six measured pairs per process. Prefill medians were **358.48 / 147.03 / 150.04 / 379.69 ms**, decode medians **224.47 / 116.11 / 117.23 / 238.68 ms**. A 32-position continuous decode logit dump was byte-identical (SHA-256 `551d2a0ea4bf96fa1db0495760fa619d55e494e6d7980fd7780c4a7feba7e6b9` for both). Same-file quantized reference still had five argmax differences. More random multi-row/block signed, zero and subnormal-scale tests compare exactly against the earlier scalar formula. Raw comparisons: `q3-optimized/`.
* **IQ4_XS compatibility:** validate type 23 as 256 values / 136 bytes per block, implement FP32 scalar dequantization, GEMV, row read and aligned column slices, and add GGUF extent/overlap, random packing, and matrix tests. The previously rejected Tiny-LLM IQ4_XS model now runs: `model_tensor_llama_compare` checked nine tensors against ggml (three rows per tensor and GEMV), and the independent ggml-dequantized F32 oracle checked all decoded matrix values and 23 intermediate workloads, **1,735,744** observed stage values, max absolute error `3.43323e-5`, zero tolerance failures. Its same-file quantized reference still had two argmax disagreements. The new path is scalar and not a speed claim.
* **MoE test correction:** recognize that the MoE FFN trace is not evidence that dense automatic FFN scheduling was enabled. Auto-vs-off logits are still checked; the dense trace assertion remains for dense Llama.

## Unsupported, blocked and not claimed

* **BitNet SmolLM Q3_K_M and Q8_0:** GGUF inspection succeeded but engine loading failed with missing `blk.0.attn_norm.weight`; their graph/tensor layout is not implemented. These are not benchmark results.
* **Falcon-H1 Tiny Coder Q4_K_M:** inspection succeeded but engine rejected `falcon-h1` hybrid architecture. No engine benchmark.
* **Qwen3.5 0.8B and Ternary Bonsai 2B split models:** inspected only the first shard's GGUF metadata (MD5 respectively `2e6be46f6c8281f81a20d91de876a0ac` and `4530e23270a6d107055c56fb89b86d70`). Both declare `qwen35`, which the engine does not implement. Shards were not assembled or benchmarked; these partial probes do not validate complete files or imply ternary-format support.
* **SmolLM-135M Q8_0 (144,811,552 bytes), Qwen2.5 MoE (1,179,606,752 bytes), and the unsplit Bonsai file (429,183,456 bytes):** not downloaded or tested because the Drive connector has a 100 MiB per-file download limit. The Bonsai split file above was separately probed. No result is claimed. Duplicates were not rerun.
* **Quantized-reference mismatches remain unresolved.** Different activation policies are a suspected contributor, but not a proven complete explanation. Matching a separately dequantized FP32 oracle does not imply exact same-file quantized llama.cpp output. There is no claim of beating llama.cpp at inference or of completing unsupported architectures.

## Verification and reproducibility

Release CTest **22/22**, selected forced-scalar tests **4/4**, selected ASan/UBSan tests **4/4** (`detect_leaks=0`); see root `ctest-*` evidence. `tools/run_cpu_model_trial.py MODEL LABEL` captures hashes, raw logs, exit codes and process order; it neither fetches nor removes any files and exits nonzero on a failed run or changed hash. Models, reference checkout, F32 oracle and binaries are not committed. Build with pinned llama.cpp as in RUN85; use `--rounds 2` for the Qwen3 sweep. These tests and measurements are limited to the recorded configurations.
