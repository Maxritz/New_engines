# RUN-067: Q4_K one- and two-token projection

## Change

The AVX2/FMA/F16C Q4_K one- and two-token GEMV kernels now reuse each 32-byte packed weight group across its low- and high-nibble subgroups, as RUN-066 already did for the four-token kernel. The group/FMA/reduction order remains unchanged. Non-F16C, scalar, four-token, and other-format implementations are unchanged. Weights remain Q4_K and activations remain FP32; no approximation was introduced. The 3-token batch path benefits indirectly because it dispatches a two-token tile and a single-token GEMV. Shapes other than the measured Qwen expert matrices may behave differently.

## Microbenchmark

`expert_projection_profile` uses block-0 Qwen expert weights and synthetic deterministic FP32 inputs. It measures one thread, one warmup and six measured rounds of 160 calls, first repeatedly using one expert (hot) then rotating through experts. Rotation is not a controlled cache flush. Two baseline and two candidate processes ran in B/C/C/B order on the shared two-vCPU Intel Xeon KVM. Values below are medians of process medians, microseconds per **gate** projection (`evidence/run67/projection-pairs.txt`):

| Tokens | Hot baseline | Hot candidate | Rotating baseline | Rotating candidate |
|---|---:|---:|---:|---:|
| 1 | 13.664 | 12.408 | 13.857 | 12.512 |
| 2 | 16.097 | 14.852 | 16.373 | 15.164 |
| 3 | 29.691 | 27.426 | 30.272 | 27.996 |
| 4, unchanged control | 19.017 | 19.267 | 19.442 | 19.686 |

These limited synthetic-input microbenchmarks support a local improvement for the tested shapes; they are not model-level timings or a general CPU claim. Up-projection and Q8 down-projection samples are in the same raw log.

## End-to-end comparison

Same Qwen3 0.6B MoE Q4_K_M (SHA-256 `4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`), four streams × four ticks, two threads, full logits, FP32 activations and KV as RUN-066. `moe_schedule_bench` excludes model load, reset and output hashing. Each process has one warmup and seven measured rounds; process orders B/C/C/B then C/B/B/C. Process medians:

* Baseline: **365.653, 368.508, 343.643, 363.698 ms**.
* Candidate: **352.259, 358.838, 375.225, 350.920 ms**.

The median of process medians is **364.676 vs 355.549 ms**, about **2.5% lower**, but samples and process medians overlap considerably and one candidate process was slower than both neighboring baselines. This small shared-host trial does **not** establish a reliable end-to-end gain. Raw rounds: `moe-trial.txt`, `moe-repeat.txt`. This is not target Zen 3, and no same-session llama.cpp comparison was run; the 50 ms goal remains unmet.

## Correctness and tests

The fixed full-workload baseline/candidate output dumps matched byte-for-byte (9,723,904 bytes, SHA-256 `864fcdee451c48424bfbde8b60fb833b330ad8dc01f5f2d5ac3434df34f5665e`; `full-logit-sha256.txt`). This covers only the fixed workload. A separate deterministic randomized finite-scale corpus compared original and candidate Q4_K one-/two-token GEMV output **bytes** on the current x86 host: 34,560 bytes, SHA-256 `1ef7bb2b7e5456e54d5a89af4c50c9d40c7cc92dcb2c1fcaf31d308639a4f22b` for each. It includes unaligned weights, 1/3/8/96 rows, 1/3/4/9 blocks and signed-zero/subnormal/finite half scales. The generator is `bench/q4_gemv_corpus.cpp`; the baseline source was the unmodified `src/quant.cpp` at commit `5e4e761c00b03ac12dd82f185a62f170bb2148ea`, compiled with `src/cpu.cpp` and the generator using `g++ -O3 -std=c++17 -Iinclude`. Each executable's stdout is a binary corpus suitable for `cmp`. See `randomized-baseline-sha256.txt`.

Added automated two-token-versus-single-token comparisons and independent dequantized FP64 dot-product checks across random finite Q4_K data. Release CTest **18/18**, forced-scalar tensor/model/quant **3/3**, ASan/UBSan model/quant **2/2** (leak detection disabled). Tests and corpus do not establish correctness for all non-finite weights, FP environments or architectures. Logs are under `evidence/run67/`.

Real speculative speedup, full multimodal/chat/tool integration and comprehensive pruning are also still open. No progress on those goals is claimed here.
