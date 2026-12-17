# RUN-040: direct packed-head output and remaining work

## Change

For continuous decode with four FP32-activation sequences, no tensor observer, and a prepared Q8_0 FP32 head on AVX2/FMA/F16C, the existing packed head kernel now writes directly into the four result vectors. This removes the intermediate flat-logit write/read and copy, while retaining the finite-value check, exception rollback, token order, and the same packed arithmetic. An observer still selects the existing flat-buffer path, preserving its borrowed contiguous logits callback. All other shapes, precisions, formats and CPUs retain their prior paths. No approximate arithmetic or new tuning switch was introduced. The prepared layout still costs 6,528,000 bytes on this fixture; its setup is excluded from the timings below.

The lower-level scattered-output primitive requires four nonoverlapping output slices, just like the existing strided primitive requires nonoverlapping input/output. Bounds and null checks are retained; unsupported kernels return false without writing. Tensor tests cover tails, subranges, zero length, sentinels and comparison against the existing matrix batch operation. The real-model comparator also checks every direct packed output bit-for-bit against the same packed path with a no-op observer (which forces the old flat output), in addition to its tolerance comparison against the unpacked head.

## Measurements

Shared 2-vCPU Intel Xeon VM, Tiny-LLM Q4_K_M, two threads, four sequences × 32 ticks, context 256, FP32 activations and KV, all logits returned, packed head enabled. Eight alternating-order process pairs, each with five untraced samples interspersed with trace rounds. Median of per-process untraced medians: **29.760 → 28.601 ms**; median paired difference **−1.038 ms**, candidate faster in 7/8 pairs. This is noisy and workload-specific, not a controlled physical-host result. Raw samples and trace data: `evidence/run40/direct-output-pairs.txt`. Timings in different runs cannot be compared as controlled pairs.

The under-10-ms goal is **not achieved**: the candidate median remains about 2.86 times the target on this fixture and host. This optimization reduces residual memory traffic; it does not address the dominant matrix work. It is not evidence that any of the remaining methods will reach the target. RUN-039's head-only lower-bound illustration and its rejected precision-changing Q8 activation experiment remain relevant.

## Validation and limits

* Release CTest 11/11; forced-scalar tensor/model 2/2; ASan+UBSan tensor/model 2/2 and real model comparator passed (leak detection disabled). Evidence is in `evidence/run40/`.
* Real-model four-sequence 32-tick comparison: 4,096,000 direct versus observer-path packed logits bit-identical; unpacked vs packed max absolute difference 8.58307e-6, 128/128 top-1 agreement. This is a deterministic fixture, not a corpus quality study. Existing independent llama.cpp reference measurements predate this change; no new independent oracle was run here.
* ASan covered this real-model comparator. This change was not run under TSan; physical Zen 3/ARM and non-F16C AVX2 were not available. The previously tested observer-based NaN injection uses the fallback path; direct-path fault injection is not separately demonstrated.

## Outstanding work, not completed

The request to implement *all* pending items exceeds what this run established. Retained controls and their interactions still need a comprehensive cross-workload and cross-CPU evidence matrix before pruning; prior inventory/dispositions are in RUN-034. Exact head layout/kernel exploration, non-head scheduling and FFN work, and independent full-model oracle and longer-context tests remain open. A gain in an isolated kernel must be measured end-to-end and checked against the existing precision contract before inclusion. Allocation-failure injection, broader MoE fixtures and actual physical target validation remain open. GPU/NVMe and ARM-specific research ideas require appropriate hardware/backends; no such result is claimed here. More aggressive activation quantization changed top-1 in RUN-039 and remains excluded from the FP32 path.
