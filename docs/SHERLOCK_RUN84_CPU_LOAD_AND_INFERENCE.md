# Run 84: CPU loading trap and inference investigation

## Verdict and three-way debate

* **The latency engineer:** the first suspect is the 1.1-second model start. Trace the request from file inspection to tensor reads before tuning kernels. A 56-fold metadata traversal is wasted work, not model computation.
* **The kernel engineer:** startup is not decode throughput. In the 16-token trace the vocabulary head accounts for 14.41 ms and 156.7 MB of counted weights, versus roughly 2.94 ms each for gate, up, and down. Investigate the head's data layout and quantized dot products next; do not assume bytes divided by time is achieved memory bandwidth.
* **The correctness skeptic:** neither a fast loader nor synthetic kernel numbers prove we beat llama.cpp. The same model has two argmax disagreements against the reference. Fix and gate those differences, and use matched workloads, model formats, thread counts and numerical settings before making a throughput claim.

Decision: remove and test the proven load waste now. Keep head optimization as a measured next target, not a claimed victory. We tried packed head and a Q8 F16C decode path; their alternating samples overlapped, and packed head changes activation arithmetic. Neither was adopted. Reference logits parity remains an open issue.

## Trace and diagnosis

Baseline: real 15M TinyLlama GGUF (14,028,384 bytes, SHA-256 `58e4a0c44851897f4007f9c9018822348f7d74851790fa0ea1370ed82c36e003`), two threads on a shared 2-vCPU VM. Reference llama.cpp commit `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, Release, `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`. See `evidence/run84/` for raw samples and ablations. The file is not committed. Page cache and VM scheduling were uncontrolled; timings are diagnostics, not production estimates.

The original Llama constructor inspected the GGUF, then each of 56 tensor reads reinspected every descriptor and metadata value, including the tokenizer string arrays. The loader diagnostic (`loader-trap.txt`, warmup 2, four measured passes) records 56 inspections and median 1104 ms versus one inspection and 23.081 ms for the reusable validated source; both produce the same sparse checksum over 13,300,992 weight bytes. This experiment precedes the additional short-string skip optimization and its checksum samples bytes rather than proving full equality.

Separately, the 16-token instrumented trace showed head calls 16 / 14.407 ms; gate, up, and down each 96 calls / approximately 2.94 ms. Pool wait is a nested measurement (3.723 ms); instrumented scopes overlap and must not be summed as wall time. `perf` was unavailable, so cache-miss and hardware-bandwidth claims are unsupported. Full trace: `trace-before.txt`.

## Changes and controlled timings

1. `gguf::TensorFile` inspects and validates once, indexes tensor names, and reuses one stream. Individual reads retain extent, file-size, stream, and allocation-limit checks; the old standalone API remains available. Its caller must keep file contents/path immutable for its lifetime (size checks cannot detect same-size replacement) and must synchronize access. Llama loading now uses this session.
2. Short metadata skips (at most 256 bytes) use the existing buffered stream rather than a seek per tokenizer string; larger skips still seek. Bounds and stream errors are checked. Tests exercise zero, 1, 256, 257 and 8192-byte strings plus malformed/truncated inputs.

Each row below is the median of three independent processes, ordered A1/B1/B2/A2, with 128-token prefill and context 256. Load-and-init excludes tokenization, and includes initialization beyond file reads. First token was 583 in all runs.

| Experiment | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Session only: old A vs new B, ms | 1137.81 | 26.76 | 26.85 | 1141.43 |
| Buffered skips: session A vs session+skip B, ms | 29.64 | 9.14 | 9.29 | 29.05 |
| Original A vs final B, ms | 1135.73 | 8.19 | 8.71 | 1143.04 |

In a separate L1/E1/E2/L2 comparison using the same isolated harness, reference load-and-init medians were 35.28/35.94 ms and final engine medians 8.06/9.15 ms. Initialization work differs between implementations, page cache was uncontrolled, and this is one small model; it is not a universal load-speed or end-to-end inference claim. Raw `load-*`, `buffer-*`, `final-load-*`, and `reference-load-*` include all samples.

Original paired inference baseline, 128 prefill and 32 forced decode tokens over eight rounds: engine prefill 46.38 ms vs reference 29.80 ms; engine decode 80.49 ms vs reference 33.90 ms. Inference is still slower. The final reference comparison again recorded max absolute logit difference 0.63539 and 2/33 argmax mismatches; this is observational, not a correctness pass. See `compare-before.txt` and `compare-after.txt`.

## Reproduce and validate

Configure a Release build with the pinned llama.cpp reference as described in the preceding run docs, and provide the GGUF locally. Representative commands (paths assume the run84 build layout):

```sh
build/run84/gguf_tensor_loading_bench build/models/tinyllama.gguf
build/run84/cpu_isolated_baseline engine build/models/tinyllama.gguf 256 128 2 512
build/run84/cpu_isolated_baseline llama build/models/tinyllama.gguf 256 128 2 512
build/run84/llama_compare build/models/tinyllama.gguf --no-flash --strict-context --threads 2 --rounds 8 --prefill 128 --decode 32 --context 256 --max-weight-mib 512
ctest --test-dir build/run84 --output-on-failure
```

The diagnostic's default arguments and CMake reference settings can be checked in source and prior run documentation. Release CTest passed 22/22; scalar GGUF/model tests passed 2/2, as did ASan/UBSan tests (leak detection disabled). Separately compiled original and final `continuous_probe` binaries produced byte-identical FP32 logits for 32 forced decode positions (SHA-256 `6a6f1cfa06d57f917965ad48df79abb23142da6ddc91b7e48f4a60ede0b5da61`); this is limited to that workload, and is not reference parity. See `logits-hashes.txt`. Tests do not prove safety under concurrent mutation; that is explicitly prohibited by the session contract.

## Next experiments

1. Root-cause the two reference argmax mismatches layer by layer with the scalar/reference gates; add a reproducing numerical test before changing precision or layout.
2. Measure vocab-head alternatives in isolation and in end-to-end decode across model sizes and thread counts, with exact output checks and balanced process ordering. Quantify worker scheduling and memory behavior with available counters on a dedicated host.
3. Extend tests and measurements to cold cache, larger GGUFs, varied tokenizers and concurrent workloads. Report startup, prefill, decode and memory independently; retain only reproducible gains.
