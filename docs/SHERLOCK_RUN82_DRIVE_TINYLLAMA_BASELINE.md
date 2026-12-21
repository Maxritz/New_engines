# RUN-082: TinyLlama Drive GGUF versus pinned llama.cpp

## Scope and setup

Downloaded `tinyllama-15M-stories-Q3_K_M.gguf` from the connected Drive, 14,028,384 bytes, SHA-256 `58e4a0c44851897f4007f9c9018822348f7d74851790fa0ea1370ed82c36e003`. The file is held under ignored `build/models/` and not committed. Despite the name, tensor formats include IQ4_NL, Q5_0/Q5_1, Q4_K, Q8_0 and F32. This is a very small model with a 256-token training context; it cannot establish realistic long-context or large-model performance.

Reference llama.cpp commit `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, release, `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`. Engine release, default FP32 activations/strided prefill; both CPU-only, two threads, F32 KV, reference flash disabled. Host is a shared two-vCPU KVM Intel Xeon @ 2.60 GHz, not the requested physical CPU. Full raw output, commands, binary hashes, CPU and CMake settings are in `evidence/run82/tinyllama/manifest.json` and adjacent logs. Reference source revision and build are recorded, though the harness cannot independently prove linkage provenance. Model hash matched before and after the run.

## Results

Paired forced-token workload: 128 prefill + 32 decode, context 256, 2 warmups and 8 alternating-order timed rounds. Fixed synthetic token IDs are not a coherent prompt. Prefill includes final logits; decode produces logits at every token. Sampling, tokenization, model load and output rendering are excluded. Individual decode clocks incur overhead.

| Metric | Engine | llama.cpp |
| --- | ---: | ---: |
| Prefill median | 201.172 ms (636.27 token/s) | 27.221 ms (4702.29 token/s) |
| 32-token decode median | 231.302 ms (138.35 token/s) | 35.970 ms (889.62 token/s) |
| Per-token decode median / p95 | 6.959 / 8.636 ms | 1.096 / 1.383 ms |

On this workload the ratios of process medians are roughly 7.4x for prefill and 6.4x for decode, with our engine slower. This is not a general speed ratio. Both use the same quantized file but not necessarily the same activation arithmetic. The untimed 33-position forced-token replay covered 1,056,000 logits: max absolute difference 0.63539, relative RMS 0.03934, and **2 argmax mismatches**. This is observational, not an F32 oracle, quality test, nor proof that greedy outputs are equivalent.

Separate-process engine/reference/reference/engine runs measured load+initialization at 768.3/34.9/42.7/771.5 ms and process peak RSS at 23,984/38,580/38,372/23,988 KiB. Page cache was uncontrolled, and RSS includes process runtime and shared libraries. First prefill+greedy-argmax ranged 210.4–216.9 ms engine versus 29.0–34.9 ms reference, all choosing token 583. This excludes tokenization, networking, queuing and rendering and is not service TTFT.

The chunked-context observation was **256 tokens**, chunks of 128: 438.874 ms engine versus 62.722 ms reference, one non-warmed run with logits requested each chunk. Both top-1 outputs were 2873; max logit error 0.346524 and relative RMS 0.03951. This is the model's maximum supported context, not a genuine long-context test.

The fixed four-sequence synchronous decode workload generated 128 forced tokens (4 streams x 32 ticks); median totals over 12 rounds after two warmups were 91.746 ms engine-batched and 86.314 ms llama-batched (about 1,395 versus 1,483 aggregate tokens/s). Engine serial-sequence comparison was 881.933 ms. This is not a serving throughput, queueing or concurrent-request latency test. Full logs show all samples.

## Next steps

Run on the intended physical CPU, a larger model with a longer supported context, coherent prompts and multiple configurations. Investigate the output discrepancy against an independently dequantized FP32 oracle before making parity claims. Profile the real workload, optimize measured bottlenecks, and rerun the exact same baseline. This run does not implement new CPU kernels, draft models, serving or architecture support.
