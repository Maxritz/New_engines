# RUN-043: current engine versus pinned llama.cpp

## Summary

Fresh comparisons on the same host and model. For 4 streams × 32 decode ticks with two threads, FP32 KV, and all logits requested, the **packed-head engine measured 33.289 ms versus llama.cpp 30.135 ms** with llama Flash disabled (median of three process medians). The engine was ~10.5% slower by that ratio. The runs were noisy and arithmetic/output handling are not identical; this is not a universal ranking. The 10-ms goal is not met. Native llama.cpp revision is pinned to `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, the same revision used in earlier reports; this is **not a claim about current llama.cpp main**.

## Method

* Model `Tiny-LLM.Q4_K_M.gguf`, SHA-256 `9db93f52244f962b30bca9ca685c9aa3d388dfa6645d15eed3144fa5aa61b4af` (11,994,368 bytes). Both load the same quantized file for timing.
* Shared Intel Xeon 2.60 GHz VM with 2 virtual CPUs; GNU 12.2.0, Release engine and native CPU llama.cpp build. Physical target CPU, GPU, other models and real server loads are not represented.
* Four independent sequences, 32 ticks, 128 aggregate token steps, maximum context 256 per sequence but only positions 0–31 exercised, two threads, FP32 KV storage. All four logits rows are requested in both implementations; engine materializes four returned vectors, while llama.cpp produces all rows but the benchmark reads only the last row pointer for its checksum. Neither includes model loading, cache clearing/reset or the one-time head packing in the timed region. This is fixed teacher-forced synthetic token input, not generated output.
* Three processes per configuration; each process has two warmup and 12 measured rounds. Round execution order rotates between engine batched, engine serial and llama batched; configuration order itself was fixed, not randomized, making cross-configuration comparisons vulnerable to time drift. Median of process medians is reported below, with all raw samples in [paired-bench.txt](evidence/run43/paired-bench.txt). Separate trials and arithmetic paths cannot be treated as a controlled exact-precision performance comparison.
* `--flash`/`--no-flash` is a llama.cpp setting; the engine has no corresponding Flash toggle. llama.cpp quantized-weight kernels may quantize activations internally, and the Flash implementation may cast internally even with F32 KV storage. The engine uses FP32 activations. These are production-style execution paths, not mathematically identical operations.

## Results

Throughput is **128 divided by whole-workload elapsed seconds**, aggregate token steps across four streams; it is not single-stream inter-token latency.

| Engine config | llama Flash | Engine batched median | Engine aggregate token steps/s | llama median | llama aggregate token steps/s |
|---|---|---:|---:|---:|---:|
| packed Q8 head, FP32 activations | off | 33.289 ms | 3,845 | 30.135 ms | 4,248 |
| default/unpacked, FP32 activations | off | 36.854 ms | 3,473 | 34.342 ms | 3,727 |
| packed Q8 head, FP32 activations | on | 30.941 ms | 4,137 | 35.926 ms | 3,563 |

The packed/no-Flash engine-minus-llama per-process median differences were +3.154, −5.708 and +2.575 ms: engine won **one of three** processes. The packed/Flash differences were −4.985, −5.202 and −4.719 ms: engine won all three of these runs, with a different llama attention mode. Three processes and shared VM variation are insufficient for a robust general speedup claim. Comparing packed vs unpacked across separate configuration runs is not a controlled packed-head A/B. The opt-in packed layout requires 6,528,000 extra logical bytes and setup was 5.17–5.64 ms in these measurements, excluded from the table. It retains the original weights. Engine serial medians were 107.805 ms packed/no-Flash, 119.191 ms default/no-Flash, and 105.916 ms packed/Flash process group; Flash applies only to the reference, so serial shifts reflect timing noise/different process context.

## Quality and correctness comparison

On four short, hand-authored example passages in `tests/ggml_full_model_quality.cpp`, teacher-forced one-token-at-a-time, **114 predictions**, Flash off and F32 KV, quantized llama.cpp and FP32-activation engine agreed on top-1 for **113/114** positions. Against engine logits, llama.cpp max absolute error **0.549772**, mean absolute error **0.053595**; NLL was 4.979320 vs engine 4.980632. The prompts are small examples, not a held-out evaluation suite and not evidence of real-world quality superiority. Different activation quantization explains why comparing their quantized implementations is not the same as an FP32 oracle. Detailed other approximate modes are in [quality.txt](evidence/run43/quality.txt).

Separately, the current packed engine was compared to llama.cpp with a **separate F32 model dequantized from this same GGUF using pinned ggml**: 20 interleaved steps, up to eight sequences, Flash off, FP32 KV, 4,160,000 logits, **max absolute error 1.43051e-5 and zero failures** at absolute tolerance 0.0005 plus relative tolerance 0.0002. The engine uses its quantized weights with FP32 activations; the oracle weights are independently dequantized to F32 and use F32 operations. This checks tested logits, not a corpus quality benchmark or independent KV contents. Raw output: [oracle.txt](evidence/run43/oracle.txt), F32 fixture hash: [oracle-hash.txt](evidence/run43/oracle-hash.txt).

## Reproduction

Build pinned llama.cpp with `GGML_NATIVE=ON`, shared libraries, CPU-only; configure this project with `GGML_REF_LIBDIR` pointing to its library output and `LLAMA_REF_SOURCE` to its pinned source. Run `continuous_llama_bench MODEL --no-flash --packed-head` (or `--no-flash`, or `--flash --packed-head`) with the reference library directory in `LD_LIBRARY_PATH`. Run `ggml_full_model_quality MODEL` for the small text score; generate a local F32 model with `tests/make_reference_f32.py` using pinned `libggml-base.so`, then run `continuous_llama_compare MODEL F32_MODEL --packed-head --threads 2`. Model files and built reference are excluded from Git.
