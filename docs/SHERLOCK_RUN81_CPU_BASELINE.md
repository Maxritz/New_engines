# RUN-081: CPU baseline infrastructure and synthetic smoke test

This is the first increment toward the requested llama.cpp gap work, not a complete model-performance baseline or the other requested feature work. No trained model or model data was downloaded. The only model run here is a generated, tiny two-layer F32 fixture. It does not represent a real LLM, quantized kernels, a long context, real request patterns, or physical target hardware. Timings in the accompanying smoke test must not be interpreted as model speed or a llama.cpp win.

## Reproduce on an existing local model

Build llama.cpp at the pinned revision and this repository against its matching shared libraries; follow the project's existing local build procedure. This run used `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, CPU-only, `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`; record any changes. Build targets `llama_compare`, `cpu_isolated_baseline`, `long_context_llama_bench` and `continuous_llama_bench`, then:

```sh
python3 tools/cpu_reference_baseline.py \
  --model /path/to/local-model.gguf --build-dir /path/to/engine-build \
  --reference-source /path/to/llama.cpp \
  --reference-commit b8d32bd4fb5af838843a6616776b9a44dc3ac0b3 \
  --output /path/to/new-evidence-directory \
  --context 256 --prefill 128 --decode 32 --threads 2 --rounds 6 \
  --max-weight-mib 512 --long-context 256 --long-chunk 128 --continuous
```

Increase the weight limit as needed. Use a context capacity that is supported by the model and is not rounded by llama.cpp. The directory must not already exist. The script rejects a dirty or mismatched reference source, hashes the model before/after, records executable hashes, linked-library listing, build cache settings, CPU/affinity, parameters, logs and exit status. It does **not** prove that the linked binaries were built from the checked source: verify build and library provenance independently. Record reference build configuration, OS cache condition, CPU frequency/affinity and available RAM, and repeat on the intended physical hardware. No privileged cache dropping is performed.

The paired workload uses identical forced token IDs and original GGUF, F32 KV, identical requested context/threads and disabled reference flash, two warmups and alternating order. It reports prefill (includes output logits), aggregate decode, per-token median and p95 (per-token clocks add overhead), plus an untimed full-logit replay with max/RMS error and argmax agreement. Quantized model arithmetic can differ between engines: this observational comparison is not a strict FP32 oracle, task quality evaluation, or proof of matching probability distributions. The first-token metric from separate-process measurements is **prefill plus greedy argmax**, not service-level TTFT; excludes tokenization, scheduling, networking and output. Separate-process peak RSS includes runtime/shared pages and allocator effects; model load+initialization and RSS are reported independently, but file page-cache state is uncontrolled. Processes alternate engine/reference/reference/engine before the paired run.

The optional chunked-context benchmark uses its own fixed two-thread configuration, runs one non-warmed observation and computes output logits at every chunk in both paths; this is not a latency distribution. The optional continuous workload has fixed four streams, 256 tokens of context per stream and two threads, with all logits requested. These settings do not follow the paired workload's context or thread flags. It compares synchronous fixed-width batches, not a production server, varying arrival rates, cancellation or tail latency. Both programs keep the same-file reference arithmetic caveat.

## Validation

`tests/llama_model_test.cpp --make-reference-fixture PATH` produces a synthetic reference-loadable GGUF for harness testing, not a trained model. Smoke records under `evidence/run81/synthetic/` compare it with the pinned reference; a 33-position forced replay over 8,448 logits recorded max absolute difference `1.78814e-7` and zero argmax differences. The fixture is F32, so any helper's historic quantized label must not be interpreted as its actual format. Other models, quantizations and near-tie argmax decisions are not covered.

Fresh Release CTest passed 22/22, including three Python harness tests for evidence capture, failure and invalid configuration. Selected forced-scalar tests passed 2/2; no new sanitizer or trained-model test was run. The model fixture, builds and tools live under ignored `build/` and can be regenerated. Machine-readable logs are measurements on a shared virtual CPU and are not controlled performance evidence.

## Still open

Run a real same-model comparison on the target CPU, extend the harness to corpus quality, coherent prompts, actual service TTFT and load/RSS repetitions with controlled cache, and profile bottlenecks before selecting CPU-kernel changes. Native MTP/EAGLE, full sampling/server integration, additional model families, hybrid state, broad CI and quality gates are not completed by this increment.
