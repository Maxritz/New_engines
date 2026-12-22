# Run 89: CPU Q6_K decode and source review

## Change and measurement

On AVX2/FMA/F16C CPUs, Q6_K single-vector projections now convert their
per-block half-precision scale with F16C. Other CPUs retain the existing AVX2
or scalar paths. The arithmetic and traversal order are unchanged. Existing
random unaligned Q6_K-vs-scalar tests cover the dispatched kernel; additional
coverage exercises signed zero, subnormal and normal half scales. This is a
native kernel improvement, not Falcon-H1 or Qwen3.5 native support.

Same Tiny-Moe Q4_K_M as Run 88 (SHA-256 in `evidence/run89/tinymoe-sha.txt`),
16 forced decode tokens, two threads, same executable configuration except
this kernel, six timed rounds per process, alternating A/B/B/A:

| process | median decode ms |
|---|---:|
| A1 old | 473.91 |
| B1 new | 264.41 |
| B2 new | 326.77 |
| A2 old | 462.99 |

The four complete logit dumps are byte-identical (hashes in `evidence/run89`),
so the pre-existing mismatch to llama.cpp remains. Shared VM, short run,
large variation and resident data limit generalization. These are total time
for 16 tokens, not milliseconds per token; no claim of independent output
correctness or of matched llama.cpp performance. Release CTest: 22/22 passed;
the added scale test also passed after that full suite. Local Drive copy was
removed; original untouched.

## Seven requested resources: what transfers and what does not

* [Qwen4 CPU article](https://theforloops.com/posts/qwen4-35b-a3b-local-agent-loop-test): author reports 18/18 tool checks, 5/5 repo fixes and 3/3 agent loops, ~12 decode tok/s and ~40 prefill tok/s on eight cores, using a 2-bit model and on-disk 20B n-gram table. This is a small author-run workload, not a benchmark of our engine or evidence for quality equivalence.
* [qw4](https://github.com/Eric-Lautanen/qw4), commit `116e5fedb2a51ffb8517113424b67deaffaf0f49`, Apache-2.0: `src/moe_cache.c` loads gate/up/down slabs into a bounded arena with positioned reads; `src/sys.c` includes parallel reads; `tools/expertwalk.c` separates resident traversal measurements. Its own `src/plan.c` describes cases where copies hurt. Its dedicated layout, fused projection ideas and cache-hot/cold distinction merit workload-specific testing, not wholesale assumptions for GGUF. README reports an earlier result invalidated by an omitted PLE gated term: graph validation must precede speed claims.
* [Janas](https://github.com/prabanta-dev/janas), commit `e4dd00d9c2a7f52bcdb8bce61e9e8fc4b6fcbaea`, GPL-3.0: `src/llm/expert_cache.c` implements expert slots and per-layer lists; `tests/test_expert_cache.c` exercises prefetch and residency. Its custom JNS format, hardware planner and benchmark conditions differ from ours. No code copied; GPL obligations require separate legal review before reuse.
* [Veltra](https://github.com/MrRetslav/veltra-public), commit `1886f755e5f0fe151baf9e930c35fdd5232af66f`, Apache-2.0: `engine/transformer.h` describes double-buffered recurrent DeltaNet state and independent per-sequence state, a useful design reference for correct hybrid snapshots. `engine/veltra_config.cpp` explicitly distinguishes native top-8 routing from reduced top-6 modes: approximate routing changes semantics. Its Qwen4 conversion is not established end-to-end in the project documentation. No `.vlt` compatibility is implied.
* [P100 fork](https://github.com/junkgpulab/llama.cpp-p100), commit `c89a8dcecaf60ef34ee099f25fa4e34c3f9bff72`, MIT: Pascal GPU changes include matvec, attention and GDN. `ggml/src/ggml-cuda/ssm-conv.cu` coordinates gathered state with GDN; `topk-moe.cu` handles NaNs in routing. Recurrent state lifetime and masked NaNs are important future GPU regression cases. No CUDA hardware was available here, so GPU functionality and fork claims remain untested.
* [LookAtMyQuant model card](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB): distinguish resident hot experts from aligned streamed cold storage: stated actual disk size 18.56 GB, not 10.6 GB. Its fast-router cold-I/O reduction is accompanied by reported accuracy loss (85.17% to 74.90%); it is not a lossless optimization.
* [LookAtMyQuant runtime](https://github.com/ShinMegamiBoson/lookatmyquant), commit `2de6663dd2d704337b6eecae820d210734825814`, MIT: mixed quantization, custom storage and draft/cache ideas are specialized to its format and runtime; they do not implement GGUF or validate our CPU inference. Treat its performance and quality claims as author-reported.

No external source code was copied in this run. A general principle from the
review is to measure resident versus cold experts and exact versus approximate
routing separately. The current optimization itself is an independent F16C
specialization of our existing kernel, checked against our own previous binary.

## Open work

Native Falcon-H1, Qwen3.5/Bonsai, hybrid snapshots, BitNet graph/layout,
GPU attention, and the quantized llama.cpp numerical mismatch remain unresolved.
The tested BitNet-named file lacks a required learned attention norm even for
upstream llama.cpp; do not invent weights. The Run 88 external adapter is not
native architecture support. A proper fix needs authoritative model weights or
format evidence, independent layer-by-layer oracles, and hardware-specific tests.
