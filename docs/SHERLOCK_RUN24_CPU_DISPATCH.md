# RUN-024: actual CPU dispatch, QKV experiment, attention precision

## Scope and measurement rules

Pinned llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, native
CPU build, CPU repack and llamafile on, OpenMP off; model weights and token
IDs fixed, 32 prefill + 16 decode tokens, context 64, 2 threads, F32 KV
storage. Machine is a two-vCPU KVM Intel Xeon 2.60 GHz, not Zen 3. Neither
model load nor optional packing is in inference timings. Engine partial-ggml
activation routing is **not fully arithmetic-matched** to llama.cpp. Timing
noise is substantial and four rounds do not prove small differences.

### A less intrusive reference trap

`tools/instrument_llama_cpu.py` patches a **disposable** checkout at the exact
pinned commit; `bench/llama_cpu_node_profile.cpp` runs the reference alone.
Thread zero starts a clock before a normal graph node and finishes immediately
after its existing graph barrier; it records the route reached, without adding
barriers, scheduler callbacks or graph splits. It instruments the actual
repack template and the worker-zero GEMM/GEMV chunk, plus tiled, llamafile,
and vec-dot paths. Fused nodes are identified, not decomposed. Quant packing
inside a node and waits at the existing barrier are included in the interval.
Only worker zero's actual repack chunk is labeled: another worker may take a
different path, especially in tail chunks. `vec_dot_TYPE_ACT` identifies the
selected trait types, not the exact compiled instruction sequence. This is a
single-submitter diagnostic, not thread-safe for concurrent graphs.

Six paired rounds in the same instrumented binary, probe **off/on** median ms:

| Reference | Prefill32 off/on | Decode16 off/on |
|---|---:|---:|
| Flash on | 5.690 / 5.668 | 27.136 / 28.389 |
| Flash off | 12.323 / 12.280 | 25.527 / 24.624 |

The earlier six-round pass had Flash-on decode **27.485 / 32.645** and
off **28.941 / 31.264**, illustrating drift and potentially significant
probe cost despite fewer synchronizations. Off/on final logits matched exactly
in each pass, dropped-record count was zero. The timings do **not** establish
zero overhead: samples overlap, the clock and record aggregation can disturb
worker scheduling, and a node interval includes work, waiting, quantization
and the normal barrier. Do not equate it to pure kernel time or compare it
literally against an engine scope. The original scheduler-callback probe was
much more intrusive (RUN-023).

Observed actual worker-zero dispatch for TinyLlama in this build:

| Component | 32-token prefill | 1-token decode |
|---|---|---|
| Q, K: IQ4_NL | repack inter8/cols8 GEMM | same repack GEMV |
| V: Q5_0 in 4 layers | llamafile with packed activation | Q5_0/Q8_0 vec-dot |
| V: Q5_1 in 2 layers | Q5_1/Q8_1 vec-dot | same |
| Output: Q5_0 | llamafile with packed activation | Q5_0/Q8_0 vec-dot |
| Gate/up: IQ4_NL; down: Q4_K | repack inter8/cols8; worker-zero GEMM in 30/36 executions and GEMV tail/chunk in 6/36 | repack inter8/cols8 GEMV |
| Q8_0 vocabulary head | Q8_0/Q8_0 vec-dot | same |

The `GEMM`/`GEMV` designation above refers to a worker-zero chunk, not an
assertion about all workers. For example, row/task partitioning can route a
short tail to GEMV even within a prefill node. These observations are more
specific than source inspection alone but do not measure hardware counters or
identify every SIMD instruction.

## QKV and FFN: compare packing and model, not just kernel

The reference uses repacked IQ4 for Q and K. Our previously tested exact-order
IQ4 packed implementation was restricted to FFN gate/up. The new optional
`set_integer_iq4_qkv(true)` prepares the same rows8 layout for eligible IQ4
Q/K/V matrices. Other types remain on their existing path. It requires the
existing AVX2/FMA/F16C path, is off by default, and has a disable/byte-count
API. TinyLlama has IQ4 Q and K, while V is Q5; Tiny-LLM had no eligible QKV
matrices in this smoke and returns false with zero bytes. This experiment does
not change default FP32 activation precision.

Real TinyLlama layer-0 Q matrix, prepacked Q8 inputs, one-thread, 12 paired
rounds, old/new median ms: **1 token 0.01003/0.00257**, 4 **0.02065/0.00948**,
8 **0.03822/0.01899**, 32 **0.15350/0.07598**; exact output in this fixture.
Single matrix preparation 0.121 ms. Total QKV expansion **1,057,536 extra
bytes**, **1.468 ms** measured setup for the 2-thread partial-ggml model run;
setup excluded from inference. It is a duplicate expanded layout, not a free
optimization. Optional head and FFN layouts add their previously documented
9,792,000 and 2,820,096 bytes respectively on TinyLlama.

12 alternating two-model runs, both with integer head, IQ4 FFN, Q4_K reuse,
fused FFN/QKV and partial-ggml activations, two threads: old/new full-model
median **prefill32 10.240/9.967 ms**, **decode16 23.612/23.477 ms**. Samples
overlap heavily; a large isolated Q kernel speedup does not translate into a
reliable full-model gain here. At one thread the same test was prefill
14.498/13.675, decode 22.924/21.103 ms. Different activation policies and
thread counts are separate measurements, not interchangeable.

The fused-QKV scheduling comparison (same other fast options, two threads,
partial-ggml activations) was unfused/fused **12.804/10.231 ms prefill** and
**29.106/29.835 ms decode**; the flag changes the prefill scheduling path,
not decode projections. 17/17 compared positions were bit-identical. Samples
and the decode drift show why paired scheduling and noise checks matter.
The activation pack itself is included in end-to-end timings: a separate single
engine trace with packed QKV reported **0.975 ms/25 calls** prefill and
**0.553 ms/400 calls** decode; nested pool-wait scope overlaps. That trace
reported prefill fused QKV 2.352 ms, gate/up+SiLU 2.191, down 1.809, attention
output 0.929, attention+KV 0.777; decode Q 0.570, K 0.511, V 1.485,
gate/up+SiLU 5.964, down 3.597, head 5.302 ms. These are one noisy run,
not direct apples-to-apples reference node costs. FFN activation packing is
included in activation-pack, while optional one-time weight packing is not.

Model parity: packed QKV vs same model without it yielded exact logits for
prefixes 0/3/17 and eight subsequent decode positions at 1–4 threads;
idempotent enable and disable/release were exercised. In a 120-position
TinyLlama teacher-forced smoke, packed QKV + packed FFN + cached Q4_K were
exactly equal to the same in-engine integer-head-only logits. **12/12 CTests**
pass; ASan/UBSan tensor and model checks pass. These fixtures do not establish
arbitrary-model equality or corpus-level quality.

## Attention and precision

Flash-on reference has `FLASH_ATTN_EXT` and, with F32 KV storage, observed
F32-to-F16 cache-copy inputs to the operation. Flash-off uses F32 KQ matmul,
softmax and value matmul. Flash-on and off therefore differ in computation and
intermediate precision even though the stored KV type is F32. They are both
CPU reference paths, not GPU FA2.

In the final reference trap, summed thread-zero intervals per run for Flash-on
prefill were ~**0.810 ms** for FLASH_ATTN_EXT and **0.475 ms** for separately
identified KV F32→F16 copies; Flash-off KQ/softmax/KQV-related nodes summed
~**7.515 ms**. Decode16 was ~**1.082 + 6.583 ms** vs **7.050 ms**. Node
sets do not include all associated reshape/mask/other operations, barriers
and timing overhead are included, and the models/precision differ. These
numbers highlight where to investigate, not an intrinsic attention speedup.

Direct reference-to-reference teacher-forced smoke on four short passages,
identical tokens and F32 KV storage, compares Flash-on vs Flash-off logits:
TinyLlama **118/120 top-1**, max abs **1.05643**, mean abs **0.11630**, mean
NLL(on−off) **+0.000222**; Tiny-LLM **114/114**, max **0.48852**, mean
**0.04862**, NLL delta **+0.000739**. The difference is not solely proven to
come from KV casts: attention graph/order and downstream activation rounding
also differ. Tiny sample, not a perplexity benchmark. The engine partial-ggml
vs reference smoke: TinyLlama Flash-on/off **116/120 top-1** for both,
mean abs **0.10270/0.08444**; Tiny-LLM **112/114** both, mean abs
**0.05460/0.05159**. Do not describe these as full quality equivalence.

## Pinned llama.cpp comparison with QKV experiment

Two threads, 4 alternating measured rounds, Flash on/off separately; all
numbers ms, engine / llama.cpp. TinyLlama uses partial-ggml activation, integer
head + IQ4 FFN + IQ4 QKV + Q4_K scale reuse; setup excluded.

| Reference Flash | Prefill 32 | Decode 16 |
|---|---:|---:|
| On | 10.392 / 6.045 | 24.003 / 28.301 |
| Off | 11.720 / 11.717 | 26.343 / 26.645 |

In this small sample the Flash-on decode comparison favored us, but this is a
shared VM, the prior run had a different ordering, sample ranges and precision
are not equivalent, and no general win is established. Prefill is materially
slower with Flash on; Flash-off results overlap. The prior RUN-023 contains
Tiny-LLM comparisons where this QKV experiment is ineligible.

## Reproduce

```sh
# The referenced source checkout must already be at the pinned revision.
cp -a /path/to/clean/pinned/llama.cpp /tmp/llama-profile
python3 tools/instrument_llama_cpu.py /tmp/llama-profile
cmake -S /tmp/llama-profile -B /tmp/llama-profile-build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF \
  -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build /tmp/llama-profile-build --target llama -j2
# Build this project with GGML_REF_LIBDIR=/tmp/llama-profile-build/bin and
# LLAMA_REF_SOURCE=/tmp/llama-profile, then:
build/llama_cpu_node_profile MODEL.gguf --flash
build/llama_cpu_node_profile MODEL.gguf --no-flash
build/llama_flash_precision MODEL.gguf
build/ggml_flash_quality MODEL.gguf --flash
build/ggml_flash_quality MODEL.gguf --no-flash
build/integer_iq4_qkv_model_compare MODEL.gguf
build/integer_iq4_qkv_model_bench MODEL.gguf
```

Raw RUN-024 measurements in `build/run24-*` are transient. Future work:
reduce reference probe overhead further or use sampling/counters, benchmark
more context/batch sizes and target Q5 V/output and FFN paths; add representative
corpus evaluation, supported MoE models and actual Zen 3 measurements. Physical
Zen 3, MoE, and GPU FA2 remain unvalidated; CPU fused attention is not GPU FA2.
