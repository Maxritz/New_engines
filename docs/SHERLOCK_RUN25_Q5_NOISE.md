# RUN-025: Q5 projection, benchmarking noise, and reference-library fix

## The issue and the change

RUN-024's native reference dispatch trap showed that TinyLlama's Q5_0 V and
attention-output projections use an integer Q8 dot path, while our generic
Q5_0/Q8 kernel reconstructs high-bit masks on each row/block. We tested an
opt-in expanded, eight-row interleaved integer layout that reuses the existing
exact-order IQ4 rows8 reduction. `set_integer_q5_attention(true)` prepares
eligible Q5_0 V/output matrices; `false` releases them and
`integer_q5_attention_bytes()` reports the extra memory. Q5_1 and other types
are untouched. The layout is only used with Q8 activations; default FP32
activations remain default. AVX2/FMA/F16C are required; on unsupported CPUs
preparation returns false and existing paths remain available.

The integer reduction is deliberately the same eight-lane accumulation order
as the existing AVX2 Q5_0/Q8 kernel, not a faster reordered sum. Signed integer
dot kernels require activations in [-127,127]; Q8_K may contain -128 only
with unsigned Q4_K codes. Row slices and partial eight-row groups work without
writing outside the output range. Q5_1's offset arithmetic needs a separate
kernel and was not silently treated as Q5_0.

One actual TinyLlama Q5_0 attention-output matrix, 12 paired rounds, 1 thread,
prepacked Q8 activations, old/new medians ms: 1 token **0.03986/0.00362**, 4
**0.06156/0.01425**, 8 **0.09688/0.03842**, 32 **0.37646/0.14869**; fixture
outputs exactly equal. One-matrix preparation 0.441 ms. These isolated
results do not include activation quantization or full-model dispatch.

TinyLlama's eligible V/output copies cost **881,280 extra bytes** and about
**1.85 ms preparation** in the final paired model run. Tiny-LLM has one
eligible output matrix: **39,168 bytes**, about **0.087 ms** preparation.
These are duplicate expanded weight copies, in addition to optional head,
IQ4 FFN and IQ4 QKV copies. Setup is excluded from inference timings. Actual
setup and break-even depend on hardware, workload and scheduling noise.

30 alternating paired full-model runs, 2 threads, partial-ggml activation,
packed integer head and Q4_K scale reuse; IQ4 FFN/QKV packing active for
TinyLlama if supported on both sides. Median ms (plain / Q5 packed):

| Model | Prefill32 | Decode16 | Median paired decode delta (packed − plain) |
|---|---:|---:|---:|
| TinyLlama | 9.609 / 9.976 | 21.268 / 20.075 | **−1.482 ms**, MAD 1.486; faster 23/30 |
| Tiny-LLM | 2.137 / 2.529 | 6.067 / 6.010 | **+0.021 ms**, MAD 0.188; faster 13/30 |

The median of paired differences is not generally the difference of the two
marginal medians. For TinyLlama prefill, the paired median was −0.233 ms with
MAD 0.845 and the two marginal medians went in the opposite direction: do not
claim a prefill improvement. In the previous 30-pair TinyLlama run, decode
paired delta was −0.960 ms with MAD 1.683 (21/30 faster); a signal is plausible
here but uncertain and workload-specific. Tiny-LLM shows no decode gain and
its final prefill paired delta was **+0.338 ms** (MAD 0.339; packed faster only
7/30), while the prior run was near zero. Its run-order split also differs:
this is enough reason to leave the Q5 packing opt-in, not enable it globally.

## Reducing and exposing measurement noise

`bench/llama_compare.cpp` now accepts `--rounds 2..200`, performs two warmups
per engine, alternates the order within each pair, and prints individual
samples. `bench/paired_stats.h` reports marginal medians, median paired
difference, MAD of paired differences, wins, separate baseline-first and
candidate-first medians, an equal-weight order-balanced estimate, and an
IID paired-bootstrap interval. The bootstrap is deterministic; its IID
assumption is **not guaranteed** under time-varying shared-host load or
correlated scheduling. It is a diagnostic interval, not a confidence claim
that the result will hold elsewhere. No observations are discarded. A unit
test checks median and both run-order labels.

The reference is pinned llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`,
native CPU build, repack/llamafile on, OpenMP off. Both sides use 2 CPU
threads and F32 KV storage; context 64, 32-token prefill and 16 decode tokens,
identical IDs, no model load/tokenization/sampling/optional pack setup timed.
This is a two-vCPU KVM Intel Xeon host, **not Zen 3**. The engine uses
partial-ggml Q8 activation routing and optional layouts; reference arithmetic
and Flash-on intermediate precision differ, so this is a workload comparison,
not fully matched numerical execution. TinyLlama uses IQ4 FFN/QKV, Q5 V/O,
Q4_K scale reuse and integer head options; for Tiny-LLM we leave Q5 packing
**off**, since the paired test did not show a useful gain, but keep integer
head and Q4_K reuse enabled. Model quality checks are separately reported.

Final 40-pair CPU comparisons, marginal medians ms (engine / llama.cpp):

| Model | CPU Flash | Prefill32 | Decode16 | Engine faster: prefill / decode pairs |
|---|---|---:|---:|---:|
| TinyLlama | on | 10.675 / **6.196** | **23.277** / 29.799 | 1/40 / 31/40 |
| TinyLlama | off | **9.661** / 12.115 | **20.440** / 25.379 | 35/40 / 34/40 |
| Tiny-LLM | on | 2.625 / **1.201** | **6.316** / 9.053 | 0/40 / 40/40 |
| Tiny-LLM | off | 2.349 / **1.372** | **5.944** / 7.792 | 0/40 / 40/40 |

Another 40-pair block using Q5 packing for both models produced TinyLlama on
**10.772/6.042** prefill and **26.185/30.606** decode, off **11.073/12.089**
and **28.860/33.723**. Tiny-LLM with Q5 on **2.687/1.147**, **5.984/7.989**;
off **2.652/1.545**, **5.980/8.262**. These blocks show substantial timing
drift. In the final Tiny-LLM Flash-on prefill, paired engine-minus-reference
median was **+1.279 ms** but reference-first and engine-first medians were
**+1.780/+0.874 ms**, showing strong order sensitivity. Comparisons are local
observations, not an unconditional cross-model victory; Flash-on prefill is
still clearly behind, especially Tiny-LLM. Separate CPU Flash on/off results
are mandatory. CPU Flash is not GPU FlashAttention-2.

## Correctness and benchmark integrity

* Q5_0 randomized tensor tests cover 1/7/8/9/17 rows, arbitrary row slices,
  1/2/3/4/7/8/9 tokens, signed scales/high-bit patterns and exact same-order
  AVX2 results. **13/13 CTests pass.**
* Both models passed Q5 packing toggle/idempotence, exact prefill/decode logits
  on prefixes 0/3/17 at 1–4 threads, including release; ASan/UBSan tensor and
  both model checks passed. SIMD-disabled tensor test passed and does not
  attempt to use the unsupported packed kernel.
* Two-model, four-passage teacher-forced quality smoke uses the **native**
  reference in both Flash modes. Packed Q5 + optional IQ4/scale optimizations
  exactly match same-engine integer-head-only logits on the tested positions.
  Partial-ggml vs llama top-1 TinyLlama **116/120** (both modes), Tiny-LLM
  **112/114** (both). This is not full quality parity.
* Fixed a CMake bug: `find_library` previously retained cached absolute paths
  when `GGML_REF_LIBDIR` changed, silently linking the earlier build. A
  native→generic→native reconfigure verified the paths switch each time;
  `ldd` verified the native libs for the final quality/performance binaries.
  The interim RUN-025 CMake quality binary happened to use the generic build
  and yielded a different Flash-on top-1 result; it is **not** used above.
  RUN-024's manually linked native results remain correctly identified.

Reproduce with a separately built pinned native reference:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_REF_LIBDIR=/path/to/native/bin -DLLAMA_REF_SOURCE=/path/to/llama.cpp
cmake --build build -j2
ctest --test-dir build --output-on-failure
build/integer_q5_attention_model_compare MODEL.gguf
build/integer_q5_attention_model_bench MODEL.gguf
build/llama_compare MODEL.gguf --flash --threads 2 --rounds 40 \
  --fused --fused-qkv --decode-ffn-parallel --integer-head --ggml-q8 \
  --q4k-scale-cache --integer-iq4-ffn --integer-iq4-qkv --integer-q5-attention
# Repeat with --no-flash. The last three options require eligible tensors.
```

Raw `build/run25-*` logs are transient. Next: address Flash-on prefill without
assuming Q5 packaging wins on every model; profile native CPU Q5_1 and attention,
measure long contexts and representative corpus quality. Physical Zen 3,
Qwen3 MoE and GPU FA2 are still not validated.
