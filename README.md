# New engine: CPU foundation

This is an early CPU inference engine prototype. It contains a scalar FP32 matrix-vector reference, an x86 AVX2/FMA implementation selected at runtime, correctness tests, and a single-threaded kernel microbenchmark. A GGUF v2/v3 metadata and tensor-descriptor inspector is also included. Scalar Q4_0, Q8_0, and Q3_K matrix-vector primitives are included as correctness foundations; they are not optimized or integrated into a model. Known-layout tensor bytes and tokenizer metadata arrays can be loaded under caller-specified limits. Checked CPU matrices support F32, F16, Q4_0, Q5_0, Q5_1, Q8_0, IQ4_NL, Q3_K, Q4_K, Q5_K and Q6_K row reads and matrix-vector multiplication. Restricted Llama and Qwen3 MoE token-ID forward paths and an SPM tokenizer are included, as well as a toy single-head decoder test bed. An optional llama.cpp-backed adapter supports Qwen tokenization and a restricted single-user ChatML prompt; the included SPM tokenizer does not implement Qwen's GPT-2 BPE or its chat template. The prototype is not yet a production text-generation runtime and does not outperform llama.cpp.

## Build and test

With CMake 3.16+ and a C++17 compiler:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
./build/cpu_bench
./build/quant_bench
```

Alternatively on Linux with GCC:

```sh
mkdir -p build
g++ -std=c++17 -O3 -Iinclude src/cpu.cpp tests/cpu_test.cpp -o build/cpu_test
./build/cpu_test
g++ -std=c++17 -O3 -Iinclude src/cpu.cpp bench/cpu_bench.cpp -o build/cpu_bench
./build/cpu_bench
```

The accelerated implementation currently uses GCC/Clang x86 function multiversioning; other compilers and platforms use scalar code. Dispatch requires AVX2 **and** FMA; Zen 3 does not need VNNI. Results are compared to a double-precision dot-product oracle with tolerance: floating-point reduction order and FMA mean optimized and scalar results are not generally bit-identical. The benchmark reports matrix bytes divided by elapsed time, not actual measured memory bandwidth; repeated calls can use cache. It is not a model benchmark.

## Inspect a GGUF model

```sh
./build/gguf_inspect /path/to/model.gguf
```

The inspector reads metadata and tensor descriptors without loading the weights. It checks structure, alignment, bounds and overlaps for known tensor layouts, including K-quants, and validates their row block sizes. Unknown types are displayed numerically with an unknown extent; therefore the inspector cannot guarantee that such tensors do not overlap or run past the end of the file. It does not validate model-specific shapes or establish inference support. GGUF files remain outside Git. Without CMake, build it with:

```sh
g++ -std=c++17 -O2 -Iinclude src/gguf.cpp src/gguf_inspect.cpp -o build/gguf_inspect
g++ -std=c++17 -O2 -Iinclude src/gguf.cpp tests/gguf_test.cpp -o build/gguf_test
./build/gguf_test
g++ -std=c++17 -O2 -Iinclude src/quant.cpp tests/quant_test.cpp -o build/quant_test
./build/quant_test
```

## Reference CPU components

`engine/ops.h` provides RMSNorm, interleaved RoPE, SiLU multiplication, one-head attention and a simple append/rewind KV cache. `engine/decoder.h` composes these into a single toy FP32 layer; it is deliberately **not** a Llama-compatible implementation (no grouped-query attention, model-specific RoPE, tokenizer, or GGUF weight binding). `engine/tensor.h` binds raw GGUF matrix bytes to scalar CPU kernels and row extraction. `engine/gguf.h` exposes bounded raw tensor reads and string/float/int32 metadata arrays; tensor reads reject files whose unknown tensor extents prevent safe overlap checks. The input file must remain unchanged during inspection and reading.

See [CPU roadmap and benchmarking](docs/CPU_ROADMAP.md).

## SPM tokenizer

`engine/tokenizer.h` implements a restricted Llama-style SPM BPE tokenizer for plain, valid UTF-8. It loads token strings, scores, types and BOS/EOS flags from GGUF; supports byte fallback and decoding. It does **not** implement special-token parsing, chat templates, arbitrary normalization, or other tokenizer families. Use it only with a compatible vocabulary; broader parity is not established.

The optional `tests/tokenizer_llama_compare.cpp` compares sample token IDs with an independently built llama.cpp. For example, with a local llama.cpp build and its Llama SPM vocabulary fixture:

```sh
g++ -std=c++17 -O2 -Iinclude -I/path/to/llama.cpp/include -I/path/to/llama.cpp/ggml/include \
  tests/tokenizer_llama_compare.cpp src/tokenizer.cpp src/gguf.cpp \
  -L/path/to/llama-build/bin -Wl,-rpath,/path/to/llama-build/bin -lllama -o build/tokenizer_compare
LD_LIBRARY_PATH=/path/to/llama-build/bin ./build/tokenizer_compare /path/to/ggml-vocab-llama-spm.gguf
```

For optional quantization parity against a locally built ggml:

```sh
g++ -std=c++17 -O2 -Iinclude tests/quant_llama_compare.cpp src/quant.cpp src/tensor.cpp \
  -L/path/to/llama-build/bin -Wl,-rpath,/path/to/llama-build/bin -lggml-base -o build/quant_compare
LD_LIBRARY_PATH=/path/to/llama-build/bin ./build/quant_compare
```

Q4_K, Q5_K and Q6_K matrix-vector paths have runtime-dispatched AVX2/FMA implementations with scalar fallbacks; Q6_K and Q8_0 have AVX2/FMA four-token FP32-activation kernels; Q5_K and token tails use independent GEMVs.

`quant_bench` compares single-threaded scalar and runtime-dispatched Q4_0/Q8_0/IQ4_NL/Q4_K GEMV on deterministic synthetic matrices. It alternates execution order, warms up, and prints each timing sample and median. Results are kernel-only; they do not compare full inference or llama.cpp. On GCC/Clang x86, AVX2/FMA is selected at runtime; other platforms use scalar kernels. Q3_K remains scalar; `kquant_bench` measures Q5_K/Q6_K separately.

### Real model tensor checks

The first target is `tinyllama-15M-stories-Q3_K_M.gguf` from the supplied Drive folder (SHA-256 `58e4a0c44851897f4007f9c9018822348f7d74851790fa0ea1370ed82c36e003`). Despite the filename, inspection shows IQ4_NL, Q5_0, Q5_1, Q4_K, Q8_0 and F32 tensors. Model files are not tracked in Git. To repeat the optional tensor comparison against a locally built llama.cpp:

```sh
g++ -std=c++17 -O2 -Iinclude tests/model_tensor_llama_compare.cpp src/gguf.cpp src/quant.cpp src/tensor.cpp \
  -L/path/to/llama-build/bin -Wl,-rpath,/path/to/llama-build/bin -lggml-base -o build/model_tensor_compare
LD_LIBRARY_PATH=/path/to/llama-build/bin ./build/model_tensor_compare /path/to/model.gguf
```

This checks three rows and matrix-vector output per matrix, not full forward-pass logits.

## Optional Qwen text example

When configured with `LLAMA_REF_SOURCE` and `GGML_REF_LIBDIR`, CMake builds `engine_llama_cpp_tokenizer` and `qwen_single_chat`, using the separately built llama.cpp library (tested with commit `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`). The core engine remains independent. Example:

```sh
cmake -S . -B build/engine -DLLAMA_REF_SOURCE=/path/to/llama.cpp -DGGML_REF_LIBDIR=/path/to/llama-build/bin
cmake --build build/engine --target qwen_single_chat qwen_tokenizer_test
build/engine/qwen_tokenizer_test /path/to/qwen3-moe.gguf
build/engine/qwen_single_chat /path/to/qwen3-moe.gguf 128 12 'What is 2 + 2?'
```

Set `ENGINE_QWEN_TEST_MODEL` to this particular Qwen fixture to include the optional tokenizer test in CTest. The example supports a **single user message**, default thinking mode, greedy decoding, bounded context and EOG stopping. It is not a generic GGUF Jinja renderer, and does not support history, tools, system messages, multimodal content, sampling or thinking-disabled mode. The caller must establish that its model has the compatible Qwen ChatML template. Text is encoded as ordinary text between separately encoded control tokens so literal control-token strings in user input are not interpreted as message boundaries. This does not prevent semantic prompt injection. The example loads the vocabulary separately and then the engine weights, so has extra load time/memory. See `docs/SHERLOCK_RUN49_QWEN_TEXT_PERFORMANCE.md` for test scope and performance limitations.

## Restricted Llama and Qwen3 MoE forward

`engine/llama_model.h` provides token-ID prefill and decode on the default sequence, plus independently managed continuous-batch sequences with FP32 KV caches. Prefill processes layers across a token batch, with FP32 AVX2/FMA four-token tiles and quantized-weight/FP32-activation tiles for IQ4_NL, Q4_K, Q5_0, Q5_1, Q8_0 and Q6_K, with tails; other weight formats currently fall back to independent GEMVs by default. Causal prefill defaults to per-query strided attention; an experimental tiled online-softmax mode is available. `prefill` computes logits only for the final input token; `prefill_all_logits` returns all token-major logits for a causal chunk. Scratch buffers are reused per model; cached RoPE factors grow with the largest position used. Both scale with workload and are not covered by the weight limit. The loader accepts dense Llama, restricted Llama softmax top-k MoE and a restricted Qwen3 MoE configuration with per-head Q/K RMSNorm and NeoX RoPE; it rejects unsupported MoE routing variants, unsupported extra tensors, scaled/partial RoPE, biases, incompatible norms, and context beyond training length. Qwen3 MoE architecture-specific metadata is explicitly allowlisted so other variants fail closed. The Qwen3 0.6B MoE GGUF was checked against an independent F32 oracle. An optional llama.cpp-backed tokenizer and restricted single-user example are described below; full Qwen chat/template support is not implemented. MoE uses normalized softmax top-k router weights and independent expert FFNs; expert activations remain FP32 even when experimental Q8 activation policies are enabled elsewhere. It supports the initial TinyLlama file; general model compatibility is not established. The caller must keep the model immutable during load. The weight memory limit excludes KV and scratch allocations.

Continuous sequences use `create_sequence(id)`, `decode_sequences({{id, token}, ...})`, `reset_sequence(id)` and `remove_sequence(id)`. Every call batches projections across distinct live IDs, with independent KV and positions; the caller schedules admission, prompt tokens, completion and cancellation. One token per sequence per call; this is not a background server, paged KV allocator or multi-token-per-request prefill. A failed call rolls back all participating KV lengths. `reset()` affects only the legacy default sequence. Sequence caches grow on demand up to the configured context limit and are not covered by the weight limit. API is single-submitter/non-reentrant. See `docs/SHERLOCK_RUN31_CONTINUOUS.md`.

`speculative_stream_step` in `engine/speculative.h` is a synchronous stochastic
stream-step scheduler: it samples from a second draft model, verifies with the
target model, batches active streams at each position, commits accepted,
correction and bonus tokens, and handles caller-supplied stop-token IDs. Both
models must use identical token-ID semantics and hold the same prefix per ID;
the caller supplies and maintains the matching next logits. Sampling is plain
softmax only. The models are evaluated serially at each draft depth, so this is
not parallel speculative verification and is not an established speedup. It
is not a complete serving scheduler. See `docs/SHERLOCK_RUN53_SCHEDULING.md`.

The optional `LlamaCppTokenizer::render_chat` renders text conversations using
the linked llama.cpp's supported built-in templates. Separately,
`tools/render_chat_jinja.py` renders caller-provided Jinja2 templates with JSON
messages, tool definitions, structured content and template variables; install
Jinja2 3.1.6+ and pass a JSON object on stdin. It renders text only: it does not
execute tools, load media, encode image/audio/video inputs or generate multimodal
model outputs. Sandboxed Jinja is not a resource/security boundary for untrusted
templates; isolate such work with OS-enforced CPU, memory and time limits. Do not
tokenize rendered user-controlled text with special-token parsing enabled: literal
control tokens could escape messages. The restricted Qwen helper instead encodes
message content separately. Neither approach guarantees every template works.

`verify_greedy_draft_batched` in `engine/speculative.h` verifies one default-sequence draft using a causal all-logits prefill and rewinds rejected suffix KV. It is greedy only; the caller supplies correct prefix logits and handles EOS/stops, context budget and draft generation. Its batched kernels can round differently from sequential decode, so argmax equality near ties is not guaranteed. It is not a stochastic rejection sampler or a multi-sequence speculative scheduler. See `docs/SHERLOCK_RUN51_BATCHED_VERIFICATION.md` for measured scope and remaining work.

`engine/prompt_lookup.h` provides opt-in greedy prompt-lookup drafting and an experimental per-request depth governor, with serial verification by default and optional batched verification. Batched arithmetic may change greedy choices; no speedup is guaranteed. See `docs/SHERLOCK_RUN79_CPU_PROMPT_LOOKUP.md` for contracts and limitations.

`verify_greedy_tree_serial` accepts a branching proposal tree and verifies its greedy path serially. It is not parallel tree attention or an EAGLE implementation; see `docs/SHERLOCK_RUN80_GREEDY_TREE.md`.



The optional reference comparisons below require the pinned llama.cpp revision and its locally built libraries. Run them against the same model and KV precision; do not use kernel-only numbers to claim an inference win.

```sh
# Build logit checker (use the same include/lib paths for the benchmark).
g++ -std=c++17 -O2 -pthread -Wno-deprecated-declarations -Iinclude \
  -I/path/to/llama.cpp/include -I/path/to/llama.cpp/ggml/include \
  tests/llama_logits_compare.cpp src/llama_model.cpp src/thread_pool.cpp src/gguf.cpp src/quant.cpp src/tensor.cpp src/ops.cpp \
  -L/path/to/llama-build/bin -Wl,-rpath,/path/to/llama-build/bin -lllama -o build/llama_logits_compare
LD_LIBRARY_PATH=/path/to/llama-build/bin ./build/llama_logits_compare /path/to/model.gguf 1.0

g++ -std=c++17 -O3 -pthread -Wno-deprecated-declarations -Iinclude \
  -I/path/to/llama.cpp/include -I/path/to/llama.cpp/ggml/include \
  bench/llama_compare.cpp src/llama_model.cpp src/thread_pool.cpp src/gguf.cpp src/quant.cpp src/tensor.cpp src/ops.cpp \
  -L/path/to/llama-build/bin -Wl,-rpath,/path/to/llama-build/bin -lllama -o build/llama_compare
LD_LIBRARY_PATH=/path/to/llama-build/bin ./build/llama_compare /path/to/model.gguf
```

The quantized-model example uses a deliberately loose maximum-logit tolerance of 1.0 and checks greedy argmax over five fixed positions; this is **not** strict parity. Reference Flash Attention defaults to auto. Add `--no-flash` after the tolerance (or after the model path for `llama_compare`) to disable it. On the pinned CPU build, auto enabled Flash Attention and internally cast FP32 K/V to FP16, despite FP32 cache storage. The production engine instead uses FP32 activations in quantized dot products; llama.cpp uses quantized activations. Benchmarks with these different arithmetic paths are useful performance comparisons, but are not numerically identical workloads. For a stricter arithmetic diagnostic, `tests/make_reference_f32.py` creates a local F32 copy using ggml dequantization; run the checker on that copy without the tolerance argument (default 0.02). Neither check is a comprehensive quality test. See `docs/CPU_ROADMAP.md` for measured results and important benchmark caveats.

### Sherlock-style CPU trace

Tracing is opt-in: attach an `engine::cpu::Trace` to a model with `set_trace`, and detach it with `set_trace(nullptr)` before the sink is destroyed. It is a non-owning, unsynchronized sink intended for a single inference thread. `sherlock_trace MODEL.gguf` alternates instrumented and uninstrumented runs and measures empty-scope overhead. Timings are host wall time and logical weight bytes, not hardware-counter measurements; the scopes do not cover every operation. Investigation, results, and unresolved limitations are recorded in `.opencode/sherlock-analysis.md`.

Q5_0 and Q5_1 GEMV now also use runtime AVX2/FMA dispatch where available, with scalar fallback. The traced Q5 bottleneck improved substantially, but prefill remains slower than llama.cpp in the measured test and strict quantized logit parity is unresolved. One noisy, small-model decode result is not a general performance win.


The optional real-model self-consistency check exercises batch sizes, nonzero starting positions and subsequent decode against token-by-token inference (it is not an independent reference):

```sh
g++ -std=c++17 -O3 -pthread -Iinclude tests/prefill_real_compare.cpp src/llama_model.cpp src/thread_pool.cpp src/gguf.cpp src/quant.cpp src/tensor.cpp src/ops.cpp -o build/prefill_real_compare
./build/prefill_real_compare /path/to/model.gguf
./build/cmake/head_bench /path/to/model.gguf
```

`head_bench` times the real output matrix (or tied embedding matrix) alone, with warmed weights; this is not a decode benchmark. For trace comparisons, batch prefill records one scope per layer/projection rather than per token. Its attention scope includes application of RoPE, cache appends, and attention, unlike the old sequential trace scope. A separate `rope-prepare` scope measures precomputation of angles once per position. Logical weight bytes count token-equivalent weights, not measured memory traffic or the number of physical loads.


To isolate the quantized activation policy from other differences on the pinned llama.cpp build, run:

```sh
python3 tests/diagnose_activation_parity.py /path/to/model.gguf /path/to/llama.cpp /path/to/llama-build/bin
```

This creates a temporary diagnostic binary that substitutes ggml's quantization and dot products into the new model forward path. It does **not** modify or accelerate the production engine, and is not an independent test of ggml arithmetic. In the tested model and five positions it matched llama.cpp exactly with Flash Attention disabled; auto Flash Attention still differed. This isolates the tested numerical differences but does not establish broad model parity.


### Tiled causal attention (CPU experiment)

`LlamaModel::set_prefill_attention(PrefillAttention::TiledOnline)` selects a CPU implementation of tiled causal online-softmax attention; `PrefillAttention::Strided` selects the default. It processes query tiles of four and KV tiles of 32, handles a nonzero prefix and GQA via cache strides, and uses `4 * (head_dim + 2) + 32` doubles of attention scratch per head invocation rather than a quadratic score matrix. Decode remains on the strided path. This is **inspired by FlashAttention/FA2's tiled online softmax**, not the FlashAttention-2 GPU kernel: there is no GPU backend, GPU parallel work partitioning, or FA2-equivalent performance claim. The CPU microbenchmark did not show a speed win on the tested host, so it is opt-in.

```sh
./build/cmake/attention_bench
./build/cmake/sherlock_trace /path/to/model.gguf --tiled
LD_LIBRARY_PATH=/path/to/llama-build/bin ./build/llama_compare /path/to/model.gguf --tiled
# --tiled and --no-flash can also be combined for the end-to-end benchmark.
```

For an independent F32 prefill check with the pinned reference and Flash Attention disabled, build `tests/prefill_llama_compare.cpp` with the same source files, include paths and libraries as `tests/llama_logits_compare.cpp` above, then run it on the diagnostic F32 model. It checks both CPU attention modes, nonzero prefixes and subsequent decode; the original quantized-model logits still differ because of the documented activation arithmetic.


### CPU batching, threads and FFN experiment

The model defaults to one thread. Call `set_threads(n)` (1–64, including the calling thread) to create a persistent per-model worker pool; model calls and configuration remain single-caller and are not reentrant. Multi-token prefill is partitioned by four-token tiles and large single-vector projections, including the vocabulary head, by output rows. `set_fused_ffn(true)` enables an experimental prefill schedule that interleaves eight-token gate/up GEMMs and SiLU and uses one pool dispatch; this is not a single fused matrix kernel. It remains opt-in because the measured benefit was noisy and hardware-dependent. Decoder projections default to the full-precision activation path.

```sh
./build/cmake/prefill_gemm_bench /path/to/model.gguf
./build/cmake/ffn_fusion_bench /path/to/model.gguf 2
./build/cmake/head_bench /path/to/model.gguf --compare-f32
./build/cmake/sherlock_trace /path/to/model.gguf --threads 2 --fused
LD_LIBRARY_PATH=/path/to/llama-build/bin ./build/llama_compare /path/to/model.gguf --threads 2 --fused
```

`head_bench --compare-f32` expands the head weights temporarily for a separate microbenchmark; it is not the production memory layout and includes neither model loading nor expansion in timed samples. For a small exploratory activation-quantization check, add `--greedy` to `diagnose_activation_parity.py`. It compares four short, fixed greedy continuations using a **diagnostic ggml dot path** against this engine's full-precision activations. It is not a quality benchmark, does not change the production engine and cannot validate quality generally.

The optional native reference build should use the same pinned llama.cpp revision and be clearly identified, for example `cmake -S /path/to/llama.cpp -B /path/to/native-build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF` followed by `cmake --build /path/to/native-build --target llama -j`. Link `llama_compare` to that build and pass the same `--threads` for both engines. Native builds are specific to the build CPU. FP32 KV storage, Flash Attention setting, activation arithmetic, and all exclusions still need to be reported; the engines are not numerically identical by default.

### Experimental Q8 activations

`LlamaModel::set_q8_activations(true)` enables approximate, symmetric block-Q8
activations for IQ4_NL, Q4_K, Q5_0, Q5_1 and Q8_0 projections, including
the Q8_0 vocabulary head. Other formats retain FP32 activations. The default is unchanged; reset
the model before changing precision. Q/K/V share one packed input where
applicable, as do gate/up. Q5 matrices and attention-output projections are included. This
is a research path, **not a speed or quality guarantee**: on the available
virtual Intel CPU the current integer GEMM is slower than the FP32-activation
implementation, even excluding packing. Quantization can amplify tiny arithmetic
rounding differences across blocks, so the experimental mode uses consistent
single-token FP32 fallback arithmetic for unsupported matrix formats in prefill
and decode. It is not bit-compatible with llama.cpp's Q8_K activation format.

For measurements, build and run `q8_activation_bench MODEL.gguf`,
`q8_activation_model_compare MODEL.gguf`, or pass `--q8-activations` to
`sherlock_trace`. `--fused-qkv` opts into a single combined prefill pool
dispatch for Q/K/V; it is independent of Q8 activation mode. The alternating
`qkv_fusion_bench`, `q8_head_bench` and `attention_dot_bench` isolate costs. The deterministic model comparison is a smoke test, **not** a
representative corpus/perplexity evaluation; do not infer production quality.

### Chunked prefill and decode scheduling experiments

`prefill(tokens, false)` commits a non-final prompt chunk without computing
the vocabulary head; it returns an empty vector. Call `prefill(last_chunk)`
when logits are needed. This is a building block, **not** a continuous-batching
scheduler, paged KV cache, request cancellation mechanism, or serving API by itself.

`set_decode_ffn_parallel(true)` opts into one worker-pool dispatch over gate
and up rows for decode; default is off. This differs from parallelizing each
small projection separately. `decode_ffn_bench MODEL.gguf` alternates this
option, and `chunk_prefill_bench MODEL.gguf` compares intermediate-head policy.
`kquant_bench` measures Q5_K and Q6_K GEMV with scalar and AVX2 dispatch.

The suggestion documents contain wider scheduler, MoE and GPU proposals and
unverified hardware/performance claims. None should be treated as implemented
or as a guarantee: there is no HIP backend, paged KV or measured Zen 3 result
in this prototype. Caller-driven continuous batching is supported.

Q8 activation GEMM now specializes 8/4/2/1-token tiles. On supported x86
`q8_tile_compare MODEL.gguf` alternates the former dynamic loop against the
specialized implementation. `head_transposed_bench` is an isolated experimental head-layout benchmark.
`set_packed_q8_head(true)` explicitly enables this layout in the model for
FP32-activation Q8_0 head GEMV, returning false if unsupported. It retains a
second representation of the head weights; query `packed_q8_head_bytes()` for
its logical size and disable it with `set_packed_q8_head(false)`. Identical live
instances in the same process can share this immutable layout; the reported
per-instance sizes are then not additive. This allocation
is outside the model's weight allocation limit. The default remains off;
`fp32_head_model_bench MODEL.gguf` measures model decode and setup cost.
The result is mathematically FP32 activation arithmetic but floating-point
accumulation order differs, so it need not be bit-identical.

### RUN-012: compact optional head and timing scopes

The opt-in packed Q8_0 head keeps FP16 weight-scale bits instead of expanded
FP32 scales. For the 32,000 × 288 fixture the extra copy is 9,792,000 bytes
(previous layout: 10,368,000); the original tied embedding/head is still kept.
This is a storage reduction, not a demonstrated general speedup. `sherlock_trace`
now reports scratch initialization, RMS normalization, and caller pool wait;
the wait is nested inside operation scopes, not an additional cost. Run
`pool_dispatch_bench` for a no-useful-work dispatch baseline. See RUN-012 in
`.opencode/sherlock-analysis.md` for sample distributions, caveats and the
still-pending FP32 GEMM and ggml-compatible Q8 experiments.

### RUN-013: row×token GEMM and ggml Q8 research

The former model-level `set_prefill_rows2` option was removed after its
substantial regression versus GEMM8; its unused research kernel was removed in RUN-033. The optional
`ggml_q8_format_compare` benchmark requires an independently built reference
library: configure with `-DGGML_REF_LIBDIR=/path/to/llama-build/bin`. It uses
reference Q8_0/Q8_K quantizers and generic dots, adapts blocks to our existing
Q8 kernel, and counts conversion; it does not implement a native ggml Q8 mode
in the model. See Sherlock RUN-013 for results and quality limitations.

### RUN-014: full-model GGML reference quality smoke

`ggml_full_model_quality` compares engine FP32 and experimental Q8 activations
with the pinned llama.cpp GGML CPU reference on four short text passages.
Configure with both `LLAMA_REF_SOURCE` and `GGML_REF_LIBDIR` pointing to a
matching reference build. These are teacher-forced smoke tests, not a
representative quality benchmark, and do not implement GGML Q8 activations
inside this engine. See Sherlock RUN-014 for both Drive model results and
architecture/split-model limitations.

### RUN-015: Flash reference comparison and packed-head conversion

`llama_compare` accepts `--flash` to force llama.cpp Flash Attention on and
`--no-flash` to force it off. This is reference attention only; this engine's
CPU tiled attention is not GPU FA2. The opt-in packed Q8 head now converts
its FP16 scales with F16C when supported and falls back otherwise;
Runtime CPU detection selects the safe fallback automatically. Historical two-model
samples and precision/host caveats are in Sherlock RUN-015.

`set_short_prefill_parallel(true)` is an experimental two-thread schedule
for exactly eight prefill tokens when fused QKV/FFN are enabled; other lengths
are unchanged. Local results and constraints are documented in RUN-017.

The optional packed Q8_0 head supports `set_packed_head_four(true)`, an
experimental F16C four-chain FP32 dot reduction. It changes rounding and falls
back when F16C is unavailable or disabled. Initial local model benchmarks and
parity checks are in RUN-018; the packed-head memory copy is still required.

Experimental `set_ggml_q8_activations(true)` routes supported weight types
through in-engine ggml-style Q8_0, Q8_1 and Q8_K activations; unsupported
types fall back to FP32. This is an adapted internal layout, not full ggml
execution parity. It was slower on TinyLlama in initial local measurements;
see RUN-020 for quality checks, reference comparisons and limitations.

`set_integer_q8_head(true)` opts into an extra 8-row Q8_0 packed head for
Q8 activations. It supports multi-token dots and adds a full head-sized weight
copy; it requires AVX2/FMA/F16C and returns false otherwise. RUN-021 documents
packing cost, kernel and model timings, llama.cpp CPU comparisons, and quality
limitations. It does not optimize quantized FFN projections.

RUN-022's full CPU audit is in `docs/SHERLOCK_FULL_CPU_AUDIT.md`. Optional
`set_integer_iq4_ffn(true)` expands IQ4_NL gate/up weights into an integer
multi-row layout. It costs extra memory, affects only Q8 activations, preserves
the tested lane reduction order, and remains experimental.

`set_q4k_scale_cache(true)` is an opt-in Q4_K FFN-down integer-kernel
experiment that reuses per-block scales without an extra weight copy. RUN-023
records the reference graph instrumentation overhead, tests and comparison.

RUN-024 adds an opt-in IQ4 QKV rows8 cache (`set_integer_iq4_qkv`) and a
normal-graph llama.cpp CPU dispatch probe. See
`docs/SHERLOCK_RUN24_CPU_DISPATCH.md` for setup cost, perturbation and parity.

RUN-025 adds an optional Q5_0 attention integer layout and paired benchmark
noise diagnostics. It is workload-dependent; see `docs/SHERLOCK_RUN25_Q5_NOISE.md`.

See [RUN-026: scalar correctness and open architecture gates](docs/SHERLOCK_RUN26_REFERENCE_GATES.md) for current FP32 baseline, matched llama.cpp CPU comparisons and remaining gaps.

Current progress and unresolved limitations: [RUN-027](docs/SHERLOCK_RUN27_FP32_GATES.md).

See [RUN-028](docs/SHERLOCK_RUN28_INFRASTRUCTURE.md) for scratch/RoPE reuse, dispatch measurements and open limitations.

For four-token continuous batches, the opt-in `LlamaModel::set_packed_q8_head(true)` can accelerate a Q8 output head on supported CPUs, at the cost of extra memory and a one-time packing step. It is not enabled by default. The end-to-end measurements, precision caveats, and validation are in [RUN-032](docs/SHERLOCK_RUN32_BATCH_HEAD.md).

RUN-033 removes the model-level `set_decode_iq4_rows2` and `set_decode_f16c` switches (an API change), and schedules eligible four-sequence continuous FFN gate/up projections concurrently. See the [flag audit and measurements](docs/SHERLOCK_RUN33_FLAG_AUDIT.md); the remaining experimental controls have not yet all been pruned.

RUN-034 audits the remaining public switches and removes the pool-spin and packed-head F16C override controls (an API change). KV caches now grow on demand up to their configured context instead of allocating it all at admission; allocation failures may therefore occur during decoding, and reset retains allocated storage. See the [audit, external-project assessment and measurements](docs/SHERLOCK_RUN34_PRUNING_KV.md).


### Bounded microbatch queue and prepared-head sharing

`engine/microbatch.h` provides a single-submitter, caller-driven bounded FIFO
for independent sequence tokens. `enqueue` rejects a full queue and duplicate
sequence IDs; `flush` immediately executes at most the configured batch size,
returns logits in FIFO order, and retains the queue if decode throws. `cancel`
removes a queued request. The model must outlive the scheduler and callers must
not separately reset/remove queued sequences. This is not a background server,
thread-safe admission service, deadline scheduler or latency guarantee.

Packed Q8 heads of identical live matrices are shared in-process after exact
weight-byte and shape validation. A mutex serializes preparation; weak entries
retain no packed payload after the last user releases it. Original weights are
still stored per model instance. See [RUN-038](docs/SHERLOCK_RUN38_CACHE_MICROBATCH.md)
for costs, tests and limitations.

### Optional llama.cpp compatibility backend

An explicit external backend can run supported GGUF architectures outside the native engine. See [Run 88](docs/SHERLOCK_RUN88_COMPAT_BACKEND.md) for build instructions, validated models, API limits and numerical/performance caveats. This does not add native architecture or GPU FlashAttention support.
