# Greenfield LLM Engine: Component and Research Sheet

**Purpose:** Build a new inference engine from zero for **dense and MoE models**, optimized for **Zen 3 CPUs and AMD RDNA2, RDNA4, and GCN4 GPUs**, with an OpenAI-compatible endpoint.

> **Scope note:** I could not read the Markdown and text files in `New_engines`, so this sheet incorporates the requirements from our conversation and papers I could verify. It does not claim to cover suggestions that exist only in those files. Share them later and they can be merged into this document.
>
> **Correction:** My earlier answers contained unverified claims and incorrect hardware details. In particular, I incorrectly called `gfx906` GCN4. **Polaris `gfx803`, such as RX 480/580, is GCN4**; ROCm support for it is limited and version-dependent.  

---

## 1. Product Goal

Build an engine that:

- Runs **dense and MoE GGUF models**.
- Works on **CPU alone**, **GPU alone where practical**, and **CPU + GPU**.
- Supports **Windows and Linux**.
- Provides a reliable **OpenAI-compatible API** for coding tools.
- Handles long prompts without incorrect KV-cache behavior.
- Provides fast, separately optimized **prefill** and **decode**.
- Uses proven techniques by default; newer approximations are opt-in.
- Measures correctness, quality, latency, memory, and throughput.

**No engine is perfect for every model and device.** The goal is a correct, measurable, extensible engine that can be tuned for your hardware.

---

# 2. Components to Develop

## A. Foundation: Dense and MoE

| Component | Develop | Article / reference | Priority |
|---|---|---|---|
| **Model loader** | GGUF metadata and tensor loading; validate tensor shapes, offsets, quantization and architecture. Reject unsupported formats clearly. | Use the GGUF specification and compare against established implementations such as [llama.cpp](https://github.com/ggml-org/llama.cpp). | **P0** |
| **Tokenizer and chat templates** | Model-specific tokenization, special tokens, Unicode handling, prompt templates and tool-call formatting. Test against the model’s reference tokenizer. | Compare against model publisher and Hugging Face reference implementations. | **P0** |
| **Model adapters** | Separate model-specific behavior from the runtime: attention, RoPE, norms, dense FFN, MoE router, shared experts and output head. | Start with one documented dense model and one documented MoE model. | **P0** |
| **Tensor runtime** | Typed tensors, shapes, strides, memory ownership, operations and backend dispatch. A small operation graph is useful, but do not build a large compiler before the first model runs. | Engineering recommendation. | **P0** |
| **CPU reference backend** | Simple scalar implementations of model operations. Use these as an oracle for small tests. | Engineering recommendation. | **P0** |
| **Zen 3 CPU backend** | AVX2/FMA/F16C kernels, threaded execution, quantized matrix-vector and matrix-matrix operations. Zen 3 must not require VNNI. | Compare formats and results against established GGUF implementations. | **P0** |
| **Sampling** | Greedy, temperature, top-k, top-p, min-p, seed, stop tokens and stop strings. Define the order of sampling operations. | Model/runtime compatibility tests. | **P0** |
| **Correctness harness** | Compare token IDs, intermediate tensors, logits and greedy generation against an independent implementation. | Engineering recommendation. | **P0** |

**First deliverable:** one small dense model answering through a CLI on CPU, with reference-logit tests.

---

## B. Prefill and Decode

These are central to your stated problem. Build them as separate execution paths that share model semantics and cache state.

| Component | Develop | Article / reference | Priority |
|---|---|---|---|
| **Prefill executor** | Process prompt tokens in batches. Use matrix-matrix kernels and avoid computing output-head logits for every prompt position when only the final position is required. |  | **P0** |
| **Decode executor** | Efficiently process one token per active sequence, using matrix-vector kernels for small batches and batching when it is beneficial. | Engineering recommendation. | **P0** |
| **KV cache** | Append, read, reset, rewind and free attention state. Support the attention layouts required by each model. | [PagedAttention / vLLM discussion](https://arxiv.org/html/2611.05991v1) | **P0** |
| **Chunked prefill** | Split long prompts into chunks. For concurrent requests, interleave chunks with decode steps so one large coding prompt does not monopolize the engine. | Chunking reduces stalls for other requests but can increase the chunked request’s TTFT; benchmark the trade-off.  | **P1** |
| **Prefix cache** | Reuse KV state for an **identical token prefix**, including common system prompts and prior conversation turns. | **SGLang / RadixAttention**:  | **P1** |
| **Paged KV allocation** | Allocate fixed-size KV blocks on demand; share and evict safely. Useful for concurrent requests and long contexts. | PagedAttention and RadixAttention address complementary cache-management problems.  | **P1** |
| **Optimized attention** | Start with correct attention; add tiled, online-softmax attention and architecture-specific kernels after parity tests pass. | FlashAttention-style tiled attention reduces attention-memory traffic.  | **P1** |

### Critical correctness rule

Do **not** assume that arbitrary unchanged text after an edited section has reusable KV state. In a causal transformer, later states depend on earlier tokens. Reuse an identical prefix; anything beyond it needs a specifically validated recomputation method.

---

## C. MoE Components

| Component | Develop | Article / reference | Priority |
|---|---|---|---|
| **MoE router** | Correct top-k selection, gate weights, normalization, shared experts and architecture-specific routing. | Model’s own technical report and configuration. | **P0 for MoE** |
| **Expert execution** | Gather tokens by expert for prefill; execute selected experts; scatter and combine outputs. Keep a correct simple decode path. | Engineering recommendation. | **P0 for MoE** |
| **Expert residency manager** | Track which experts are in VRAM, RAM or on disk. Start with demand loading and a simple eviction policy; add smarter policies after measurement. | **CCAMoE** discusses GPU expert caching under memory constraints.  | **P1** |
| **Expert prefetching** | Predict future expert needs and load weights asynchronously. **Treat predictions as hints:** the actual router remains authoritative. | **Speculating Experts** uses internal representations to predict future expert selection.  | **P2** |
| **CPU/GPU expert placement** | For a missing expert, compare CPU execution against transferring it to GPU. Base the choice on measured transfer and execution time. | **Adaptive Expert Assignment** studies splitting expert execution across CPU and GPU according to workload.  | **P2** |
| **MoE telemetry** | Report selected experts, cache hits/misses, transferred bytes, load time and per-layer execution time. | Engineering recommendation; required to tell whether caching or computation is the bottleneck. | **P1** |
| **Expert folding** | Add calibrated expert folding as an **optional approximate mode**, never silently enabled. Evaluate quality and coding behavior against the full model. | **ExFold**, your linked paper, uses phase-specific expert selection and calibrated projections. Its reported speedups were measured on its own setup, not your AMD hardware.  | **P3: research** |

### Expert folding: how to use the paper

Develop an optional component:

```text
calibrate model on representative text
    → save calibration data
    → run full model by default
    → enable folding only when requested
    → compare speed, task quality and output lengths
```

ExFold proposes token-level folding for prefill and batch-level expert-pool folding for decode. **Neither its speedup nor quality retention is guaranteed for your models or hardware.** 

---

## D. Speculative Decoding

| Component | Develop | Article / reference | Priority |
|---|---|---|---|
| **Draft/verify framework** | Propose tokens, verify with the target model, accept or reject correctly, and roll back rejected KV state. Start with greedy verification. | Engineering recommendation. | **P2** |
| **Separate draft model** | Allow a smaller compatible model to propose tokens. Report acceptance rate and end-to-end speed, including draft cost. | **SpecMoEOff** combines speculation and offloading with hardware-aware tuning.  | **P2** |
| **Prompt / suffix lookup** | Propose repeated token sequences from the existing context. Useful to test for coding, but only keep it if verification gives an end-to-end win. | Engineering recommendation. | **P2** |
| **MTP support** | Add model-specific multi-token prediction heads where the model and format provide them. Verify target outputs. | Model-specific implementation and reference tests. | **P2** |
| **MoE self-drafting** | Investigate drafting using a reduced or cached expert set, while verifying against the full target model. | **SpecMoE** studies self-assisted MoE speculation.  | **P3: research** |
| **Draft-guided prefetch** | Use draft information as a hint for expert transfers; cap prefetch work so it does not overwhelm the system. | **SP-MoE** combines speculation, expert prefetch and an empirically profiled cutoff policy.  | **P3: research** |
| **Cache-aware speculation** | Investigate whether drafting with resident experts saves enough VRAM and time to beat a separate draft model. | **CCAMoE** combines cache-only drafting with expert-cache updates.  | **P3: research** |
| **Multi-step expert lookahead** | Evaluate whether a quantized drafter can help predict future expert demand. | **Specter** studies quantized drafting for speculative expert offloading.  | **P3: research** |

**Important:** A draft is allowed to be approximate; the verified final output must follow the selected target-model verification algorithm. For stochastic sampling, that requires the correct acceptance and correction procedure—not just comparing token IDs. 

---

# 3. Hardware Backend Plan

## Zen 3 CPU

Develop:

1. Scalar reference kernels.
2. AVX2/FMA kernels for dense and MoE operations.
3. Quantized decode kernels for the formats found in your chosen GGUF models.
4. Batched prefill kernels.
5. Thread-count and affinity tuning based on measurements.

**Do not assume VNNI is available on Zen 3.** Also, my earlier “32 KB L2 per core” statement was wrong; do not use it for design decisions.

## RDNA2 and RDNA4

Develop:

1. A common GPU backend interface.
2. A **Vulkan backend** as a portable option.
3. An **optional HIP backend** where the GPU, OS, driver and ROCm version are supported.
4. Separate kernel tuning and correctness tests for each GPU generation.
5. VRAM budgeting for weights, KV cache, scratch buffers and expert slots.

RDNA4 includes `gfx1200` and `gfx1201` devices in AMD’s published GPU specifications. 

**Do not use my earlier blanket statements about RDNA instructions, matrix support or Vulkan-driver behavior as a specification.** Check the actual device, compiler, driver and generated kernels, then run correctness tests.

## GCN4

Develop a **separate compatibility target**, not an assumption that modern HIP kernels will work unchanged.

- Confirm the exact GPU and `gfx` identifier.
- Test Vulkan and driver availability on the actual OS.
- Check ROCm/HIP support for that exact version and device.
- Provide CPU fallback and clear unsupported-feature errors.

Polaris `gfx803` is a GCN4 target, and its ROCm support is limited.  

### Recommended backend decision

**Use a portable core with optional Vulkan and HIP backends.** This gives you a path for older devices without making modern AMD optimization depend entirely on one API.

Neither Vulkan nor HIP is “zero dependency”: both require an appropriate runtime/driver, and HIP has additional build/runtime requirements.

---

# 4. OpenAI-Compatible Server

## Build first

| Feature | Requirement |
|---|---|
| `GET /v1/models` | List available model IDs. |
| `POST /v1/chat/completions` | Messages, sampling options, usage and finish reasons. |
| Streaming | SSE with correctly formed incremental chat-completion chunks. |
| Tool calling | Parse supported tool definitions; return correct tool-call IDs, names and JSON-string arguments. |
| Errors | Clear structured errors for invalid requests, unsupported parameters and unavailable models. |
| Cancellation | Stop generation and release request resources if the client disconnects. |
| Security | Bind to localhost by default; optional API key and explicit network exposure. |

## Add after the core works

- `POST /v1/completions`
- Structured output / JSON-schema constraints.
- `POST /v1/embeddings`, **only for models that support embeddings**.
- `POST /v1/responses`, once its separate request and streaming semantics are implemented.
- Anthropic-compatible `/v1/messages` as a **separate compatibility layer**, if required by your client.

**Compatibility rule:** implement and test each endpoint’s actual schema. Do not advertise unsupported parameters or claim full OpenAI compatibility simply because one endpoint returns JSON.

---

# 5. Scheduler and Memory Management

| Component | Develop |
|---|---|
| **Request scheduler** | Start with one request; then support a queue, cancellation and resource limits. |
| **Continuous batching** | Add and remove active sequences between execution iterations. |
| **Phase-aware scheduling** | Set independent prefill and decode policies, but measure before choosing defaults. |
| **Memory budgeter** | Account for model weights, KV cache, expert cache, temporary buffers and safety margin. |
| **CPU/GPU transfers** | Minimize synchronization and copies; overlap transfers with compute only when measurements show a win. |
| **RAM and disk tiers** | Start with memory-mapped files and OS caching. Add direct I/O and asynchronous storage paths only if actual workloads justify them. |
| **Autotuner** | Test a small number of safe configurations on the user’s hardware and save measured choices. |

**Correction to my earlier advice:** Do not start by rebuilding an assumed high-performance direct-I/O system, use fixed queue depths, or assume a particular bandwidth. I did not establish those prior numbers for your new engine.

---

# 6. Testing and Benchmarking

## Correctness gates

| Gate | Pass condition |
|---|---|
| **Loader** | Valid real files load; malformed and unsupported files fail safely. |
| **Tokenizer** | Token IDs and special-token behavior match the reference across code, Unicode and multilingual text. |
| **Dense model** | Layer outputs and logits agree with a reference within defined tolerances. |
| **MoE model** | Router selections, weights, expert outputs and combined logits match the reference within defined tolerances. |
| **Prefill/decode** | Processing the same tokens in different chunk sizes produces equivalent results within tolerance. |
| **KV state** | Reset, cache reuse, rewind and cancellation do not corrupt subsequent requests. |
| **CPU/GPU** | Every supported backend passes numerical tests on the actual target GPU. |
| **API** | Automated tests cover streaming, errors, tool calls, cancellation and concurrent requests. |
| **Approximation** | Folding or pruning is tested separately against the full model. |

**Numerical policy:** Correct floating-point CPU and GPU implementations are not necessarily bit-identical. Use documented tolerances for cross-backend comparisons; require bit identity only for paths specifically designed to guarantee it.

## Performance report

For each model, hardware configuration and context length, report:

```text
Prompt tokens / generated tokens
Time to first token (TTFT)
Prefill tokens per second
Decode tokens per second
Time per output token: median and tail latency
Peak RAM and VRAM
Expert-cache hit rate and transfer bytes, for MoE
Quality / task success and output-length distribution
```

Compare against an established engine on the **same model file, hardware, context and settings**.

---

# 7. Recommended Development Order

## Phase 1 — Correct dense engine

- GGUF loader.
- Tokenizer and chat template for one model.
- Scalar CPU backend.
- KV cache.
- Correct prefill and decode.
- Greedy generation and reference-logit tests.
- Basic CLI.

**Done when:** one dense model produces correct answers and passes the prefill/decode consistency tests.

## Phase 2 — First GPU and API

- AVX2 Zen 3 optimization.
- One GPU backend and one actual AMD target.
- OpenAI-compatible `/v1/models` and `/v1/chat/completions`.
- Streaming, cancellation and API tests.
- Benchmark against a baseline.

**Done when:** a coding client can connect and generate reliably.

## Phase 3 — Correct MoE engine

- One MoE model adapter.
- Router, expert execution and shared-expert handling.
- Expert telemetry.
- CPU/GPU parity and model-reference tests.

**Done when:** the chosen MoE model is correct before expert approximation or speculative execution is enabled.

## Phase 4 — Coding workload performance

- Batched prefill.
- Chunked prefill.
- Prefix cache.
- Quantized CPU/GPU kernels.
- Expert caching and measured CPU/GPU placement.
- Concurrent request scheduling.

**Done when:** long coding prompts, multi-turn conversations and concurrent requests are benchmarked and stable.

## Phase 5 — Advanced techniques

- Speculative decoding with verification and rollback.
- Expert prefetch.
- Additional model families and quant formats.
- ExFold and other approximation research behind explicit flags.
- More GPU targets, including verified GCN4 support.

---

# 8. My Final Recommendations

1. **Build for correctness first, not paper speedups.** A fast engine with wrong tokenization, routing or KV state is not useful for coding.

2. **Choose one dense model and one MoE model as initial test targets.** Add each new architecture only after its real-model tests pass.

3. **Treat prefill and decode as separate optimization problems**, but keep their model semantics and KV state consistent.

4. **Make Zen 3 CPU inference a first-class fallback.** Build and test actual AVX2 kernels rather than assuming a newer CPU instruction set.

5. **Make RDNA2, RDNA4 and GCN4 separate tested targets.** Shared interfaces are good; assumed shared kernel behavior is not.

6. **Use the latest MoE papers as experiments, not guarantees.** Prioritize expert caching and safe prefetch before approximate folding.

7. **Ship the API early, but only claim the behavior you test.** Tool calls, streaming and cancellation matter as much as endpoint names.

8. **Keep default inference faithful to the loaded model.** Put folding, pruning and other output-changing optimizations behind explicit options.

9. **Benchmark real coding workloads.** Measure long-file prefill, repeated system prompts, tool-call turns, output length, code-test success and decode latency.

10. **Keep the first release small.** A correct dense model, a correct MoE model, one GPU path and a reliable API are a much stronger foundation than 30 partially implemented features.
