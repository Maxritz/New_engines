# RUN-046: usable inference changes, speculation groundwork, FFN group probe

## Outcome and limits

It is possible to change head/FFN implementations while keeping a usable engine, but **usability has to be measured**: an exact path must preserve the all-logits/FP32 contract within its existing tolerance; an approximate path needs separate, explicitly opted-in quality and latency evaluation. A sparse head, lossy FFN, or new trained model must not silently replace the existing path. No top-k-only API was added.

This run adds a **sequence rewind building block**, and measures an FFN pruning hypothesis; it does **not** implement speculative generation, a sparse FFN/head, SFI or CED, and does not demonstrate a latency improvement or a <10 ms result. The prior exact all-logits path remains the default. The full user's requested pending work remains open; see below.

## Sequence rewind: useful speculation groundwork

`LlamaModel::rewind_sequence(id, position)` discards a committed suffix from all layer caches, preserving the prefix. It checks the ID, requested length and every layer's cache-length invariant before modifying any layer, and changes no other sequence. Invalid positions throw; rewinding to current position is allowed. Cache capacity is retained (no memory release guarantee). A position is **not a durable checkpoint handle**: the caller must ensure it refers to the current prefix, and coordinate with the caller-owned microbatch scheduler, whose queued tokens are not changed. The model remains non-reentrant. This is a primitive, not a complete transaction over sampling, output emission or scheduler state.

Validation:

* Dense and restricted MoE synthetic fixtures test suffix discard/replay against sequential models, all-layer KV, unchanged adjacent sequence, rewind to zero/current, and invalid ID/length. Release CTest **13/13**; forced-scalar model test **1/1**; ASan+UBSan model test **1/1**, leak detection disabled.
* Real Tiny-LLM paired-prefix test rewinds four sequences after four extra tokens, then compares them with four untouched controls through eight subsequent steps: **1,024,000 logits, max absolute difference 0**, same batch layout. This is a within-engine replay test, not an external reference or all-architecture guarantee. [Output](evidence/run46/rewind-real.txt).
* Independent F32 llama.cpp oracle on the unchanged main inference path: **4,160,000 logits, max absolute error 1.43051e-5, zero tolerance failures**, same settings and fixture as RUN-043. [Output](evidence/run46/oracle.txt).

Speculative decoding still needs an efficient **same-sequence multi-position target verifier returning all candidate logits**, selective commit/rollback, correct EOS and sampler behavior, a drafter and end-to-end economics. Calling the existing one-token API repeatedly is correct only if integrated carefully, but cannot by itself provide parallel verification speedup. Heterogeneous vocabularies additionally require correct tokenizer mapping and rejection-sampling support. No claims of speed or distribution preservation are made for the groundwork alone.

## FFN group-selection diagnostic

`ffn_group_probe MODEL GROUP_SIZE` observes the already-computed FFN SwiGLU outputs in the existing FP32 path for the same four synthetic token streams ×32 steps as the short decode benchmark. For each token and each layer, it divides the hidden dimension into contiguous groups (including a partial final group) and chooses the top ceil(groups/2) by **sum of squared post-SwiGLU activation values**. It reports the mean fraction of that activation energy retained and, separately, the fraction of group IDs in the union across the four tokens. It measures neither end-to-end output quality nor speed. The mask is an **oracle using already-computed activations**, not a WIDE router and not evidence those gates can be predicted cheaply; values are measured after both gate and up projections have already run. Activation energy is not the magnitude of the down-projection contribution or a guarantee on model logits/quality. The observer disables the direct-head fast path and perturbs execution; no runtime timings are taken.

Fixture: Tiny-LLM Q4_K_M SHA-256 `9db93f52244f962b30bca9ca685c9aa3d388dfa6645d15eed3144fa5aa61b4af`, Release, 2-thread shared Intel Xeon VM. There were 32 layer-batches / 128 stream observations (this fixture has one observed dense FFN layer). All observations use synthetic teacher-forced token IDs, contexts 0–31; the group-size runs repeat the workload separately.

| Contiguous group size | Mean retained activation energy | Mean four-stream union fraction |
|---:|---:|---:|
| 16 | 80.63% | 88.18% |
| 32 | 75.07% | 88.28% |
| 64 | 70.48% | 88.87% |
| 128 | 65.82% | 85.94% |

[Raw output](evidence/run46/ffn-group-probe.txt). With group size 32, each stream retains half the groups but collectively they use ~88% of groups on average. A kernel that processes the **union** for all four streams could therefore skip only ~12% of group IDs in this toy workload before overhead, not 50%. Per-token sparse execution may avoid that union work but sacrifice the current batch's weight reuse and add gathers, masks and branching; this probe does not establish which design wins. Different inputs, layers, model scales, router training and group layouts can change the answer. This evidence suggests measuring per-token versus shared group scheduling, not rejecting WIDE or extrapolating to real tasks.

## Remaining work and gates

1. **Head/FFN exact performance:** further kernel/layout candidates, controlled alternating end-to-end A/B, independent all-logits oracle and physical target hardware. This run did not alter head/FFN math. Earlier Q8-head approximation changed 3/128 top-1 predictions, and whole-path Q8 was slower on this host (RUN-039/042); neither is a validated exact substitute.
2. **WIDE-style approximate FFN:** a trained/predictive router, supported quantized group kernels and meaningful held-out quality plus actual whole-model benchmark are still needed. Measure shared vs per-token masks and account for gate/up selection and down projection; all-active mode must match the exact reference.
3. **Speculation:** implement and test the verifier, drafter, cache/scheduler transactions, sampler, stop handling and tokenizer cases above, then measure generation separately from fixed all-logits throughput. The new rewind primitive alone does not accomplish this.
4. **SFI/long KV:** requires a suitable trained long-context fixture, full-KV retention for refresh, correct cache lifecycle, long-context quality/recall and CPU/GPU timings. Prior Planar-inspired probe is not an integrated cache. No ≥4K trained fixture or physical target CPU is currently available.
5. **Looped CED, OverFill, L0-MoE:** compatible trained models and architecture-specific cache/execution semantics are required; do not reuse arbitrary dense Llama weights as if equivalent.
6. **Comprehensive flag pruning, allocation-failure injection, broader model/quant-format validation and hardware-dependent native FP16** remain open as documented in RUN-034/040/042. No claim that all pending items are finished.

## Reproduce

Configure a Release build as in RUN-043. Run `ctest --test-dir BUILD --output-on-failure`; `sequence_rewind_real MODEL.gguf`; `ffn_group_probe MODEL.gguf 32`. The independent comparator requires the pinned llama.cpp libraries and F32 fixture specified in RUN-043. Model and build artifacts remain outside version control.
