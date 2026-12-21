# RUN-075: CPU-first expert-cache groundwork

**Historical snapshot:** RUN-076 subsequently connected file-backed expert reads to inference and added opt-in predictive hints. See `SHERLOCK_RUN76_CPU_EXPERT_OFFLOAD.md`. The limitations below describe RUN-075, not the current code.

## Scope and limitations

This is an opt-in prototype, **not CPU out-of-core inference**. `LlamaModel` still eagerly reads all weight tensors into host memory during construction, and neither the cache nor replay tool supplies weights to its matrix kernels. It does not reduce inference RAM, eliminate SSD thrashing, overlap I/O with compute, predict experts, implement GPU transfers, or establish a speedup. No default inference path or numerical routing decision was changed. The environment has no confirmed target GPU. The CPU target is an experimental stepping stone toward the discussed offload work, not an implementation of any cited paper.

## Components

- `ExpertFileCache` is a synchronous, single-submitter, immutable-file range cache. Decode uses exact-range LRU; Streaming reuses existing hits but does not populate or promote, protecting decode entries during a scan. Hints synchronously prefetch only in Decode and only when a range fits. Actual reads always request the caller's exact byte range: failed or skipped hints cannot change the data returned. Invalid/truncated reads fail rather than return incomplete data. The caller must keep the file immutable.
- The budget and high-water counter cover **logical resident payload bytes only**. Returned copies, temporary read/insert copies, vector capacity, metadata, stream buffers, and OS page cache are not bounded by that number. Counters measure C++ stream reads, not physical SSD I/O. Entries deduplicate identical `(offset,size)` ranges only, not overlapping ones. No asynchronous execution is provided.
- An optional `MoeRouteObserver` records exact selected expert IDs for both specialized two-expert and general top-k paths, including continuous and ragged batches. It runs synchronously on the submitting thread before expert computation, with borrowed IDs in accumulation order (not necessarily rank order). Exceptions roll back the forward KV state, but observer side effects cannot be rolled back. It is disabled by default.
- `expert_route_replay MODEL CACHE_BYTES MAX_WEIGHT_BYTES` captures true routes from a four-stream/four-tick CPU model run, deduplicates IDs per layer event, then replays corresponding GGUF gate/up/down expert byte ranges in ascending expert-ID order. It fully loads the model first; replay scheduling is not the engine's actual parallel expert execution order and may have a warmed OS cache. It reports a byte checksum and cache statistics, not model latency. It requires a model training context of at least 256 and the current restricted model format.
- `expert_cache_replay` uses a generated synthetic file and synthetic alternating hot/decode and scan phases. It validates every byte. This test demonstrates accounting/policy behavior only, not model performance.

## Validation and results

Release CTest **19/19**, selected scalar tests **2/2**, selected ASan/UBSan tests **2/2** (leak detection disabled); raw outputs in `docs/evidence/run75/`. Unit coverage includes randomized ranges, budget/eviction, zero budget, oversize bypass, phase changes, wrong hints, read failure, and observer rollback/unchanged logits on synthetic 2- and 8-expert Llama and Qwen3 fixtures, including multisequence paths.

The synthetic 2 MiB replay (256 KiB logical cache, two-vCPU shared VM) produced identical checksums across policies. In the controlled hot/scan schedule, phase-aware mode made **232** stream reads versus **264** for always-LRU; it was nevertheless slower in these two paired runs (**45.39/43.22 ms** versus **38.10/36.96 ms**). The test includes byte validation and warm OS caching, and is not a reliable end-to-end or SSD speed benchmark. No gain is claimed.

A separate generated 8-expert synthetic GGUF route replay produced 8 router events and 156 expert component requests. With zero cache the replay read 19,968 bytes; with a 1 MiB budget it read 6,144 bytes and served 108 hits. Both produced FNV64 `10400540954658676958`. This validates the replay mechanism on a toy model only; it does not show actual SSD traffic or memory savings in inference. Fixture hashes and raw output are in `docs/evidence/run75/`.

## Next steps

Integrating actual file-backed weights requires validated GGUF slicing and quantization-aligned row ranges, a model weight representation that avoids eager expert allocation, bounded buffers with lifetime safety during parallel work, exact-router synchronous miss fallback, failure/rollback semantics, and measurements using real models with constrained RAM and cold/warm OS-cache controls. Any asynchronous or speculative hint must be optional and must not change true router selections. Compare complete-path logits/KV and end-to-end latency against the existing path before considering a default. Cross-layer prediction, draft lookahead, split experts, and GPU offload remain unimplemented.
