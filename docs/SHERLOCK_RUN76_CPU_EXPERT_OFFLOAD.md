# RUN-076: CPU file-backed MoE experts

**Historical snapshot:** RUN-077 adds opt-in intermediate-dimension expert splitting and draft-route lookahead. See `SHERLOCK_RUN77_SPLIT_DRAFT_LOOKAHEAD.md`.

## Implemented

This opt-in CPU path actually reads the selected expert weights from a GGUF file during model execution rather than eagerly loading the three expert tensors at construction. The original in-memory constructor and routing remain unchanged. The file must remain immutable throughout the model's lifetime. `gguf::inspect` validates tensor extents and shapes; unsupported tensors still fail. For each true selected expert, gate/up/down projections read the corresponding complete quantization-aligned row ranges. The same matrix kernels, true router, weights and accumulation order run on those bytes. Failed demand reads propagate and existing forward/KV rollback applies.

```cpp
using namespace engine::cpu;
// max_weight_bytes limits eagerly loaded non-expert GGUF tensors in this overload.
// 512 MiB bounds logical cached expert payload, not total process memory.
LlamaModel model(path, context, max_weight_bytes,
                 CpuExpertOffload{512ull << 20, true});
auto logits = model.decode(token);
model.wait_expert_prefetch(); // optional, e.g. for final statistics
const auto stats = model.expert_cache_stats();
```

The shared CPU cache is an exact byte-range LRU with a logical resident-payload budget. Decode populates it; prefill streams on misses without replacing or promoting decode entries. It uses a mutex because multiple expert workers may request ranges concurrently. A zero cache budget remains valid and reads on demand. `file_reads`/`file_bytes` count stream reads, not actual storage-device I/O. Budget and peak exclude vector excess capacity, cache bookkeeping, returned/transient copies, other weights, KV, allocator overhead and OS page cache; this is not a hard RSS cap. In particular several workers can hold transient expert slices simultaneously. This CPU-only RAM/OS-page-cache/SSD implementation has no GPU VRAM tier.

With `prefetch_next_layer=true`, the submitter applies the next layer's actual router to this layer's normalized input to predict next-layer experts, then starts **at most one** background CPU file-prefetch job. A busy job causes the next hint to be skipped; hint failures are ignored. The next layer nevertheless executes its own true router and synchronously reads any missing expert. The prediction is a simple approximation, not a reproduction of the paper's quasi-hidden representation or its approximate speculative-execution mode. Router scoring and one thread launch have overhead, cache I/O is serialized, prefetch may evict useful data, and no acceleration is assumed. Background work may outlive a forward call, including a failed call; `wait_expert_prefetch()` joins it, and destruction waits before releasing weights. The model itself remains non-reentrant. Changing phase can suppress outstanding hints; this affects performance only.

For multi-token lookahead, `prefetch_moe_experts(layer, ids)` accepts externally obtained expert IDs (for example from a routing-compatible draft), validates them, and synchronously hints the file cache. It does **not** run a draft model or construct/automatically schedule a lookahead buffer. Predictions never override true router decisions. Hints are optional and may return without caching when the budget is too small; I/O errors on this explicit API propagate.

## Validation

- Release CTest 19/19, selected scalar tests 3/3, and ASan/UBSan 3/3 (leak detection disabled): see `docs/evidence/run76/`.
- Synthetic 2-expert Llama and 8-expert Llama/Qwen3 tests compare full logits and KV with the resident path across one/two/four threads, zero/small/large cache budgets, predictor on/off, regular prefill/decode, continuous and ragged batches. A truncated-file demand-read failure tests KV rollback. A deliberately arbitrary lookahead is also checked against the true-route resident output. Tests confirm the file-backed constructor succeeds with a weight limit too small for the eager model.
- Matrix slice tests compare resident and file-backed batch outputs across Q4_0, Q5_0, Q5_1, Q8_0, IQ4_NL, Q3_K, Q4_K, Q5_K and Q6_K synthetic weights. These are not real-model accuracy tests.
- Four-stream/four-tick synthetic 8-expert Qwen-style fixture: full logits for resident, file-backed, and predictor modes were byte-identical; SHA-256 `49c8c0504a45a824036d286c47edab25b207fd2468422fee8a5d6439afc25adb`. FNV and hashes are recorded in the evidence directory.
- Six process medians (7 timed rounds each), resident/file/predict/predict/file/resident: **0.264 / 0.499 / 0.546 / 0.613 / 0.486 / 0.324 ms** on a shared two-vCPU VM. This is a tiny synthetic model with warmed OS page cache; the file-backed and prediction paths were slower here. Not a real-model, cold-SSD, RAM-pressure, target-hardware, or full-generation benchmark.

## Not yet implemented

MoEpic's partial-expert VRAM/host splitting and adaptive split optimization; a dedicated draft model or automatic draft-driven lookahead scheduler; a GPU/ROCm backend; true GPU/host/SSD residency and DMA; and real-model/target-hardware measurements. The current approach can trade eager expert RAM for per-expert reads but does not prove it prevents thrashing or improves latency. No 50 ms result, speedup, requested-hardware acceptance, or llama.cpp comparison is claimed.
