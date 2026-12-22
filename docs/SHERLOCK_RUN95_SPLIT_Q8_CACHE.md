# Run 95: split expert Q8 and exact-range cache lookup

## Implementation and bounds

Independently extended the existing Llama MoE split-hidden path: when the
existing GGML-compatible Q8 policy is enabled and all expert matrices support
it, gate/up inputs are packed per expert and each aligned down slice receives
its own Q8 activation blocks. Q4_K/Q6_K require whole 256-element blocks; other
formats follow their stored block boundaries. Top/bottom partial FP32 results
are still added, so rounding differs from an unsplit dot. Unsupported packing
falls back to FP32 activation projections. This is opt-in and does not imply
lossless output, support for other native hybrid graphs, or checkpoint parity.
Exact bytes are read on demand from the original GGUF; priority for the top
slices is retained. The file must remain immutable. Slice materialization and
packing allocate transient memory outside the configured logical cache budget.

The pre-existing exact-range, mutex-protected expert file cache searched every
entry on each operation and rescanned all protected entries on ordinary inserts.
It now indexes (absolute offset, length) and keeps separate MRU lists for
ordinary and protected ranges, with protected-byte accounting. The original
policy is preserved: ordinary insertions do not evict protected entries; priority
inserts first evict least-recent ordinary entries and then least-recent priority
entries. Equal offsets with differing lengths remain distinct. Hash-index and
list metadata, temporary copies, vector capacity and OS page cache are not
covered by the logical payload budget.

## Validation

- Release CTest 26/26; forced scalar and ASan/UBSan targeted tensor, model and
  cache tests 3/3 each; pinned llama.cpp independent synthetic MoE fixture tests
  4/4, including block-aligned split Q8, at strict 1e-5 stage/logit tolerance and
  selected expert-set checks. See `docs/evidence/run95/ctest-*-final.txt`.
- Synthetic model tests include two-expert and 8-expert/top-4 graphs, 1/4
  threads, zero and 1 MiB file cache, decode, batch prefill, rewind/reset,
  Q8-vs-FP32 dispatch and split-vs-unsplit comparisons. Quantized column slice
  tests cover Q5_0, Q5_1, Q8_0, IQ4_NL, Q4_K and Q6_K on resident/full vs file
  slice math. A 12,000-step independent linear-list oracle validates randomized
  cache hit/eviction/promotion/streaming/statistics; concurrent demand/prefetch
  stress checks exact bytes. This is not a race detector or proof of all errors.
- Tiny-Moe.Q4_K_M GGUF MD5 `42686b875636d57e93d1b4d5c11ddcbe`, SHA-256
  `c70f8bce32ee5fba3c78e176313579dc21f68ef5c4379929e06f521be9c70cb2`,
  1024-of-2048 split, file cache 16 MiB, four identical forced tokens, one CPU
  thread, F32 KV, FlashAttention disabled. Pinned llama.cpp SHA
  `de66854b32405bd7a174e32a4b7f6782cc960ed9`. Split-vs-reference max logit
  errors: 2.86102e-6, 0.536533, 0.435030, 0.299201; argmax matched 4/4; all
  selected expert sets matched but native and reference order differed in
  11–12 of 12 layers. Instrumented stage logs are diagnostics, not timings.
- On the same file, split versus unsplit native max logit differences were
  1.90735e-6, 0.416849, 0.386019, 0.443485; selected expert order matched in
  all layers. These results **do not establish numerical parity**, and a tiny
  first-token rounding difference may be amplified by later quantization but
  the cause is not proven. The printed stage-difference diagnostics were
  identical before and after cache indexing; this is not a full bitwise check.
  See `tiny-split-q8-stages.txt`, `tiny-split-vs-unsplit.txt` and
  `tiny-indexed-vs-unsplit.txt` in the evidence directory.

## Limited benchmark

Same Tiny-MoE file, 1 CPU thread, same Q8 split graph, 16 MiB cache and split
1024, four forced tokens per round, 3 rounds per fresh process in A/B/B/A
order, shared VM, no tracing. Old linear-cache per-round times were
23.8–29.3 s; indexed-cache times were 0.45–0.55 s. Each printed sampled-logit
checksum was -88.4245 in both versions. This large result is specific to this
row-sliced workload and cache configuration, not a general model speed claim;
only output summaries, not every logit, were checked in this benchmark. The
first round is a fresh process but the OS page cache was not controlled.

After indexing, a separate A/B/B/A comparison of split FP32 and Q8 policies
reported FP32 0.38–0.45 s versus Q8 0.45–0.51 s. Policies produce different
logits; no speedup is claimed for Q8. No end-to-end reference-runtime, NLL,
RAM/RSS, cold-disk, longer context, or production concurrency benchmark was
performed. Sources and raw round timings are in `bench/moe_split_q8_bench.cpp`
and `docs/evidence/run95/tiny-{cache-abba,indexed-split-abba}.txt`.

## Remaining

Diagnose real-model later-token drift and test multiple prompts and contexts;
exercise Q4_K/Q6_K split in a strict independent end-to-end fixture, Qwen3
32-expert real routing, split failure/rollback, quality/NLL, and memory usage;
audit batching, other layouts, precision modes and hybrid graphs. Evaluate
source ideas in the research register as separate scheduling work—neither paper
reviewed this run is implemented by the lookup change. The broader checklist
remains open.
