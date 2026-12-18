# RUN-051 — batched target verification and remaining work

## Outcome

Implemented a **single-default-sequence, batched-depth greedy verifier**. Unlike the previous verifier, which batches different sequences but advances each draft position serially, this one performs one layer-major causal prefill over the draft and returns full logits for every position. It rewinds rejected suffix KV and leaves the correction or bonus token uncommitted. This is a building block, not a full speculative generator, not stochastic sampling, and not a demonstrated win over llama.cpp. Default continuous decoding is unchanged.

For one Qwen3 MoE sequence, depth four, a deliberately perfect, already-prepared draft, two threads, five alternating measured rounds after one warmup, **target-only** median verification was 331.144 ms versus 1,146.47 ms for four sequential target decodes (about 3.46× faster in this test). The measured section excludes the draft-model work and prompt setup; ideal acceptance is forced and no multi-stream workload is included. It does not show an end-to-end speculative speedup, preserve stochastic distributions, beat llama.cpp, or satisfy the requested 50 ms four-stream target. Raw samples: `evidence/run51/verify-benchmark.txt`.

A separate four-stream × four-tick baseline/current regression run (three samples per version, one process each) measured engine medians 1241.61/1206.69 ms; current llama.cpp reference median was 350.714 ms. That is not an alternating paired test and does not establish a performance change. These numbers differ substantially from RUN-050's 533/420 ms in a different sandbox session; both use the same named two-vCPU Xeon KVM topology, but host contention and build/environment differences prevent a direct speedup claim. The reference was rebuilt at pinned commit `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3` with `GGML_NATIVE=OFF`. Raw results and checksums: `evidence/run51/four-stream.txt`. We remain slower than llama.cpp on that run.

## Implementation and contract

- `LlamaModel::prefill_all_logits` accepts a nonempty causal chunk on the default sequence and returns token-major full logits (`tokens × vocabulary`). The existing last-token `prefill` contract is unchanged. Result observer stages for the new API are token-major. This may allocate substantial extra memory; the weight limit does not include output, scratch, or KV storage.
- `LlamaModel::rewind` validates all default-sequence KV lengths before retaining a prefix. Continuous sequences remain independent.
- `verify_greedy_draft_batched` validates supplied prefix logits and proposal IDs, processes the entire proposal (including the suffix that may be rejected), then keeps the matching prefix. It requires the full proposal to fit context. Errors rewind to the entry position; observers can have external side effects that cannot be undone. Empty drafts return the caller's prefix logits unchanged.
- Greedy only; the caller must track correct logits provenance, stop/EOS rules, draft generation, scheduler ownership and synchronization. No stochastic acceptance/rejection sampler, bonus-token commit, multi-request scheduler or drafter is included. Batched FP32 computations can round differently from serial decode and change argmax near ties. Thus it is **not** a bit-exact guarantee of serial greedy continuation, even though the tested cases agree.

## Correctness and regression evidence

- Fresh Release CTest **14/14**, including the optional real-Qwen tokenizer test; forced-scalar tensor/model **2/2** and ASan+UBSan model **1/1** (`ctest.txt`, `scalar.txt`, `asan.txt`). Synthetic dense, Qwen, and 8-expert/top-4 fixtures exercise all positions of rejection, full acceptance, empty drafts, strided/tiled attention, bad inputs, KV rollback and injected observer failure.
- Independent F32 llama.cpp reference comparison: 12 Qwen cases covering prefill lengths 2/4/8, empty/nonempty prefixes, strided/tiled attention, and replay after rewinding; **10,331,648 logits**, max absolute difference **1.71661e-5**, zero failures under atol 0.0005 + rtol 0.0002, FP32 KV, flash off (`all-logits-oracle.txt`).
- Independent *serial engine* comparison for all rejection positions, both attention modes, and all 28 KV layers: 10 cases, 1,519,360 logits, max absolute logit difference 1.71661e-5 and KV difference 9.15527e-5, zero tolerance failures (`real-verifier.txt`). This is not an independent KV oracle.
- Reconstructed Qwen model SHA-256 `4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`; F32 oracle was generated locally using pinned ggml and is excluded from Git.

## Q6 head candidate evaluated and rejected

Added `q6_head_bench` as a reproducible, real-weight four-token/all-logits kernel probe. An experimental F16C replacement for software half-scale conversion in the Q6 four-token kernel was tried and **reverted**: three alternating baseline/candidate process pairs had medians 20.842/18.221, 20.561/22.848 and 21.598/20.436 ms. It won two of three pairs but regressed one, with overlapping samples, no convincing end-to-end evidence and no reason to add another default kernel variant (`q6-pairs.txt`). The probe's in-process strided versus contiguous check exercises the same candidate kernel; its matching checksum is not an independent full-logit comparison between versions.

## Pending items and priorities

1. **Beat llama.cpp and 50 ms:** not achieved. Profile Q6 head and Q4_K/expert traffic on the actual target CPU, compare realistic matched prefill and decode workloads, and continue exact kernel/scheduler work with paired benchmarks and independent F32 checks. The current single-stream ideal-acceptance verifier is not evidence for this goal.
2. **Production speculation:** integrate an actual compatible drafter, correct stochastic rejection/residual sampling, EOS and stop semantics, multi-sequence target batching and transactional scheduling; measure acceptance, tail latency and full end-to-end throughput including drafter, with distributional tests. The new API does not implement these.
3. **Sparse FFN/head and long-context SFI:** require real kernels, held-out language-quality and recursive full-model tests, and paired wall-time tests on a suitable trained ≥4K model. Earlier offline probes did not demonstrate acceptable quality or speed. No approximate path silently replaces full logits.
4. **Qwen chat:** the optional adapter remains a restricted single-user template, not a native tokenizer or complete Jinja/tools/history implementation. See RUN-049.
5. **Flag pruning:** updated model/build/CLI flag inventory is `evidence/run51/flag-inventory.txt`; RUN-034 records prior removals. No flags were removed this run. Exhaustive retained-control combinations and target-hardware validation remain unfinished; an inventory alone is not comprehensive pruning.
6. **Hardware and precision:** physical target CPU measurements, robust end-to-end INT8 quality/speed, long-context KV precision comparisons and allocation-failure injection remain open. No change to the exact default was made for these experiments.
