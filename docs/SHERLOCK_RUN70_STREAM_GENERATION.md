# RUN-070: bounded multi-stream generation

## Implementation

`speculative_generate_streams` adds bounded, multi-step generation on top of the existing `speculative_stream_step`. Each stream has its own output budget and stop state; active streams are grouped by `min(max_draft, remaining_budget - 1)` in first-stream order for each round. The group uses the existing cross-stream `decode_sequences` path. A stop token is committed and removes that stream from later rounds. A zero budget leaves that stream unchanged. Returned tokens, accepted counts, step counts and stop flags correspond to input order.

The call copies stream logits and RNG, snapshots each target/draft sequence position, and publishes the copies only on success. Errors rewind all involved sequence positions, including sequences processed by earlier successful groups. Observer side effects remain outside the transaction. The grouping order defines random draw order; it is not a promise of identical trajectories to independent serial generation. The function inherits the existing scheduler's plain-softmax, compatible tokenizer/proposal, prefix-logit provenance, sufficient-context and exclusive-model-use requirements. It batches across streams at each depth; it does **not** fuse a ragged target verification across speculative depth, and no speedup is implied.

## Correctness

Synthetic dense and MoE fixtures compare a mixed-budget call against explicitly repeated, identically grouped `speculative_stream_step` calls, including output tokens, accepted counts, RNG, both models' logits, and every fixture-layer target/draft KV cache. Tests cover zero budgets, stop tokens, invalid budget count, and a late context failure after an earlier group completed, verifying position, logits, RNG and KV rollback. Existing scheduler tests cover rejection and sampling frequencies. These are finite tests, not a proof of distributional correctness or a real-model oracle.

Release CTest **18/18**, forced-scalar selected tests **3/3**, ASan/UBSan selected tests **3/3** (leak detection disabled); `evidence/run70/{ctest,scalar,asan}.txt`.

## Complete-path timing

`stream_generation_bench` compares the new scheduler with target-only sampling/continuous decode, four streams × four committed tokens, two threads, depth 2. Each process runs one warmup plus five measured rounds, each with ten workloads, and alternates mode order across trials. The timed region includes sampling, draft/target decode, bookkeeping and output construction, but excludes model load, reset, initial one-token prefixes and thread setup. No stop tokens. Both paths generate the same number of tokens but consume RNG differently and therefore generally have different output histories. The benchmark checks tokenizer tokens/scores/types equality. Target is Tiny-LLM Q6_K, draft Tiny-LLM Q3_K_M: separate quantizations of the same model, **not** a genuinely cheaper independent drafter. Checksums: `evidence/run70/model-sha.txt`.

Four process medians, ms per four-stream workload:

| Mode | Process 1 | Process 2 | Process 3 | Process 4 |
|---|---:|---:|---:|---:|
| Target only | 8.405 | 8.350 | 8.078 | 8.919 |
| Stream speculation | 32.277 | 32.771 | 31.096 | 32.794 |

These runs use a shared two-vCPU Intel Xeon VM, not the requested physical Zen 3. Different token histories and noisy scheduling limit comparisons, but the tested speculative path is clearly not a demonstrated speedup. The small Tiny-LLM measurement is **not** the specified Qwen 50 ms workload and cannot establish that goal. Raw rounds, acceptance counts, steps and checksums: `evidence/run70/stream-bench.txt`.

## Remaining work

No fair same-session llama.cpp comparison on requested hardware was possible in this environment. This run does not implement depth-fused multi-stream target verification, a genuinely cheap compatible drafter, a new routed-expert/head kernel, model-backed chat/tool generation, multimodal encoders, or comprehensive pruning. Existing RUN-067–069 changes remain in the working tree. Those goals require further implementation and acceptance evidence; no closure is claimed.
