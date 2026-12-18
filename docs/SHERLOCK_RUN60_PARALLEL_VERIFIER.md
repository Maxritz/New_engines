# RUN-060: opt-in parallel sampled verifier

## Implementation and scope

`parallel_sampled_decisions` evaluates K sampled acceptance decisions over already computed causal target logits using a caller-owned thread pool, selects the earliest rejection, and samples the correction by ordered FP64 inverse CDF. The correction makes two passes, recomputing exponentials instead of allocating a vocabulary-sized residual. The all-accepted case samples a target bonus. `verify_sampled_draft_parallel` performs target causal prefill, verifies, and rewinds KV to the accepted prefix; its correction or bonus remains uncommitted. Neither is wired into the default scheduler.

Callers must supply the actual proposal distributions, valid independent acceptance and final uniforms, consistent worker floating-point environments, and stop/context handling. The pool is single-submitter and cannot be used concurrently or nested. Parallel evaluation touches suffix rows even after an earlier rejection, so malformed suffixes can throw where serial verification would not. KV rewind cannot undo observer side effects. Floating-point arithmetic and finite tests do not prove bitwise identity or exact sampling in all circumstances.

## Validation

Release CTest: 18/18. Forced scalar (`ENGINE_FORCE_SCALAR=ON`): selected model and parallel tests 2/2. ASan/UBSan: selected tests 2/2 (leak detection disabled). Evidence: `docs/evidence/run60/{ctest,scalar,asan}-noalloc.txt`. The parallel test includes 2,400 randomized serial-reference comparisons, 529 rejections and 271 bonus cases, and pool exception/reuse. In 30,000 synthetic first-token trials with target (0.1, 0.3, 0.6), observed frequencies were (0.103633, 0.301667, 0.594700). Synthetic GGUF tests cover rejection rewind, all acceptance, empty draft, input validation and observer failure. These checks are not a proof of statistical or numerical exactness.

## Measurements

Shared 2-vCPU Intel virtual machine; two verifier threads, seven measured rounds after warmup, medians in milliseconds. Results are noisy, not Zen 3 measurements. Raw per-round values are in `docs/evidence/run60/parallel-bench-noalloc.txt` and `model-verifier-noalloc.txt`. These are the measurements of the final two-pass residual implementation; earlier `*-final.txt` files predate it.

Probability-only: target logits and prepared proposals already exist; no model forward, drafting, or proposal preparation is timed. Output checksums match the serial verifier.

| Vocabulary | K | Case | Serial | Parallel |
|---|---:|---|---:|---:|
| 151,936 | 4 | all accepted | 4.780 | 2.874 |
| 151,936 | 4 | first rejected | 3.008 | 3.162 |
| 151,936 | 8 | all accepted | 7.851 | 4.557 |
| 151,936 | 8 | first rejected | 3.197 | 4.797 |

Synthetic 32K-vocabulary, width-4 GGUF, single sequence: each timed call includes target causal prefill for all K draft tokens, verifier, and rewind. Model loading, initial prompt prefill and draft-model generation are excluded. Cached uses previously prepared proposals; fresh includes their construction/copy. Synthetic deterministic proposals are not a real drafter. Logits, accepted count and token matched between modes. Fixture SHA-256 is recorded in `model-sha.txt`.

| K | Case | Serial | Parallel cached | Parallel fresh |
|---:|---|---:|---:|---:|
| 4 | all accepted | 1.641 | 1.207 | 1.667 |
| 4 | first rejected | 1.128 | 1.143 | 1.593 |
| 8 | all accepted | 3.335 | 2.164 | 3.303 |
| 8 | first rejected | 2.033 | 2.187 | 3.189 |

Cached all-accepted synthetic cases benefit here, but rejection and proposal preparation can erase the benefit. These results do not establish real-model, distinct-drafter, full-generation or end-to-end speedup. The broader 50 ms workload target, routed expert optimization, complete model-specific chat/tool and multimodal integration, comprehensive pruning, and demonstrated real speculative speedup remain unresolved.
