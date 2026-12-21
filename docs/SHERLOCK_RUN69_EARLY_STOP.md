# RUN-069: ordered early stopping for speculative acceptance

The parallel probability verifier formerly calculated every acceptance row even after a rejection made the suffix irrelevant. Workers now publish the minimum rejected or invalid row index through a relaxed atomic and stop before starting rows at or beyond an observed stop. Each worker's range is contiguous and processed in ascending order, so any row lower than the published index is still evaluated; the submitter reads statuses only after the pool joins and handles the first rejection or invalid row in order. Relaxed ordering is sufficient for the stop hint: row data are not read through the atomic, and the pool completion synchronizes worker results. A worker already evaluating a later row may finish it, and stale reads can only cause extra work. Existing whole-draft input validation, FP-environment, model-prefill and observer caveats in RUN-068 still apply.

## Measurement

Release build on a shared two-vCPU Intel Xeon KVM. The existing probability-only verifier benchmark uses prepared synthetic logits/proposals, vocabulary 151,936, depth 8, two threads, four repetitions per timing, one warmup and seven measured samples, internally interleaving serial/parallel runs. Four separate processes ran baseline/candidate/candidate/baseline. Baseline includes all RUN-067/068 changes; candidate differs in early stop. Process medians (ms):

| case | baseline 1 | candidate 1 | candidate 2 | baseline 2 |
|---|---:|---:|---:|---:|
| all accept | 3.380 | 3.517 | 3.843 | 3.523 |
| reject first | 3.567 | 1.926 | 2.059 | 3.853 |
| reject middle | 3.774 | 3.592 | 4.142 | 3.861 |

Reject-first median of process medians decreased from 3.710 to 1.993 ms (~46%); this is a conditional microbenchmark, not a claim about average workload or full generation. All-accept and middle samples overlap; a small regression is possible. Timing and checksums are in `evidence/run69/verifier-trial.txt`.

A complete-path check used Tiny-LLM Q6_K target and Q3_K_M draft, two threads, 16 output tokens, depth 3, 12 trials per round, one warmup plus five measured rounds per process, B/C/C/B. Model hashes are in `evidence/run69/model-sha.txt`; model load and shared prefix are outside timing. Parallel generation process medians were **2.741 / 2.726 / 2.867 / 2.692 ms per token**, respectively. Target-only process medians were **0.967 / 1.009 / 0.981 / 0.957 ms per token**. Paired serial/parallel histories, final logits and RNG states matched within each process. Samples overlap, so no full-path improvement is established; speculative generation remains much slower than target-only for these similarly sized quantizations, and they are not an independent cheap drafter. Raw results: `evidence/run69/generation-trial.txt`.

## Validation

Release CTest 18/18; forced-scalar selected tests 3/3; ASan/UBSan selected tests 3/3 (leak detection disabled). Added 900 repeated cross-partition cases per ordering, across 1/2/4 threads, checking that an earlier invalid row beats a later rejection and an earlier rejection beats a later invalid row. Existing 2,400 serial reference comparisons, every rejection position, invalid bonus, pool reuse and sampling-frequency tests remain. Test evidence is under `evidence/run69/`.

This does not meet the four-stream 50 ms target, demonstrate speedup against target-only decoding, establish a fair current llama.cpp comparison, or complete multimodal, chat/tool and pruning work.
