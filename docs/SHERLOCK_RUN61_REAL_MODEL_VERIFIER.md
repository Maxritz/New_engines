# RUN-061: real-model sampled-verifier tests

## Setup

Release build, two threads, shared Intel Xeon 2.60 GHz 2-vCPU virtual machine. Models were obtained from the connected Drive; SHA-256 hashes are in `evidence/run61/model-sha.txt`. Tiny-LLM Q6_K and Q3_K_M are distinct quantizations of the **same pretrained model**, not independently trained models. TinyLlama 15M Stories Q3_K_M is a separate pretrained model. These small models and shared-host timings are not representative of a production-sized workload or physical Zen 3. Model binaries are not stored in Git.

## Real-drafter paired verification

`real_parallel_verifier_bench TARGET DRAFT` samples K=4 proposals from Q3_K_M draft logits and passes those exact probability vectors to the Q6_K target. It checks equality of tokenizer strings, scores and token types. For each proposal sequence the target serial and parallel verifier run with identical uniforms and alternate order. Both include target prefill of all four proposed tokens and KV rewind; only the parallel mode can use cached, already validated and copied proposal snapshots. Each measured round has 30 independent trials, after one warmup round. A fixed one-token prefix is excluded, as are model load, pool creation and replay checks.

| Metric | Median per 30 trials, ms | Per trial, ms |
|---|---:|---:|
| Serial target verifier | 76.819 | 2.561 |
| Parallel target verifier, cached proposals | 67.409 | 2.247 |
| Parallel verifier + separately measured snapshot construction | 76.588 | 2.553 |
| Draft forward, softmax and proposal sampling | 132.011 | 4.400 |

The construction-included value is the sum of separately timed verifier and snapshot construction in the same round, not a separately timed end-to-end loop. The draft timing includes four draft decodes but not initial prefix prefill, snapshot construction, target verification, correction commit, or synchronization. It cannot be interpreted as a full-generation latency. Per-round data in `evidence/run61/real-draft.txt` show the variability.

Of 150 measured trials, 366 of 600 proposed positions were accepted; 85 trials rejected and 65 accepted all K. Serial and parallel returned identical accepted counts, next tokens, and next logits for all 150 measured trials and the 30 warmups. Position, layer-0 KV, and logits after committing the correction/bonus also matched. This tests the new parallel verifier on real target and draft weights; it is not exhaustive numerical or distributional proof, and it does not test every KV layer directly.

## Controlled model-prefill checks

`model_parallel_verifier_bench` uses model target prefill with deliberately artificial one-hot proposals and fixed uniforms to force cases; it is not a real-drafter run. It includes target prefill, verification and rewind, excluding model load and prompt prefill. Seven measured alternating rounds follow warmup; all output logits and decisions matched. Medians in milliseconds:

| Model | K | Case | Serial | Parallel cached | Parallel with fresh preparation |
|---|---:|---|---:|---:|---:|
| Tiny-LLM Q6_K | 4 | all accept | 3.023 | 2.277 | 2.877 |
| Tiny-LLM Q6_K | 8 | first reject | 3.993 | 4.218 | 5.233 |
| TinyLlama 15M Q3_K_M | 4 | all accept | 4.333 | 3.791 | 4.404 |
| TinyLlama 15M Q3_K_M | 8 | first reject | 7.837 | 7.890 | 9.492 |

Complete samples and other cases: `controlled-tiny-llm.txt`, `controlled-tinyllama.txt` in the evidence directory.

## Sampling and existing end-to-end baseline

The existing `model_sampling_primitives_bench` uses real model decode but an artificial 50%-target/50%-least-likely proposal derived from target logits, not a draft model. It includes proposal construction, sampling and 16 decode/commit steps; excludes model loading and initial prefill. Seven measured rounds. Inverse-CDF vs opt-in Gumbel medians were 29.652 vs 41.508 ms on Tiny-LLM and 40.830 vs 54.211 ms on TinyLlama; the paths use different correction RNGs and can generate different tokens, so these are not identical-token comparisons. Raw data: `sampler-tiny-llm.txt`, `sampler-tinyllama.txt`.

The existing `speculative_depth_bench` uses the **serial** depth verifier with both Tiny-LLM quantizations. It includes drafting, target verification, commit and decode, excluding load and common-prefix prefill. Four measured round medians: target-only 0.979 ms/token; speculative 2.535 ms/token. Different token paths and output counts apply. The existing `speculative_depth_real` passed its 100-trial replay/rollback test and 1,000 first-token histogram draws; see `depth-test.txt`. It does not test the new parallel verifier.

## Conclusion

The new verifier matched serial decisions on this limited real-draft test and reduced cached verification time in this run, but copying/validating proposals erased almost all the measured saving. There is **no demonstrated end-to-end speedup for the new parallel verifier**. It is still opt-in and lacks a complete integrated speculative-generation benchmark. These results do not resolve the 50 ms four-stream goal or the other outstanding integration, pruning and optimization work.
