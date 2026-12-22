# Run 94: general routed-expert Q8 activation integration

Independently implemented worker-local packed activations for the general top-k
expert path, including unsplit file-backed rows. Each worker owns its packing;
trace timing is accumulated per worker and combined by the submitter. Split-hidden
experts and unsupported types remain on the existing FP32-activation path. This
is opt-in, not a claim that all GGML arithmetic or routing matches. The
file-backed implementation materializes requested row slices and does not claim
an optimized cache kernel. The existing two-expert resident specialization is
retained.

## Same-file comparisons

Qwen3-0.6B-MoE-A0.5B-Q4_K_M, SHA-256
`4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`,
32 experts/top 16, gate/up Q4_K, down Q8_0. Four identical forced tokens,
1 CPU thread, F32 KV and FlashAttention disabled. Native and pinned llama.cpp
stage callbacks ran concurrently with the old diagnostic: **not timing data**.

| token | old max logit error | packed max logit error | packed route set mismatches / 28 layers |
|---|---:|---:|---:|
| 0 | 3.25749 | 0.0000481606 | 0 |
| 1 | 0.389074 | 0.285836 | 1 |
| 2 | 0.589947 | 0.356900 | 0 |
| 3 | 1.34449 | 0.795060 | 3 |

Packed argmax matched at all four positions; old token-zero argmax did not.
Differences later on and changed expert selections mean full parity is **not**
established. Full callback logs and route-order mismatches are in
`docs/evidence/run94/qwen3-{old,new}-stages.txt`. Two-token resident vs file
cache outputs matched exactly for zero and 16 MiB budgets (both 2688 file reads);
prefill/decode, 1/2-thread and rewind self-consistency also passed. This is not
a cache-performance benchmark.

## Tests and performance

A deterministic 8-expert/top-4 Q8_0 fixture exercises resident serial/parallel,
cache budget zero and 1 MiB, prefill, decode, rewind and reset. The fixture
passes a strict 1e-5 intermediate/logit and expert-set comparison to pinned
llama.cpp. Release suite 26/26, reference fixture 2/2, forced scalar model test
and ASan/UBSan model test passed; logs in `docs/evidence/run94/`.

For a limited one-thread, four-token, same-model, alternating A/B/B/A process
benchmark, the old FP32-activation general routed path took roughly 6.1–6.3 s
per round; the new packed path took 9.7–9.9 s. The outputs differ, and neither
path was compared for speed with llama.cpp; this is a correctness/performance
tradeoff, **not a speedup**. It remains opt-in. Run on a shared VM, four rounds
per process; raw data and benchmark source are retained. Investigate Q4_K Q8_K
packing/dot cost, cache copies, and fair end-to-end comparisons before enabling
by default. No source code was copied from the independent reference.
