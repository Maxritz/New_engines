# Veltra design inputs (independent, unchecked)

This note collects the design-level ideas we may take from
[MrRetslav/veltra-public](https://github.com/MrRetslav/veltra-public)
(reviewed at commit `1886f755e5f0fe151baf9e930c35fdd5232af66f`). It is **not a
design to copy**: Veltra's `.vlt`/`.lbt`/`.i3` formats, quantized kernels (Q2_K,
IQ, nibble, LUT binary matrices), and its author-reported speed numbers are
not this project's artifacts, not its evidence, and not interchangeable with
GGUF or the pinned llama.cpp reference. Per the standing rule, every idea here
is independently specified and must be re-derived and re-verified against this
engine's own formats and tests before any code is written. No Veltra code from
this review was copied; no Veltra model, benchmark or baseline was run.

Cross-referenced existing reviews (do not duplicate their conclusions):

- `docs/SHERLOCK_RUN78_VELTRA_REFERENCE.md` — zero-copy/mmap layout, QK job
  grouping, hardware-specific tuning as an experiment, draft economics, prefix
  reuse with explicit state correctness, benchmark-methodology limits.
- `docs/VELTRA_CRITICAL_REVIEW.md` — DeltaNet/hybrid state ownership, prefix
  snapshot semantics, MTP/EAGLE architecture fit, `.vlt`
  container shape vs GGUF, and which claims are author-reported.

What is **not** already covered by those two files, and is added here as
unchecked inputs:

## 1. Hardware-aware auto-tuning (new)

Goal: a setup/tune step that reports what it needs — CPU name/ISA, physical vs
SMT core counts (via OS topology interfaces, not heuristics), hybrid P/E and
CHIplet layout, memory bandwidth — and derives: compute-thread count, pin
order, prompt-cache budget, and explicit config overrides.

Independently specified constraints:

- The unsupported-CPU fallback must be fail-closed (stop with a clear exit
  code), not a silent scalar slowdown.
- Thread selection must be a measurement with an explicit confidence rule
  (e.g. pick the smallest count at ≥95% of the best measured bandwidth), with
  a budget that ends early, and with user overrides always winning. A bad or
  stale measurement must be detectable and reported, not silently applied.
- A stored tuning profile carries its hardware fingerprint; a different
  machine or copied file must be detected and ignored, not used.
- Prefill-vs-decode thread choice is a separate knob; the tuner reports both
  rather than picking a single number.
- Hardware tuning must never be the default in a lossless path: any automatic
  choice is an explicit, logged, user-overridable default. No claim of speedup
  is valid without an interleaved measurement (see §2).

Acceptance gates:

- Topology and bandwidth probes reproduce on the reference machine and on a
  smaller fallback machine; the selection rule keeps user overrides.
- Stale/incorrect profiles are detected and ignored, with a printed notice.
- The tuner prints its final effective configuration (threads, pin order,
  cache budget, sources of each value) at startup.
- No tune-derived claim is recorded as evidence without an interleaved
  measurement on this hardware (§2).

**Thread-selection threshold and justification (written in writing BEFORE the
selection rule is built).**
Selection rule for compute-threads (prefill and decode are separate knobs):
sweep a small, bounded set of thread counts (the smallest 1..min(logical_cores,8)
points that can exceed the physical core count) measuring aggregate memory
bandwidth via a streaming-copy loop on a fixed buffer. Then pick
**the smallest thread count t\* such that measured bandwidth at t\* is
≥ 95% of the best measured bandwidth**. Tolerance is **95%**, stated here as the
rule: below 95% of best, the marginal bandwidth gain of an added thread is less
than 5% of the peak measured — i.e., the curve is flat — while thread
scheduling overhead (context-switch, cache-sharing and page-table walk cost)
grows monotonically with thread count. A 5% tolerance is consistent with the
work-stealing/scheduler literature's diminishing-returns rule of thumb; the
risk of a 5%-wrong choice is symmetric (a slightly-oversubscribed count is
still correct, just slightly worse). The sweep is capped, ends early, and
never exceeds the available hardware: it reports "physical_cores",
"SMT_cores", "logical_cores", "max_meaningful_count". No claim of speedup is
made from this selection; the user override always wins, and the interleaved
harness (§2) is the only basis for a speedup claim.

## 2. Interleaved benchmark harness + regression gate (new)

Goal: a single, reproducible way to compare two configurations: A vs B, same
model, same workload, interleaved (A/B/A/B), N repetitions, warm and cold,
with recorded distribution statistics (median, spread, sample count) rather
than a single pass.

Independently specified constraints:

- Interleaving, not sequential blocks, protects against drift/thermal
  history; cold-start and warm timing must be separated.
- A regression gate must compare medians with a tolerance and a documented
  decision rule, and must print both distributions, not just the outcome.
- Any benchmark numbers used in a checklist item or PR must cite this harness's
  output (or a documented exception), never a single-shot timing.
- The harness is separate from the engine (no `main()`, no kernel globals);
  it is test-tool code, not a feature dependency.

Acceptance gates:

- A 2-config harness that produces two reports per A/B run (warm + cold).
- A regression gate script that fails on a documented threshold crossing.
- Machine, model hash, thread/pin/config, repetition count, and distribution
  statistics all printed in the report.

**Regression-gate policy (specified in writing before the gate script is built).**
Default tolerance: the candidate is a REGRESSION if its order-balanced median
delta is greater than **2% of the baseline warm median** (i.e.
`warm_median_delta > 0.02 * baseline_warm_median`). Justification: measurement
noise on this host is ~1 ms on a ~10 ms warm median (≈10% spread, MAD 0.000 ms on
the self-test with `sleep`; real workloads may be higher but are measured and
must be small relative to the 2% budget), and any candidate whose median
regression is within measurement noise should be treated as "not a regression
beyond the tolerance"; beyond 2% is beyond any plausible host drift/thermal
“offset” and is a real regression candidate — it must be investigated, not
accepted. The absolute tolerance must be supplied as `--tolerance-pct 2.0`
(default 2.0 is only a DEFAULT; the script refuses to run without an explicit
threshold, and the gate cannot invent one). A candidate that is faster must
still be reported as such (delta < 0) but does not fail the gate. The
order-balanced delta (mean of even-indexed and odd-indexed pair deltas) is the
decision statistic, never the raw median alone, so that a host-clock artifact
cannot masquerade as a candidate improvement. The cold-first sample is
recorded but is not part of the decision statistic — build/driver warm-up must
not silently decide a gate.

## 3. Measured drift tables for lossy/approximation flags (new)

Goal: every flag that can change output (routing depth, screened output,
reduced-precision attention, etc.) publishes its measured drift on a held-out
suite of prompts: KL divergence (or equivalent) between same-flag output and
default-exact output, plus same-token frequency and any argmax-identity
rate.

Independently specified constraints:

- The table is measured on this machine with the same model and the same
  config as the §2 harness; it is not copied from any upstream report.
- The argmax-identity rate is also always published next to the KL number;
  parity claims (argmaxes) must never be presented as logit-level equality.
- Any opt-in approximation stays default-off and is labeled at its call site
  as changing the output.
- The table is regenerated on change, not committed as a static fixture.

Acceptance gates:

- The table exists for each approximation flag, with the model id, machine
  and sample counts named.
- CI does not mark such a flag "parity" on the strength of token identity.

## 4. Memory preflight (new)

Goal: before loading a model, the engine checks free RAM (working set +
model file + drafter, where applicable) and fails with a clear message
rather than paging the model in from disk silently.

Independently specified constraints:

- The check must be conservative (never claim more headroom than the OS
  guarantees) and must be overridable by an explicit flag/env with a printed
  notice.
- The check must not silently resize or pad buffers; if the model cannot be
  safely loaded, the engine stops with a clear message, not a partial load.
- Snapshot-cache sizing (e.g. prefix cache) must be bounded by the same free-
  RAM budget and by a cap, not by the model alone.

Acceptance gates:

- Failure message and exit code documented in `docs/`.
- A test that reproduces the failure on a machine with limited RAM.

## 5. Failure-log discipline for failed experiments (new)

Goal: every abandoned or failed performance/quality experiment is recorded
with a date, the hypothesis, the result, the reason it failed or was
abandoned, and what remains open.

Independently specified constraints:

- The log is an append-only note (one entry per experiment) referenced from
  the relevant checklist item or benchmark report.
- An entry is not allowed to claim an improvement, correctness, or parity
  that was not measured; it must cite the same harness as §2.
- "Unknown / not run" is an allowed and expected entry.

Acceptance gates:

- A documented log location (e.g. `docs/EXPERIMENT_LOG.md`) with at least one
  entry per abandoned or unverified §2/§4/§5 experiment from this cycle.

## 6. Cross-referenced items already in the checklist (do not duplicate)

- **Batch invariance / reduction-order audit** (§2) — Veltra self-tests
  compare batched vs token-by-token results bit for bit; this idea fits the
  existing audit item and the existing same-file split/unsplit Q8 parity
  discipline. Do not add a second checkbox; compare batched vs sequential
  on this engine's own shapes until the audit gate is closed.
- **Prefix snapshot bit-identical verification** (§2/§3) — snapshots hold
  all hybrid state (attention KV, recurrent, convolution, PLE/QSA where
  applicable); verified with a dedicated comparison against full recomputation.
  Captured in `RL`/RUN78 and the Critical Review; do not duplicate.
- **Drafter artifact separation + greedy-acceptance discipline** (§3) — the
  drafter is a separate artifact with its own pinned hash and its own
  converter; acceptance must be greedy-identical (or explicitly probabilistic)
  to the serial target. Captured in RUN78 and `docs/VELTRA_CRITICAL_REVIEW.md`;
  do not duplicate.

## 7. Naming / env-var migration discipline (small, §6)

Goal: any future rebrand or rename of config knobs and env vars must keep the
old names as documented fallbacks (like `LB_*` vs `VELTRA_*`) and must be
documented as a compatibility matrix.

Acceptance gates:

- The compatibility/migration matrix is documented in `docs/` before any
  rename lands; no knob is renamed without a documented fallback.

## Non-goals

- Importing Veltra's `.vlt`/`.lbt`/`.i3` formats, quantized kernels (binary,
  LUT, i3, IQ, nibble, Q2_K, Q3_K), EAGLE drafter files, or any of its benchmarks.
- Claiming parity, logit equality or general quality from same-engine argmax
  identity.
- Adopting any of its lossy flags (`--moe-k`, `--screen-head`, `--apex`) as
  lossless defaults. Those are output-changing and remain research options.
