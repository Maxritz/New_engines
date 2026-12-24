# Experiment log — abandoned/failed experiments (append-only)

Append-only, date-stamped log of abandoned/failed experiments. One entry per experiment. Each entry must carry: the hypothesis, the result (number/log), the reason it was failed or withheld, what remains open, a checklist link and a captured evidence path. At the top: if an experiment is abandoned because evidence is missing, the log records that explicitly — "unknown / not run" is an allowed entry.

Rules: no claim of improvement, correctness, or parity is allowed here unless the entry cites the same harness/geometry used to measure it. Entries are not deleted.

Linked checklist item: `docs/CPU_EXECUTION_CHECKLIST.md` §7 (Failure-log discipline), `docs/VELTRA_DESIGN_INPUTS.md` §5 (failure-log discipline, evidence, acceptance gates).

---

### 2026-12-23 / 2026-12-05 — Prefill multi-row kernel regression; not promoted
Checklist: `docs/CPU_EXECUTION_CHECKLIST.md` §2 — CPU tiled prefill / split-history (unchecked), §2 — Q8 packing/extremes (unchecked).
Hypothesis: a two-row Q4_K kernel reusing one loaded Q8_K activation vector and a four-token experimental GEMM should cut prefill time, per the RUN-027/028 microbench.
Result: single-kernel microbenchmark `0.03533 / 0.04056 ms` (rows2 reference vs rows2 median) — slower; the model-level `set_prefill_rows2` control was removed after an un-interleaved regression; `ENGINE_EXPERIMENTAL_DEQUANT_GEMM` (Q8_0/Q6_K four-token GEMM) measured regressed in model prefill — both are off by default and not selected by the model.
Reason: on the target real-model shape, the kernel did not beat the existing cached-scale AVX2 kernel (0.04056 ms vs 0.03533 ms median) and host drift made the end-to-end test unreliable — no end-to-end or cross-ISA speedup claim was made.
Remaining: measured clean-A/B evidence would be required before any promotion; the low-level `gemv_q4k_q8_rows2_experimental` and the experimental Q8_0/Q6_K batch tiles remain experimental/off by default.
Evidence: `docs/SHERLOCK_RUN27_FP32_GATES.md`, `docs/SHERLOCK_RUN28_INFRASTRUCTURE.md` (rows2 regression, "not promoted" notes).

### 2026-12-23 — DeltaNet per-token allocation; abandoned after build-time trial paths were rejected
Checklist: `docs/CPU_EXECUTION_CHECKLIST.md` §2 — HybridState workspace reuse is `[x]` (not failed); the finding is recorded for honesty.
Hypothesis: per-layer scratch allocation per decoded token was a hot-path waste; reusing sequence-local workspace should cut allocations without changing math.
Result: RUN-27's workspace reuse landed and `[x]`-checked; a subsequent per-token-iteration scratch plan was rejected in RUN-028-era documents as prone to double-allocation on rewind. The actual workspace-reuse path remained.
Remaining: nothing outstanding; logged to keep the abandoned-variant decision explicit.
Evidence: `docs/SHERLOCK_RUN28_INFRASTRUCTURE.md` (re-uses + no promotion), `docs/SHERLOCK_RUN93_SPLIT_HISTORY.md`.

### 2026-12-23 — Real Tiny-MoE Q8 split vs unsplit mismatch (RUN-95), fixed in RUN-96
Checklist: `docs/CPU_EXECUTION_CHECKLIST.md` §1 — Tiny-MoE (unchecked).
Hypothesis: Q8 split and unsplit Q8_0 output should be bit-identical for the same state, so no extra semantic scratch would be needed beyond layer-0 input equality.
Result: RUN-95 exposed real Tiny-MoE mismatch between split and unsplit Q8 (max ~1.4e-6 on Kcur stage), despite the two paths looking bitwise-compatible. RUN-96 reconstructed a bounded 64-row full-width down tile from top/bottom split slices, packing the full intermediate once before the Q8 dot. Real-file same-model split/unsplit Q8 outputs now agree exactly for all four tokens; route orders 0/12 mismatches eliminated to 0.
Remaining: split/unsplit Q8 parity is established for that model/token count, but tokens 1–3 still drift (0.296113 / 0.203306 / 0.165638 → 0.536536 / 0.380495 / 0.387768 in the faithful path after the Run-104 rms_norm restoration); strict-split 32-column block fails on the real file (see 2026-12-23 entry below) — not closed.
Evidence: `docs/SHERLOCK_RUN95_SPLIT_Q8_CACHE.md`, `docs/SHERLOCK_RUN96_SPLIT_Q8_REDUCTION.md`, `docs/evidence/run99-tiny-moe-fresh.txt`, `docs/evidence/run105-real-weights/tiny-moe-real-ggml-q8.txt`.

### 2026-12-22/23 — Quantized-logit drift: faithful q8 path; not resolved
Checklist: `docs/CPU_EXECUTION_CHECKLIST.md` §1 — Tiny-MoE (unchecked), §1 — Qwen3.5/Bonsai (unchecked).
Hypothesis: same-model token-0 diffs are fine (3.8147e-06 / 2.86102e-06 paths), but tokens 1–3 remain in the 0.2–0.5 range while argmaxes still match — the residual is the layer-10/11 Q4_K threshold-amplification chain, not ggml replication.
Result: Fresh-build evidence (Run 99, fresh Run 105): faithful path token 0 2.86102e-06/3.8147e-06; tokens 1–3 0.296113/0.203306/0.396603 (Run 103 baseline) and 0.536536/0.380495/0.387768 (Run-104/105 post-rms_norm-fix); default FP32-activation diagnostic is strictly worse (0.403437/0.930955/0.831987/0.821181). Falcon-H1 post-token-0 drift is unchanged (0.00244/25.7255/37.5165/49.449; fp32 diagnostic 130.525/30.7567/44.5342/42.0071 — worse, not better). Qwen3.5 token-2 argmax differs (native 220 vs ref 17933).
Reason: quantized error is accumulating through the layer-10/11 thresholds and the q8 packed path; scalar/AVX2 parity tests are self-consistent, and argmax identity has nothing to rule out; no numeric fix was claimed or made.
Remaining: the layer-10/11 chain is unresolved (not fixable by ggml replication); numeric stabilization remains open for the long-context and multi-prompt parity gates.
Evidence: `docs/evidence/run105-real-weights/tiny-moe-real-ggml-q8.txt`, `docs/evidence/run105-real-weights/tiny-moe-real-default-fp32.txt`, `docs/evidence/run105-real-weights/falcon-real-stages.txt`, `docs/evidence/run105-real-weights/falcon-real-fp32.txt`, `docs/evidence/run105-real-weights-summary.md`.

### 2026-12-23 — Strict-split-q8 native reject on the real Tiny-MoE file
Checklist: `docs/CPU_EXECUTION_CHECKLIST.md` §1 — Tiny-MoE (unchecked).
Hypothesis: same-file split Q8 should work for all blocks including the strict 32-column block.
Result: `moe_real_llama_compare MODEL --strict-split-q8` exits 1 with `expert split must be within hidden width and quantization aligned` from `src/llama_model.cpp:250` (32-column block requires `32 < hidden (2048)` and `32 % down.column_block() == 0`; the check rejects it). The non-strict `--split-q8` path works and is bit-identical to unsplit.
Reason: 32-column block against this Q4_K file is rejected by the conservative alignment rule, not by any measured mismatch — recorded honestly.
Remaining: strict-split real-file parity remains open; the synthetic split-fixture ctest passes but does not cover real file.
Evidence: `docs/evidence/run105-real-weights/tiny-moe-split.txt`, `docs/evidence/run105-real-weights/tiny-moe-split-default.txt`.

### 2026-12-22 — Prefix/radix cache, prefix-cache slot discipline, paged KV
Checklist: `docs/CPU_EXECUTION_CHECKLIST.md` §2 — Paged CPU KV / shared prefix radix / copy-on-write (unchecked).
Hypothesis: prefix/radix cache with bit-verified restore would reduce repeated-prefix prefill and memory.
Result: no implementation — KV manager is flat; no paging/radix/CoW; no cache-hit accounting. Explicitly not implemented (not yet abandoned on evidence; not started pending design acceptance).
Reason: out of scope for the verified-capture sessions; the minimal gap is recorded so it cannot be silently dropped.
Remaining: bit-verified prefix-cache design, acceptance gates, and mixed-prefix hit/miss tests (the Veltra-derived design inputs §4/§5; see the new Item 3).
Evidence: `docs/CPU_EXECUTION_CHECKLIST.md` §2 (unchecked), `docs/VELTRA_DESIGN_INPUTS.md` §6 (cross-referenced).

### 2026-12-17 — Paged KV storage primitive (partial, not closable)
Checklist: `docs/CPU_EXECUTION_CHECKLIST.md` §2 — Paged CPU KV / shared prefix radix / copy-on-write (still unchecked).
Hypothesis: a standalone, bounded, reference-counted page arena with copy-on-write detach and an explicit fork/trunk visibility mask would give the engine a safe KV sharing primitive without touching the decoder (which is flat FP32/TurboQ4 KV today).
Result: `include/engine/paged_kv.h` + `src/paged_kv.cpp` (engine_cpu) landed — `PagePool` (bounded arena, refcounts, `make_writable` CoW) + `PagedKV` (bind/clone_from/clone_prefix_from, `writable_page` CoW detach, `truncate`, `reset`, trunk region read-only, fail-closed returns). `tests/paged_kv_test.cpp` exercises paging/refcount/CoW/truncate/fork/clone_from/move semantics; registered as `paged_kv_test` in CTest. Built with the manual g++ recipe (cmake absent). All page payload bytes are bytes — caller owns the row layout (rows_per_page, row width).
Reason: prefix-cache line (2026-12-24) is PARTIAL with no paged/radix; this is a storage-primitive step, not an integration claim.
Remaining: not wired into the decoder/prefill path, no shared prefix radix index, no chunk/fork/replay/cancellation/rollback/allocation-failure gates, no concurrency, no model-level integration — the §2 item stays `[ ]`-unchecked.
Evidence: `tests/paged_kv_test.cpp`, `docs/CPU_EXECUTION_CHECKLIST.md` §2 (PARTIAL line, same file), and `docs/VELTRA_DESIGN_INPUTS.md` (§3/§4) as design inputs only.

---

*Recorded entries — see `docs/EXPERIMENT_LOG.md` (this file); the table is intentionally exhaustive as of 2026-12-23.*
