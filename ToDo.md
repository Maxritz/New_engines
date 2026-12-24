# ToDo — items 6/7/8 wiring, and all other pending work

Branch: `arena/ce308bbd-new-engines` (PR #27 — opened, NOT merged).
All items below are UNCOMMITTED at the time of writing. Pending = not done,
not just deferred.

## Pending wiring/acceptance work (items 6/7/8 — integrated 2026-12-24)

These were wired into engine paths this session but remain **unchecked** —
do NOT claim them as done until the listed blockers clear.

### Item 6 — Memory preflight (wired into model ctors)
- [ ] No real-model acceptance run: every model path (`LlamaModel`,
      `FalconH1Model`, `Qwen35Model`) is wired to the fail-closed
      `preflight_load()` check (before any file is opened), but no real
      `.gguf` exists in this checkout, so the refusal path is NOT
      exercised on a real load. `tests/preflight_wiring_test.cpp` covers the
      refuse-by-cap contract with synthetic geometry only.
- [ ] The conservative working-set upper bound is simply the caller's
      weight-limit argument, not a measured weight+KV+scratch total.
- [ ] The `qwen_single_chat` example is not compiled here (requires the
      pinned llama.cpp reference + a real `.gguf`); it is code-reviewed only.

### Item 7 — Hardware-aware auto-tuning (wired into the example)
- [ ] No measured-sweep acceptance: `auto_tune_threads()` resolves via
      CLI > env > config > probe > default, but the optional measured
      bandwidth sweep is untested with a real hardware sweep in this
      session (only the probe path is test-covered).
- [ ] No interleaved measurement of the chosen threads: no speedup is
      claimed, and the example prints the configuration once at startup
      only — it does not measure itself. (Interleaved harness is item 2,
      done earlier this session.)
- [ ] `examples/qwen_single_chat.cpp` not compiled/run here (no pinned
      llama.cpp reference, no `.gguf`).
- [ ] `pin_order` / `snapshot_cache_budget` remain "not supported" /
      "not budgeted" — the engine does not implement them; the report must
      not imply otherwise.

### Item 8 — Native MTP/EAGLE-3-style drafter (converter wired; wiring demo)
- [ ] `/tmp/drafter_demo.ned` was regenerated this session (width=64 vocab=512
      max_draft=4 seed=42 → payload_sha256 `1d87b2f1…`); all prior stale
      artifacts (`/tmp/drafter_demo.ned` first generation, `/tmp/sha_verify.ned`)
      are retired/superseded. The demo artifact is synthetic — NO trained
      EAGLE/MTP weights are produced by this repo.
- [ ] `bench/greedy_verifier_bench.cpp --drafter FILE` path is code-reviewed
      and the artifact path is covered by the known-answer test, but has
      NOT been run end-to-end (it needs a real `.gguf`; no model is in this
      checkout).
- [ ] Synthetic drafter feature (`propose_logits`) is a deterministic fixture
      shim, explicitly labeled synthetic at the call site — NOT an EAGLE/MTP
      model. A real trained drafter would require a defined training
      pipeline, which is out of scope for this session.
- [ ] `/tmp/sha_verify4.ned` (width=8 vocab=16 max_draft=2 seed=7) reused
      for the known-answer cross-check; payload_sha256
      `f738dd6a…27f32` MATCH hashlib (determinism proof: regenerating the
      identical spec reproduces the identical hash).

## Pending general-engine work (not in scope this session)

- [ ] Paged CPU KV / shared prefix radix / copy-on-write: NOT implemented
      (KV manager is flat; no paging/radix/CoW) — item 3 line 73, still
      unchecked.
- [ ] Prefix snapshots as exact-captured-length + every-hybrid-state: NOT
      implemented (no cancellation/tree-branch/fork/replay tests yet) — line 45,
      still unchecked.
- [ ] Prefix cache model integration: `bench/prefix_cache_demo.cpp`
      demonstrates the store/restore/bit-identity-gate contract
      synthetically; the cache is NOT wired into any decoder.
- [ ] `qwen_single_chat` example compile/run: requires pinned llama.cpp
      reference + a real `.gguf`. Blocked by environment, not by code.
- [ ] Real-model acceptance for preflight/tuning/drafter: all paths above
      require a real `.gguf`; none exists in this checkout.
- [ ] ASan/UBSan runs: the Release/forced-scalar test matrix passes; an
      ASan/UBSan pass was not run this session (no new code under test
      beyond wrappers and the known-answer pin).

## Do NOT treat as done

- Anything in this file. Honest blockers are listed, not faked.
- The interleaved harness (item 2) remains a separate, already-committed
  evidence stream — this file does not claim it re-passed.
