# Auto-tuning wiring (docs/VELTRA_DESIGN_INPUTS.md §1)

The auto-tuning implementation (`include/engine/tuning.h`, `src/tuning.cpp`)
is wired into the engine through one small, honest API:

```cpp
engine::cpu::AutoTuneRequest req{cli_prefill, cli_decode, config_path, sweep, load_env};
auto tune = engine::cpu::auto_tune_threads(req);
```

`auto_tune_threads` probes the machine, loads the optional stored profile
(fingerprint-guarded), optionally runs the measured sweep, resolves the final
threads via the documented CLI > env > config > probe > default precedence
(each value source-tagged), and returns a multi-line `report` — the final
effective configuration — for the caller to print once at startup. It is never
applied silently: the report is a string the caller prints (the example
prints it to stderr before the model loads).

## Env vars (documented)

| Var | Meaning |
|-----|---------|
| `NEW_ENGINE_PREFILL_THREADS` | Integer 1..64. Overrides probe/default for prefill. Anything else is ignored. |
| `NEW_ENGINE_DECODE_THREADS` | Integer 1..64. Overrides probe/default for decode. |
| `NEW_ENGINE_TUNING_PROFILE` | Path to a stored tuning profile (loaded only when present and fingerprint-matching; a stale/mismatched profile is REJECTED with a notice, never applied). |
| `NEW_ENGINE_SWEEP` | `1` enables the measured bandwidth sweep (expensive; opt-in). Unset = probe-only resolution. |
| `NEW_ENGINE_PREFLIGHT_OVERRIDE` | (memory preflight, see docs/MEMORY_PREFLIGHT.md) — `1`/`true`/`YES`. |

## Startup report

The caller should print `AutoTuneResult::report` once at startup. It carries:
topology (os, cpu, logical, physical, s_mt, max_meaningful, fingerprint),
resolved `prefill_threads`/`decode_threads` with their sources, pin order
(not supported in this engine), snapshot-cache budget (not budgeted here),
the measured sweep (only when enabled), and the profile-load outcome.

## Honest limits

- The measured sweep is opt-in (too expensive to run unconditionally at
  startup); the default probe-only path resolves deterministically from
  CLI/env/config/probe.
- `pin_order` and `snapshot_cache_budget` are printed as "not supported" /
  "not budgeted" — the engine has no pin-order or cache-budget knob; the
  report must not imply otherwise.
- No speedup is claimed by this wiring. No interleaved measurement exists for
  the chosen threads; the only documented way to claim a speedup is the
  interleaved harness (§2), which this wiring does not replace.
- The example (`examples/qwen_single_chat.cpp`) is not built in this
  checkout without the pinned llama.cpp reference; it is code-reviewed here
  (not compile-verified in this session) and uses the same engine APIs.
