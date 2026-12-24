# Memory preflight policy (docs/VELTRA_DESIGN_INPUTS.md §4)

Before loading a model, the engine checks conservative free RAM against the
loaded footprint:

```
required = working_set + model_file + drafter + snapshot_cache_budget + margin + min_free
```

where:

- `working_set` — engine-resident memory (KV, scratch) for the load path
- `model_file` — GGUF/model file bytes
- `drafter` — MTP/EAGLE drafter artifact, if any
- `snapshot_cache_budget` — prefix-cache bytes the caller intends to budget (0 when unused)
- `margin` — conservative safety margin, default **64 MiB**, documented and
  overridable per call site
- `min_free` — extra floor the caller wants to keep, 0 by default

## Failure message and exit code (documented)

Preflight **refuses** (never silently page-in) when any of these hold:

1. `available < required` → reason `insufficient-memory`
2. no source for free-RAM on this platform/readability → reason `unavailable-source`
3. requested snapshot-cache budget does not fit after the conservative requirement → reason `insufficient-memory`

The failure message is printed verbatim in the result's `message` field
(`PreflightResult::message`) and any CLI-side consumer (e.g. a bench tool)
should exit with code **4** on `ok == false`. Exit code 0 means the load may
proceed; exit code 4 means the load refused. Override below prints a notice
and is the only path past the refusal.

## Conservative rule (documented)

- Available RAM is read from `/proc/meminfo` (Linux). If the kernel provides
  both `MemAvailable` and `MemFree`, the **smaller** figure is used — the
  check never claims more headroom than the OS guarantees.
- On unsupported platforms (e.g. Windows without a documented source), the
  source is unavailable → the check **fails closed** (reason
  `unavailable-source`) and the caller may still pass the explicitly per-call
  `override_enabled` option with a printed notice.

## Override path (documented)

The explicit escape hatch is:

- env var `NEW_ENGINE_PREFLIGHT_OVERRIDE=1` / `true` / `YES`, or
- `PreflightOptions::override_enabled = true`

When the override is active, `format_preflight_notice()` MUST be printed
before loading. The notice is printed in the evidence stream of every CI run
that relies on the override. No silent bypass exists.

## Snapshot-cache cap (documented)

The prefix-cache byte budget the caller requests must fit after the
conservative requirement (working_set + model + drafter + margin); otherwise
the preflight refuses rather than silently resizing the cache. The returned
`PreflightResult::snapshot_cache_cap` is the remaining budget — **the prefix
cache's max_bytes must equal or be less than this cap**.

## Test coverage

`tests/memory_preflight_test.cpp` exercises: ok headroom, insufficient
headroom, unavailable source (Windows-simulating synthetic call), override
(plain and on-unsupported-platform), snapshot-cache budget overflow, env var
detection, exact accounting, and the real /proc/meminfo source.

## Non-goals

Preflight does not resize or pad buffers. It does not predict peak RSS —
the margin guards against optimism, not against every failure mode. A model
fits on a page-cache-heavy server but may still fail later (e.g. swap storm);
the engine refuses the load only on the preflight rule and never claims
headroom beyond this rule.

## Model-load wiring (2026-12-17)

The conservative check is now wired into the engine's model-loading
constructors: `LlamaModel`, `FalconH1Model` and `Qwen35Model` each call
`preflight_load(path, max_weight_bytes)` **before any file is opened**. The
working-set upper bound is the weight limit the caller passed (documented as a
conservative upper bound — weights + KV + scratch; an upper bound is used
rather than an actual, because the actual is not known until the load starts).
A refusal throws `engine::cpu::PreflightRefused`; CLI-side consumers catch it
and exit with code **4** (the documented refusal code). The explicit override
(env var `NEW_ENGINE_PREFLIGHT_OVERRIDE=1` or the `override_enabled` option)
is printed as a notice to stderr before loading proceeds — no silent bypass.
`tests/preflight_wiring_test.cpp` asserts all three ctors refuse an oversized
load before reading the file; it requires no real model.
