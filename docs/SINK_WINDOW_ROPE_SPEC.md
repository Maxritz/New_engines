# Sink + Window Attention — RoPE-by-Stream-Position Spec

Scope: the pasted Hybrid-1/4 / Streaming / ScreenedLMHead programs. This spec pins the
design contract for any sliding-window + attention-sink mode in New_engines. It is a
design specification with fixture tests — not (yet) a claim of correctness on a real model.

## Layout

- **Sinks:** the first `sinks` absolute stream positions (positions 0..sinks-1). They are
  pinned in the cache forever; they are never evicted. Default 4.
- **Rolling window:** stream positions [p - window + 1, p] for the current token p.
  Default window 256.
- Physical slots (ring design): sinks occupy slots 0..sinks-1; rolling positions occupy
  rolling slots sinks + ((p - sinks) % window) — 4+((p-4) % 256) for the default layout.
- The attended set for the query at stream position p is:
  { positions 0..sinks-1 } ∪ { positions max(sinks, p - window + 1) .. p }.
  Note the window start is max(sinks, p-window+1), NOT max(sinks, p-window+1) alone —
  positions 0..sinks-1 are always included (the sinks pin).

## Rotation rules

- **Keys** are rotated by the absolute stream position p when inserted — never by their
  physical ring-slot index.
- **Queries** are rotated by their absolute stream position at every forward — never by
  ring-slot index, never by window-relative position.
- Sinks are included as pinned tokens; they keep their original stream positions
  0..sinks-1 and are always rotated normally when first inserted.
- The ring slot index is an address, never a semantic position. Rotating by slot
  (as in the pasted programs) silently corrupts positions after the ring wraps.

## Contract (fixture-tested — see tests/sink_window_rope_fixture.cpp)

- For any p ≥ window + sinks (past the wrap point): every visible rolling position
  satisfies p - window + 1 ≤ position ≤ p.
- The attended set has exactly: sinks positions (if p ≥ sinks) + (window positions when
  p ≥ window + sinks, else p - sinks + 1 clamped by p).
- The attraction of sinks does NOT depend on the ring wrap — they are pinned forever.
- After the ring wraps (p ≥ window + sinks), the physical slot of a visible position is
  sinks + ((position - sinks) % window), and that slot is the only address used.

## Verification gates (not all are implemented yet)

1. Fixture tests (this document) proving the layout/rotation rules. ✅
2. Engine parity gates: windowed mode vs exact default must be bit-identical when
   window >= context (full coverage, no semantic change). ✅ in tests/sink_window_model_test.cpp
3. At long context (window < context): outputs differ from the exact path by design —
   this is a documented approximation, never presented as lossless. (Drift evidence
   via bench/drift_table.cpp + measured RoPE rotation conventions.)
4. RoPE rotation stability: the engine already rotates by absolute stream position in
   prepare_qk; the windowed paths MUST use the same. Any ring-slot rotation is the
   defect the pasted programs exhibit.

## What is NOT covered

- No KV-cache memory eviction (the engine's flat KV storage is retained; the rolling
  window bounds *compute*, not *memory*). Physical eviction/O(1)-RAM is the next step.
- No score-threshold V-pruning in this spec — see the V-pruning section in the
  implementation plan instead.
- No ScreenedLMHead, CLA, or MoD claims — unverified, explicitly out of scope.
