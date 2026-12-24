# Independent drafter artifact spec (independent, unchecked)

This is the native MTP/EAGLE-3-style companion-drafter artifact for this
engine. It is **not** a copy of any external drafter format. It is a minimal,
self-contained, SHA-pinned binary layout designed independently from the
review documents (`docs/SHERLOCK_RUN78_VELTRA_REFERENCE.md`,
`docs/VELTRA_CRITICAL_REVIEW.md`).

## What this is

A companion drafter: a small deterministic head that converts the target
model's feature taps into proposed next-token logit candidates. The artifact
is a **separate file** from the target model. The drafter is:

- opt-in only (never silently replaces prompt-lookup or parallel verification);
- fail-closed (a corrupt, wrong-size, wrong-SHA, or wrong-machine artifact is
  rejected, not silently ignored);
- pinned (the artifact carries its own payload SHA-256; a load verifies it).

## Artifact layout (independent — `.ned` suffix)

```
offset  size  field
0       8     magic: "NESDRAFT"
8       4     version (u32le; current: 1)
12      4     width (u32le; draft head hidden size)
16      4     vocab (u32le; target vocab the drafter targets)
20      4     layers (u32le; 1 for this minimal layout)
24      4     max_draft (u32le; maximum proposed tokens)
28      32    payload_sha256 (hash of the payload section below)
60      8     payload_len (u64le; payload section byte length)
68      zero-fill... reserved to 256 bytes

payload:
  payload_len bytes = rows(vocab) fp32 [width]
              + rows(width)  fp32 [width]
              + rows(vocab)  fp32 [width]
              (each row = width consecutive floats, little-endian)
```

Concretely: the payload is 3 fp32 blocks, in this order —
`rows(vocab)` hidden weights, `rows(width)` hidden->hidden weights,
`rows(vocab)` logits weights. Each row is `width` floats. Total payload
bytes = `(vocab + width + vocab) * width * 4`.

The converter (`bench/drafter_converter.cpp`) is the schema owner. It writes
this layout, computes the payload SHA-256, and prints it. The loader (below)
verifies it on every load.

## SHA pin

The artifact carries `payload_sha256` = SHA-256(payload). The loader checks
the pinned hash against the payload on every load; a mismatch **rejects
the drafter** with a clear message. No trust on unverified bytes.

## Tune-once cache

On the first load on a machine, the validation + tuner fingerprint is
computed and stored in the tune-once cache (file-based, JSON). Subsequent
loads reuse the cache ONLY when **both** the artifact SHA-256 and the machine
fingerprint match. Reuse is never silent: the load path re-verifies the
artifact hash every time; the cache is used for the validation cost only.
Missing or stale cache → recompute, never silent reuse.

## Not implemented (blocked)

- No real trained EAGLE/MTP drafter weights exist in this checkout (no GPU,
  no training corpus, no trained weights). The artifact format is specified
  and parser-tested; **no real-model end-to-end drafter acceptance can be
  tested here**. Do not claim greedy-acceptance bit-identity vs serial target —
  no serial target has been run with a drafter.
- Greedy-acceptance bit-identity vs serial target: **not verified here**.
  It requires a target model + a trained drafter + the serial path;
  none exist in this checkout. Record as `[ ]` in the checklist.
- EAGLE-3 tree verification: out of scope for this item.
- Prompt-lookup / parallel verification paths are NOT modified or replaced by
  this format. This drafter is an independent, opt-in alternative with its
  own acceptance discipline.
