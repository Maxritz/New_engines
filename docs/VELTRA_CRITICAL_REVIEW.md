# Veltra: implementation review and applicability

Reviewed [MrRetslav/veltra-public](https://github.com/MrRetslav/veltra-public)
at `1886f755e5f0fe151baf9e930c35fdd5232af66f`. Repository license:
Apache-2.0; check notices and individual components before incorporating code.
No Veltra code was copied here, and no Veltra benchmark or model was run.

## Why it is relevant

* `engine/hybrid_forward.cpp` and `engine/deltanet.{h,cpp}` implement Qwen3.5/
  Qwen3.6-style gated DeltaNet, full attention and shared-expert hybrid blocks.
  Its own `docs/qwen36_lbt_contract.md` maps the architecture and equations to
  HF modeling code. That is directly relevant to our missing native Qwen3.5
  graph, but its `.vlt` tensor layout is not the same thing as GGUF qwen35,
  and does not by itself provide PTQ1_0 decoding or Falcon-H1's architecture.
* `transformer.h`'s `DnLayerState` uses per-sequence double-buffered recurrent
  and convolution state; `hyb_commit` discards a rejected chain or replays the
  accepted prefix from a bounded log. Unlike a KV-only transformer, lowering
  the cache length is insufficient to rewind a recurrent state. The prefix
  snapshot also contains attention KV, recurrent, convolution, PLE and QSA
  state where applicable. Its lazy FP16 replay is an optional optimization,
  not an appropriate starting point for our first correctness implementation.
* `engine/deltanet.h` documents the fixed-order state update and column-blocked
  multi-token chain; its tests check properties of its own kernels. Relevant
  first implementation for us: scalar FP32 recurrence and convolution with
  per-sequence state, then independent tensor/stage comparison to pinned
  llama.cpp on the *same GGUF*. Add reset, chunked-vs-token decode, multiple
  streams and every accepted-prefix rollback length before optimizing.
* Veltra provides native MTP and EAGLE-3/tree paths in `speculative.cpp`,
  `apex_eagle.h` and `search_verifier.cpp`. They should guide a separate
  architecture-specific implementation: correct recurrent rollback is a
  prerequisite, and a drafter or different file is not universally compatible
  with arbitrary models/tokenizers. Greedy token parity on a test suite is not
  general logit equality.
* `.vlt` and legacy `.lbt` refer to the same Veltra container per its CLI.
  `lbt_model.h` describes a 64-byte header and 160-byte tensor table entries,
  and various specialized quantized tensor layouts. Container parsing alone
  does not implement their operators or model. Robust bounds, shape, dtype,
  duplicate-name and overflow checks and real converted-file tests are needed.

## Claims and caveats

Veltra reports Qwen4 CPU results averaging 38.48 tok/s versus 8.77 plain and
12.74 MTP llama.cpp tok/s on its Ryzen 9 3900 test, with EAGLE-3, a tree,
and 14/14 greedy MD5 checks. These are upstream author-reported numbers, not
our measurements. The compared engines use different model files/formats and
configs, so speed alone does not establish same-weight numerical equivalence.
The release README says the full Qwen4 converter was not run end-to-end for
this release; its first-layer conversion was checked against an R&D artifact.

For Qwen3.6, the project's own table explicitly says top-5/top-6 routing is
not equivalent to native top-8; MTP on/off parity is within the same routing
configuration. The table attributes a perplexity difference versus llama.cpp
also to converting non-expert dense projections to `.n4`. Those caveats matter:
we must not present reduced routing, different quantization, or same-engine
speculation parity as an exact independent llama.cpp comparison.

## Current status in this repository

Our native graph still supports only its existing llama/qwen3moe paths. The
optional external llama.cpp compatibility backend previously validated the
listed Falcon-H1, Qwen3.5 and Bonsai files, but it is not native support.
Native hybrid snapshots, `.vlt` loading, MTP/EAGLE and the Tiny-MoE numerical
mismatch remain open. This review is an implementation roadmap, not a claim
that these features have been implemented or validated.
