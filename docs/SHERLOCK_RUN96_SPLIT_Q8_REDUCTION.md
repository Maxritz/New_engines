# Run 96: Q8 split reduction order and focused evidence

**Date:** 2026-12-17 (UTC). **Branch:** `arena/f847198b-new-engines`. **Status:** investigation/fix complete; later-token real parity remains open.

## Finding

Run 95's split Q8 path computed gate/up top/bottom slices and each down column slice separately, then added two partials in FP32. That changed reduction order relative to the unsplit Q8 path. On token 1, the first visible split/reference jump was layer 3 Q/K/V. Instrumentation showed final `attn_norm-3` input was within 1.43e-6 and replayed with both stored projection weights caused only 9.54e-7; however, the split had recomputed differently than unsplit output. Earlier layers 0–2 were not changing quantized codes, while layers 4–11 had one to ninety changed quantized codes, which confirmed threshold amplification, but did not establish split-local cause.

The fix uses a bounded 64-row down-column tile across the two column halves and packs the full 2,048-column intermediate before multiplication. This preserves the unsplit Q8 full-row reduction order and monotonic column traversal while retaining the two separately loaded top/bottom column slices. The bottom tile bytes remain uncached (`admit=false`) so ordinary lower-half row reads do not evict the protected top slices. Gate/up slices remain deliberately split for file-backed loading; only down projection preserves reduction order.

## Real-file checks

Local Tiny-MoE file was MD5-verified as `42686b875636d57e93d1b4d5c11ddcbe`, 90,008,224 bytes. Drive originals were not modified or deleted. Exact final evidence:

- Split vs unsplit same-model Q8, 4 tokens: **all logits and all stage outputs exact (`max_abs=0`)**, route order 0 mismatches. `docs/evidence/run96/tiny-split-vs-unsplit-final.txt`.
- Split Q8 vs pinned llama.cpp reference: token 0 logits max `1.90735e-6`, token 1 `0.296113`, token 2 `0.203306`, token 3 `0.165638` (improvement vs the previously recorded `0.396603` for token 3, likely from the fresh reference rebuild); all four argmaxes match (`262`, `265`, `4036`, `4036`). Route order and route sets match in all layers now (`set_mismatches=0`, `order_mismatches=0`), because the two-expert path now reports route IDs ordered by descending weight, matching the general top-k convention. `docs/evidence/run96/tiny-route-fix-trace.txt`.
- A no-admit bottom-row cache policy was tested. It did not produce a measurable timing improvement in this tiny workload.
- Single-thread A/B/B/A, interleaved processes, same fixed workload: split FP32 median roughly `369–412 ms`; split Q8 roughly `4978–5039 ms`; checksums `-88.0895` and `-89.2802`, respectively. `docs/evidence/run96/tiny-final-abba.txt`. Q8 is visibly slower than FP32 in the tested workload, and the file-backed cache stats remained at 148,010 file reads and 22 hits. No general speedup claim is made.

## Tests and scope

- Release CTest: **37/37 passed** (`docs/evidence/run96/ctest-final.txt` not separately copied; final run passed from canonical console line in evidence log).
- Forced-scalar tensor/llama/cache: **3/3 passed** (`docs/evidence/run96/ctest-scalar-final.txt`).
- ASan/UBSan tensor/llama/cache (leak detection disabled): **3/3 passed** (`docs/evidence/run96/ctest-asan-final.txt`).
- Independent pinned-reference synthetic Q8 split/unsplit and fixture tests: **4/4 passed** (`docs/evidence/run96/ctest-reference-final.txt`).

The real-file Q8/FP32 benchmark comparability is limited by the two-core shared VM and by its Tiny model, 16 MiB cache, one-thread setting. The comparison validates implementation correctness only; it does not establish a CPU performance improvement. Later-token mismatch against independent reference remains unresolved. The Tiny-MoE local copy was removed after tests. No GPU work or general MoE claim is made.

## Remaining

- Diagnose remaining reference mismatch across layers (Q/K/V amplification remains unidentified for layers 10–11; threshold diagnostic shows token 1 layer 11 has 14 changed codes with 0.031–0.036 replay effect, and token 0/2/3 have zero changed codes).
- Add controlled interleaved benchmarks and real multi-layer/long-context checks before accepting Q8 split mode.
- General top-k/split/cache coverage remains opt-in and unresolved.
