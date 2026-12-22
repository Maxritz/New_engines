# Run 97: post-merge verification (Run 95/96 branch evidence)

**Date:** 2026-12-17 (UTC). **Branch:** `arena/5407c901-new-engines` (off merge commit `cdf7e1dfcb4fdebe72908fd95cb043816c4a6c45`).

**Purpose:** Confirm that the Run 96 evidence still holds on the post-merge branch, from a fresh build.

## Results

- Fresh toolchain + reference rebuilt from the pinned llama.cpp `de66854b32405bd7a174e32a4b7f6782cc960ed9`.
- Fresh Release build: **37/37 CTest passed** (includes the split Q8 fixture reference 4/4).
- Google Drive Tiny-MoE GGUF (`Tiny-Moe.Q4_K_M.gguf`, MD5 `42686b875636d57e93d1b4d5c11ddcbe`, 90,008,224 bytes) re-downloaded for the check, hashes verified, then deleted locally.
- Split Q8 vs pinned reference, using the same 4 tokens:
  - token 0 logits max abs `1.90735e-06` (argmax 262 = ref), route sets and order match.
  - token 1 `0.296113`, argmax 265 = ref, route sets/order match.
  - token 2 `0.203306`, argmax 4036 = ref, route sets/order match.
  - token 3 `0.165638`, argmax 4036 = ref, route sets/order match.
- First-token parity class is unchanged; later-token divergence remains the same known limitation (token 1 layer 11 threshold check found 14 changed quantized codes with ~0.031 replay effect; tokens 0/2/3 found zero changed codes).

## Limits

This confirms the Run 96 results, not the broader Q6_K quantized-activation and later-token parity gate. No performance claim is made for this branch; this is a verification pass only.

## Files

- `docs/evidence/run97/tiny-final-verify.txt` — fresh real-file comparison trace.
- `docs/evidence/run97/reference-load.txt` — reference load output.

Local Tiny-MoE copy was removed after testing; Drive originals untouched.
