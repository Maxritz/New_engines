Two quick searches so the "new tech" list includes 2026 papers, then the short doc:

Found two new 2026 papers that are *exactly* your problem (PDScope — CPU-GPU MoE prefill/decode seesaw; SP-MoE — speculative decode + expert prefetch for offloaded MoE). Here is the simple doc — save as `BUILD_MAP.md`.

---

# BUILD_MAP.md

**Format: build COMPONENT using PAPER(S) → what it fixes.**

## Part 1 — Components × Papers

| # | Build this | With this paper | Fixes |
|---|---|---|---|
| 1 | Tokenizer + GGUF loader | (no paper — spec) | bit-exact vs llama.cpp |
| 2 | Scalar CPU backend (all ops, naive fp32) | (no paper) | **the correctness oracle** — everything diffs against this |
| 3 | Attention kernel | FlashAttention-2 | fast prefill/decode attention |
| 4 | KV cache | **PagedAttention** (vLLM, SOSP'23) | no fragmentation, prefix reuse |
| 5 | Scheduler | **Orca** (OSDI'22) + **Sarathi-Serve** (OSDI'24) | chunked prefill — **this is your prefill/decode pain** |
| 6 | Prefill admission order | **Fairway** (arXiv 2611.02082) | dual-lane KV-reuse-first scheduling; p99 TTFT up to 8.6× lower  |
| 7 | Prefix cache | **RadixAttention** (SGLang) | skip prefill for shared prompts (agents/coding) |
| 8 | MoE kernel | MegaBlocks / FlashInfer grouped GEMM | permute tokens → 1 GEMM per expert |
| 9 | MoE prefill+decode speed | **ExFold** (arXiv 2608.24938) | fold skipped experts into router weights; 1.41× TTFT / 2.45× TPOT, ~99% quality  |
| 10 | MoE offload scheduling | **PDScope** (arXiv 2610.39216) | **CPU-GPU MoE nodes**: phase-aware expert prediction + prefetch; 2.5–10.3× prefill, 2.1–6.1× decode  |
| 11 | MoE + speculative decode | **SP-MoE** (arXiv 2510.10302) | draft-aware expert prefetching; 1.07–3.5× TPOT on offloaded MoE  |
| 12 | Expert cache policy | PowerInfer-2 | LFU+aging, hot experts pinned in VRAM |
| 13 | Speculative decoding | EAGLE / DeepSeek MTP | 2–3× decode |
| 14 | Long-context prefill | MInference | sparse attention for 32k+ prompts |
| 15 | KV eviction | Quest / SnapKV | keep KV small on long chats |
| 16 | Quantization | AWQ + ggml K-quants | fit models in VRAM |
| 17 | Constrained decoding | Outlines / GBNF | JSON-schema output (agents need this) |
| 18 | OpenAI server | OpenAI API spec (no paper) | conformance suite first, then code |

**Skip for now:** Elastic KV cache (arXiv 2608.23658) — its own author shows chunked prefill already closes the gap; just lower `max_num_batched_tokens` . KVServe (2605.13734) — only matters for multi-node disaggregation.

**Build order = table order.** 1–5 make a working dense engine. 6–8 make it good. 9–11 make MoE fast. 12–18 make it capable.

## Part 2 — My suggestions for a perfect engine

1. **Oracle above everything.** Scalar-CPU forward must stay bit-exact; if it's red, nothing else merges. This is what makes prefill/decode bugs findable.
2. **The scheduler is the engine.** Decodes-first, then fill the token budget with one prefill chunk. One flattened batch, no padding. ~80% of your past prefill/decode pain dies here.
3. **One op list, many backends.** ≤12 ops (matmul, attention, moe_scatter/gather, dequant…). Every op implemented for scalar → Vulkan → HIP. Adding op #13 needs written justification.
4. **Vulkan first, HIP second.** Vulkan runs on all your cards (gfx803 → gfx1201) and wins decode; HIP wins big-dense + long prefill on RDNA2/4. Auto-pick via a 20s microbench, cached per device.
5. **Probe per device, never per family.** gfx1200 ≠ gfx1201 ≠ gfx1031. Print the capability JSON in every bench log.
6. **No bf16 on gfx803 — reject loudly.** Silent precision fallback = incoherent text on old GCN.
7. **Decode is bandwidth-bound, prefill is compute-bound.** Every MoE decision follows from this: decode → fewer experts per batch (ExFold/SP-MoE), prefill → load experts once per prompt, not per token (PDScope).
8. **Measure TTFT and TPOT separately, always.** One blended tok/s number hides the exact bug you're hunting.
9. **Ship the server as a conformance test, not a feature.** 50 fixed cases (stream, abort, tools, json_schema, errors) — written *before* the server code.
10. **Baseline before cleverness.** Re-run the plain baseline before claiming any kernel win; thermal drift lies.

---

That's the whole map. Start at row 1 today; row 5 is the one that fixes your prefill/decode issues; row 10 is your differentiator.
