# Memory Streaming, Caching, and CPU Kernel Lessons from Kraken-x

Notes extracted from inspecting [`riteshnair/Kraken-x`](https://github.com/riteshnair/Kraken-x)
(`docs/ARCHITECTURE-TIERED.md`, `docs/INT8-ISA-TIERS.md`, `docs/KQUANT-KERNELS.md`,
`docs/RESEARCH-REFERENCES.md`, `docs/REFERENCES.md`, `docs/PAPER-EVALUATION-2026-11.md`,
and `docs/traces/*.log`).

All Kraken-x throughput numbers below are **Kraken-x's own recorded measurements**
on its hosts (e.g. Ryzen 5 5600X Zen 3 / RX 9070 XT), cited only to explain design
choices—never as `New_engines` results.

## 1. Adopted in this branch

- **Zero-copy leased cache views (`ExpertFileCache::read_view`)**: cache hits return
  an immutable `std::shared_ptr<const std::vector<std::uint8_t>>` instead of copying
  the cached buffer under the mutex. Matches Kraken-x's hard ownership rule that
  eviction or `clear()` must never invalidate an active caller pointer.
- **Unlocked POSIX `pread()`**: cache misses read via `::pread()` outside `mutex_`
  (handling `EINTR`, partial reads, and EOF truncation errors) so concurrent misses
  do not serialize on file I/O, with duplicate-key race handling on insert.
- **Direct-into-buffer reads (`ExpertFileCache::read_into`)**: wired into `Matrix`
  file-backed read sites in `src/tensor.cpp`. Non-admitted misses (`Streaming`,
  `admit=false`, or `size > budget`) read directly into the caller's slice buffer
  with no intermediate heap allocation or extra `memcpy`.

## 2. Dead ends measured by Kraken-x (do not retry blindly)

1. **Prefaulting a large mmap to beat an L3 pool copy** (`mapped-prefault-2026-12-11.log`):
   on GLM-4.7-Flash Q4_K_M (`--cpu`, 242-token prompt), prefaulting the 16 GiB mapping
   made reads *slower* (`1107.4` → `1333.1 µs/op`, `131.9` → `109.6 GMAC/s`) vs copying
   into a pool cell (`580.3 µs/op`, `252.8 GMAC/s`). The copy acts as an L3 prefetch
   right before the multi-row GEMM.
2. **Single-worker serialized same-layer prefetch** (`same-layer-prefetch-2026-12-11.log`,
   `prefetch-wait-fix-2026-12-11.log`): fixing wait ordering raised in-place hits from
   `2.8%` to `62.8–63.9%`, but prefill stayed `16%` slower (`29.4` vs `34.9 tok/s`)
   and decode regressed `3.4×` because strict ordering serialized waits behind one
   worker.
3. **Reducing integer vector lanes through memory inside K-quant inner loops**
   (`KQUANT-KERNELS.md`, `q6k-min-fold-2026-12-11.log`): storing i32 lanes to the
   stack caused forwarding stalls that made Q2_K/Q3_K slower than dequantizing
   (`24.1` vs `36.1 tok/s`). Folding into vector accumulators and reducing once per
   row turned Q3_K into a `4.5×` win and improved Q6_K (`212.3` → `225.7 GMAC/s`).
4. **Wider Q4_K row tiles beyond register budget** (`q4k-dot-ceiling-2026-12-11.log`,
   `q4k-row-blocking-2026-12-11.log`): `x16` rows hit ~94% of Zen 3's AVX2 issue
   ceiling; `x32` spilled YMM registers and lost `14%`.

## 3. High-value future candidates for `New_engines`

- **GQA head-blocked attention** (`attn-4k-split-2026-12-11.log`): reorder
  `(row, q_head)` to `(row, kv_head)` with the GQA query-head group inner so each
  cached K/V row is loaded once and reused across `n_head / n_kv_head` query heads.
- **Int8 `Q2_K` / `Q3_K` / `Q4_K` / `Q6_K` dot kernels** (`KQUANT-KERNELS.md`,
  `INT8-ISA-TIERS.md`):
  - On **AVX2** (no VNNI, e.g. Zen 3): use `|a| * (b * sign(a))` with `VPMADDUBSW`
    (`127 × 127 × 2 = 32512` fits int16; `+128` overflows at `64770`).
  - On **VNNI**: `Q4_K` (`0..15`) and `Q6_K` (`0..63`) weights are already unsigned,
    so `VPDPBUSD` needs no `+128` bias correction. Keep **AVX-VNNI (VEX)** and
    **AVX-512-VNNI (EVEX)** strictly separated in runtime dispatch—mixing them
    causes `SIGILL`.
- **Residency & budget hygiene** (`ARCHITECTURE-TIERED.md`): report separate tier
  ledgers (HOT / WARM / COLD / mapped page cache / KV / scratch), never silently
  substitute zero weights or drop a routed expert on I/O failure, and separate
  cold-start, first-request, and warm-repeat benchmarks.
- **MTP head reuse & unified drafter loading** (`REFERENCES.md`): inspect whether
  models carrying `nextn_predict_layers` already hold unused prediction heads, and
  note that DFlash / DFlash2 / DSpark share one `arch = dflash` GGUF schema.

## 4. External papers referenced in Kraken-x's docs

| Paper | Topic |
| --- | --- |
| SSD-LLaMA (`arXiv:2609.18110`) | Aligned per-(layer, expert) records, manifest, checksums |
| Mira (`arXiv:2609.38090`) | HOT + STAGE windows, routing-aware rebalancing |
| SeqMoE (`arXiv:2609.12978`) | Deadline-aware prefetch, forecast-driven eviction |
| Edge0 (`arXiv:2609.18063v2`) | SSD expert offload + trained prerouter prediction |
| FATE (`arXiv:2502.12224`) | Adjacent-layer expert prefetch |
| PagedAttention (`arXiv:2309.06180v1`) | Block-level KV paging with sharing |
| Flide (`arXiv:2610.42148v1`) | Exact state forking over a shared trunk |
| Strata (`github.com/Niko1221/Strata`) | Explicit RAM/VRAM split & NVMe streaming for large MoE |
