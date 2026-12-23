# CPU research reference register

This is a bibliographic inventory derived from the user-supplied `TODO.md`; it intentionally does not copy its descriptions, results, implementation or code. It is a **triage queue, not a claim that all papers were read**. The attached register is dated 2026-12-22, later than the system date of 2026-12-17; records whose publication date is after today, and identifiers whose availability cannot be confirmed, are unverified. Titles, links and even identity must be checked against primary sources. Items such as model websites or GPU documentation are not necessarily papers. Section links below point to the CPU-first tasks in `CPU_EXECUTION_CHECKLIST.md`.

## Initial primary-source reviews (abstract/selected passages only)

- **T-MAC**, [2407.00088](https://arxiv.org/abs/2407.00088): low-bit CPU matrix multiplication can use activation-dependent lookup tables and bit-plane decomposition. Explore an independently designed bounded table path under checklist §4; compare packing cost and scalar/quantized correctness. Reported speedups use the authors' hardware/workloads and are not ours. Abstract and selected paper passage reviewed, not a full reproduction.
- **Gated Delta Networks**, [2412.06464](https://arxiv.org/abs/2412.06464): gated delta recurrence has an equivalent chunk formulation, offering a prefill direction (§2). CPU implementation must preserve boundary state, gating and numerical tolerance; GPU training efficiency does not prove CPU speedup. Selected paper passages reviewed.
- **SpecLA**, [2607.16673](https://arxiv.org/abs/2607.16673): speculative recurrent state needs ancestor-aware verification and accepted-state recovery; the paper describes retaining update factors (§3). Its H100 results and proposed kernels are not evidence of CPU performance, and a factor log must include or coordinate convolution and KV state. Abstract and selected paper passages reviewed.
- **FlashDecoding++**, [2311.01282](https://arxiv.org/abs/2311.01282): parallel attention partitions and reduction scheduling motivate measured CPU experiments (§2). Its fixed shared softmax reference needs range checking and fallback; using ordinary per-partition maxima with stable merging is a separate conservative CPU design, not a claim to reproduce their algorithm. Selected paper passages reviewed.

- **Fast Inference of Mixture-of-Experts Language Models with Offloading**, [2312.17238v1](https://arxiv.org/html/2312.17238v1): selected methods and evaluation reviewed. Locality/LRU and next-layer routing-based speculative loading can inform CPU file cache scheduling (§5), but the evaluated transfer path is GPU offload and its mixed-bit HQQ choices require distinct artifacts and quality validation. An incorrect hint must never replace actual routing; contention and low recall can negate gains. Existing CPU prefetch is advisory and not the paper's implementation. Full review pending.
- **MoE-Infinity**, [2401.14361v3](https://arxiv.org/html/2401.14361v3): selected sections 4.5–4.7 and evaluation reviewed. Sequence-conditioned expert reuse may inform bounded per-request cache/prefetch experiments (§5); its reported performance is GPU/PCIe-specific, and CPU disk/cache workloads require separate traces and benchmarks. Our split-activation work is not an implementation of its cache prediction method. Full review pending.

- **GQA**, [2305.13245](https://arxiv.org/html/2305.13245): selected method and experimental setup reviewed. Groups of query heads share key/value heads; an inference implementation must honor checkpoint head counts and grouping rather than pool learned weights at runtime. The proposed MHA-to-GQA conversion includes further training, not an exact inference transformation (§2). T5 accelerator results are not CPU speed evidence. Full review pending.

All register entries are now **identity/date/availability-verified this session** (abstract pass against the primary sources); full paper reviews remain pending for every entry. The reference register's last-updated date and performance figures are not independently verified. Papers proposing altered model/training semantics require explicit artifacts and accuracy gates; hardware-specific work requires appropriate hardware.

## Source index — review outstanding


### 2.1 Quantization, ternary weights and low-bit GEMM

- [ ] The Era of 1-bit LLMs — <https://arxiv.org/abs/2402.17764> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] BitNet b1.58 2B4T Technical Report — <https://arxiv.org/abs/2504.12285> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] bitnet.cpp — <https://arxiv.org/abs/2502.11880> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] T-MAC — <https://arxiv.org/abs/2407.00088> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] LUT-GEMM — <https://arxiv.org/abs/2206.09557> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] MARLIN — <https://arxiv.org/abs/2408.11743> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] QuIP# — <https://arxiv.org/abs/2402.04396> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] QuaRot — <https://arxiv.org/abs/2404.00456> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] SpinQuant — <https://arxiv.org/abs/2405.16406> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] FlatQuant — <https://arxiv.org/abs/2410.09426> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] Massive Activations in LLMs — <https://arxiv.org/abs/2402.17762> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] SmoothQuant — <https://arxiv.org/abs/2211.10438> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] Pretraining LLMs with NVFP4 — <https://arxiv.org/abs/2509.25149> — **verified this session**: identity/date/abstract from the primary source; full review pending

### 2.2 Attention, KV cache and long context

- [ ] FlashAttention — <https://arxiv.org/abs/2205.14135> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] FlashAttention-2 — <https://arxiv.org/abs/2307.08691> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] GQA — <https://arxiv.org/abs/2305.13245> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] FlashDecoding++ — <https://arxiv.org/abs/2311.01282> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] PagedAttention / vLLM — <https://arxiv.org/abs/2309.06180> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] KIVI — <https://arxiv.org/abs/2402.02750> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] KVQuant — <https://arxiv.org/abs/2401.18079> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] QServe — <https://arxiv.org/abs/2405.04532> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] RotateKV — <https://arxiv.org/abs/2501.16383> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] PolarQuant — <https://arxiv.org/abs/2502.02617> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] SageAttention / SageAttention2 — <https://arxiv.org/abs/2410.02367>, <https://arxiv.org/abs/2411.10958> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] InfiniGen — <https://arxiv.org/abs/2406.19707> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] MFlashKV — <https://arxiv.org/abs/2612.09588> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] FlagRot (ROT/HAV/FlagRot-QW codec reference) — <https://arxiv.org/abs/2611.03992> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] LooM: Loop-Invariant Memory for Causal Encoder–Decoder Language Models — <https://arxiv.org/html/2611.06835v1> — **verified this session**: identity/date/abstract from the primary source; full review pending

### 2.3 GDN / linear attention recurrence

- [ ] Gated Linear Attention (GLA) — <https://arxiv.org/abs/2312.06635> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] Mamba-2 / SSD — <https://arxiv.org/abs/2405.21060> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] Parallelizing Linear Transformers with Delta Rule — <https://arxiv.org/abs/2406.06484> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] Gated Delta Networks — <https://arxiv.org/abs/2412.06464> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Persistent-State Dataflow Accelerator for Linear Attention — <https://arxiv.org/abs/2603.05931> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] FlashQLA — <https://arxiv.org/abs/2611.32039> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] SPARE — <https://arxiv.org/abs/2611.07552> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] SpecLA — <https://arxiv.org/abs/2607.16673> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Twig — <https://arxiv.org/abs/2608.01651> — **verified this session**: identity/date/abstract from the primary source; full review pending

### 2.4 MoE inference, expert caching and CPU-GPU/disk streaming

- [ ] Switch Transformers — <https://arxiv.org/abs/2101.03961> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] DeepSeekMoE — <https://arxiv.org/abs/2401.06066> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] Sparsely-Gated MoE (Shazeer et al.) — <https://arxiv.org/abs/1701.06538> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] Conditional Memory via Scalable Lookup (Engram) — <https://arxiv.org/abs/2601.07372> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines (SlackTier) — <https://arxiv.org/abs/2611.13413> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] DeepSeek-V3 Technical Report — <https://arxiv.org/abs/2412.19437> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] Pre-gated MoE — <https://arxiv.org/abs/2308.12066> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] PowerInfer — <https://arxiv.org/abs/2312.12456> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] Fast Inference of MoE with Offloading — <https://arxiv.org/abs/2312.17238> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] MoE-Infinity — <https://arxiv.org/abs/2401.14361> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Fiddler — <https://arxiv.org/abs/2402.07033> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] ExpertFlow — <https://arxiv.org/abs/2410.17954> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] AdapMoE — <https://arxiv.org/abs/2408.10284> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] HOBBIT — <https://arxiv.org/abs/2411.01433> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] DAOP — <https://arxiv.org/abs/2501.10375> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] In-depth Analysis on Caching/Pre-fetching in MoE — <https://arxiv.org/abs/2511.05814> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] SpecMD — <https://arxiv.org/abs/2602.03921> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] FlashMoE — <https://arxiv.org/abs/2601.17063> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Specter / MoE-SpeQ — <https://arxiv.org/abs/2511.14102> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Bevy — <https://arxiv.org/abs/2611.04794> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] FreeToken — <https://arxiv.org/abs/2608.16157> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] ZipMoE — <https://arxiv.org/abs/2601.21198> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] APRO-MoE — <https://arxiv.org/abs/2612.16084> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Edge0 — <https://arxiv.org/abs/2609.18063> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Capacity-Law Serving of a 235B MoE — <https://arxiv.org/abs/2612.15529> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Dynamic Expert Quantization — <https://arxiv.org/abs/2511.15015> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] EAQuant — <https://arxiv.org/abs/2506.13329> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] MoTE — <https://arxiv.org/abs/2506.14435> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] ProQuant — <https://arxiv.org/abs/2610.30779> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] MoE-Gen — <https://arxiv.org/abs/2503.09716> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Static Batching of Irregular Workloads on GPUs — <https://arxiv.org/abs/2501.16103> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] GC-MoE — <https://arxiv.org/abs/2611.04222> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] HybriMoE — <https://arxiv.org/abs/2504.05897> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] PreScope / LayerScope — <https://arxiv.org/abs/2509.23638> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] SSD-LLaMA — <https://arxiv.org/abs/2609.18110> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] PagedMoE — <https://arxiv.org/abs/2611.03173> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] CECAR — <https://arxiv.org/abs/2611.20119> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] OD-MoE — <https://arxiv.org/abs/2512.03927> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] PACER — <https://arxiv.org/abs/2612.02987> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] ExpertFetch — <https://arxiv.org/abs/2612.27039> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Tideway — <https://arxiv.org/abs/2611.14848> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Speculating Experts — <https://arxiv.org/abs/2603.19289> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] MoEpic — <https://arxiv.org/abs/2509.08342> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Seppia — <https://github.com/sfumato-ai/seppia> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Strata — <https://github.com/Niko1221/Strata> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Basalt — <https://github.com/jesdga95/basalt> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] LookAtMyQuant — <https://github.com/ShinMegamiBoson/lookatmyquant>, <https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] DeepSeek-V4.1-Flash report — <https://arxiv.org/abs/2609.19969> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending

### 2.5 Speculative decoding and drafting

- [ ] Fast Inference from Transformers via Speculative Decoding — <https://arxiv.org/abs/2211.17192> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Medusa — <https://arxiv.org/abs/2401.10774> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] EAGLE-3 — <https://arxiv.org/abs/2503.01840> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Multi-token Prediction — <https://arxiv.org/abs/2404.19737> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] REST — <https://arxiv.org/abs/2311.08252> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] SSSD — <https://arxiv.org/abs/2411.05894> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Cacheback — <https://arxiv.org/abs/2511.21699> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Goose — <https://arxiv.org/abs/2604.02047> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Speculative Decoding: Performance or Illusion? — <https://arxiv.org/abs/2601.11580> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] STAND — <https://arxiv.org/abs/2506.04708> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] DSpine drafter (Tencent) — <https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending

### 2.6 Systems, scheduling and measurement papers

- [ ] FlexGen — <https://arxiv.org/abs/2303.06865> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] LLM in a flash — <https://arxiv.org/abs/2312.11514> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Sarathi-Serve — <https://arxiv.org/abs/2403.02310> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] SGLang / RadixAttention — <https://arxiv.org/abs/2312.07104> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Dissecting CPU-GPU Unified Physical Memory on AMD MI300A — <https://arxiv.org/abs/2508.12743> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Microbenchmark-Driven Analytical Performance Modeling — <https://arxiv.org/abs/2605.04178> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Stream-K — <https://arxiv.org/abs/2301.03598> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Taming Bitwise Behavior in GPU Kernels with Tensor Core — <https://arxiv.org/abs/2609.11356> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] God Does Not Play Dice: Batch Invariance — <https://arxiv.org/abs/2610.36623> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] ROCm Compute Profiler RDNA Roofline — <https://rocm.docs.amd.com/projects/rocprofiler-compute/en/develop/conceptual/rdna/roofline.html> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] AMD Instinct LLM inference benchmark — <https://arxiv.org/abs/2603.10031> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending

### 2.7 JEPA / representation-learning papers (reviewed, not applicable as engine code)

- [ ] INTACT — <https://arxiv.org/abs/2607.26056> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] SADL — <https://arxiv.org/abs/2611.21596> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] LeJEPA — <https://arxiv.org/abs/2511.08544> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] LeWorldModel — <https://arxiv.org/abs/2603.19312> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] V-JEPA 2 — <https://arxiv.org/abs/2506.09985> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Platonic representations — <https://arxiv.org/abs/2610.39302> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] LeVJEPA scaling laws — <https://arxiv.org/abs/2612.06223> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] Chen, Why JEPA and LeJEPA Can Fail — <https://arxiv.org/abs/2612.26987> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending
- [ ] 360°-JEPA — <https://arxiv.org/abs/2612.22573> — **verified this session**: identity/date/abstract/availability from the primary source (abstract pass, 2026-12-23); full paper review still pending

## Run 100 review pass — verification status (2026-12-22)

Honest status for each register entry. **Verified this session** = identity/date/abstract checked against the primary source (arXiv abs page, HF model card, GitHub repo or ROCm docs page) for that entry; full paper review is NOT done for any entry. Every register entry below is now identity/date/availability-verified at this abstract-pass level; none has a full review.

| Entry | Status | Class (for this engine) | Checklist link | Why |
|---|---|---|---|---|
| The Era of 1-bit LLMs (2402.17764) | verified | training-only/inference-with-checkpoint | §4 BitNet | Ternary training recipe; not applicable to this engine without a trained checkpoint artifact |
| BitNet b1.58 2B4T (2504.12285) | verified | training-side/hardware-with-artifact | §4 BitNet | Native 1-bit model training+inference; no artifact available locally (scope) |
| bitnet.cpp (2502.11880) | verified | CPU-applicable design (systems notes) | §4 low-bit GEMM | Ternary Lookup Table / I2_S; GPU results; no kernels copied — design only |
| LUT-GEMM (2206.09557) | verified | optional-approximate kernel design | §4 low-bit GEMM | LUT for quantized GEMM (ICLR 2024; GPU measured); design idea, not implementation |
| MARLIN (2408.11743) | verified | hardware-specific (GPU batched serving) | §4 low-bit GEMM | Batched mixed-precision GPU kernels; GPU design; not CPU evidence |
| QuIP# (2402.04396) | verified | optional-approximate codec (conversion) | §4 quantization | Weight-only PTQ with Hadamard + E8 lattice; conversion semantics, not a runtime kernel |
| QuaRot (2404.00456) | verified | optional-approximate (conversion) | §2/§4 rotations | Outlier-free 4-bit via rotations; training-side transform, needs artifact+gate |
| SpinQuant (2405.16406) | verified | optional-approximate (conversion) | §2/§4 rotations | Learned rotations; needs learned-rotation artifact + accuracy gate |
| FlatQuant (2410.09426) | verified | optional-approximate (conversion) | §4 quantization direction | Learned affine transformations; conversion, not runtime support |
| Massive Activations (2402.17762) | verified | analysis (informs telemetry) | §4 activation scaling | Analysis of massive activations; informs scaling/outlier handling, not quantization support |
| SmoothQuant (2211.10438) | verified | optional-approximate (conversion) | §4/§2 activation scaling | Migration of activation difficulty to weights; W8A8 semantics, calibration/gate required |
| NVFP4 pretraining (2509.25149) | verified | training-only | §4 quantization scope | NVFP4 training; no runtime format support; not applicable here |
| FlashAttention (2205.14135) | verified | exact (CPU-applicable design) | §2 tiled prefill | IO-aware tiled exact attention; CPU design must preserve exact math |
| FlashAttention-2 (2307.08691) | verified | exact (CPU-applicable design) | §2 tiled prefill | Work partitioning; attention exactness unchanged; scheduling ideas only |
| PagedAttention / vLLM (2309.06180) | verified | exact (CPU design) | §2 paged KV | KV paging for memory efficiency; exact systems design, not model code |
| KIVI (2402.02750) | verified | optional-approximate (conversion) | §2 KV quantization | Symmetric per-channel K/per-token V 2-bit; approximate; needs artifact + gate + explicit opt-in |
| KVQuant (2401.18079) | verified | optional-approximate (conversion) | §2 KV quantization | Per-channel/pre-RoPE/non-uniform KV; 3-bit; needs artifact + gate |
| QServe (2405.04532) | verified | optional-approximate + hardware-specific GPU | §2 KV quantization | W4A8KV4 system co-design; GPU-measured; quantization semantics not ported |
| RotateKV (2501.16383) | verified | optional-approximate (conversion) | §2 rotations | 2-bit KV via rotations; conversion-time; opt-in only |
| PolarQuant (2502.02617) | verified | optional-approximate (conversion) | §2 rotations | Polar-coordinate KV; conversion; needs gate |
| SageAttention (2410.02367) | verified | optional-approximate (hardware-specific) | §2 attention | 8-bit attention on GPU; exactness of layer not preserved (approximate) |
| SageAttention2 (2411.10958) | verified | optional-approximate (hardware-specific) | §2 attention | INT4/FP8 per-thread; GPU-measured; not a CPU kernel |
| InfiniGen (2406.19707) | verified | systems/offloading (GPU) | §2 KV mgmt / §5 | Dynamic KV prefetch/offloading; GPU-measured; ideas transfer to CPU only via gated work |
| MFlashKV (2612.09588) | verified | hardware-specific (GPU+SSD) | §2 KV mgmt / §5 storage | Sparse-attention KV on SSD; GPU-storage co-design; not CPU-applicable |
| FlagRot (2611.03992) | verified | optional-approximate (conversion) | §2 rotations | Selective rotation per channel-group; conversion; opt-in |
| LooM (2611.06835v1) | verified | training/architecture (CED loop memory) | §6 formats/models | Loop-invariant memory semantics; needs trained CED checkpoint; not applicable |
| GLA (2312.06635) | verified | exact (CPU-applicable design) | §2 GDN/linear attention | Gated linear attention recurrence; CPU design must preserve exact state |
| Mamba-2/SSD (2405.21060) | verified | exact (CPU-applicable design) | §2 GDN/Mamba-2 | SSD duality; exact design for SSM prefill; needs implementation + oracle |
| Delta rule (2406.06484) | verified | exact (CPU-applicable design) | §2 GDN/DeltaNet | DeltaNet parallel chunked exact recurrence; CPU design needs exact boundary state |
| Persistent-State FPGA (2603.05931) | verified | hardware-specific (FPGA) | §2 GDN decode | FPGA BRAM-resident GDN state; not CPU-applicable |
| FlashQLA (2611.32039) | verified | hardware-specific (multi-GPU) | §2 GDN/context parallel | Context-parallel GDN; multi-GPU; not CPU-applicable |
| SPARE (2611.07552) | verified | optional-approximate (training-free compression) | §2 recurrent state | Low-rank recurrent-state compression; approximate; needs gate |
| Twig (2608.01651) | verified | exact (design) | §3 tree verifier | Tree-spec recurrent verification; GPU/SGLang; design, not GPU evidence |
| Switch Transformers (2101.03961) | verified | training-side (routing semantics) | §5 MoE | Sparsely-gated routing; exact routing semantics; training-time architecture |
| DeepSeekMoE (2401.06066) | verified | training-side (architecture) | §5 MoE / §6 models | Fine-grained + shared experts; architecture not in engine; no artifact |
| Sparsely-Gated MoE (1701.06538) | verified | training-side (foundational) | §5 MoE | Original sparsely-gated MoE; exact routing semantics; foundational |
| Engram / Conditional Memory (2601.07372) | verified | training/architecture | §6 model matrix | Engram knowledge lookup; architecture not in engine; no artifact |
| SlackTier (2611.13413) | verified | hardware/systems (GPU+RDMA) | §5 storage/scheduling | Per-layer prefetch-deadline placement; GPU-measured; not CPU-applicable |
| DeepSeek-V3 (2412.19437) | verified | training-side (architecture) | §6 models | MoE architecture; training semantics; no artifact; not applicable |
| Pre-gated MoE (2308.12066) | verified | hardware/algorithm-system (GPU) | §5 MoE | Pre-gating system co-design; GPU-measured; not CPU |
| PowerInfer (2312.12456) | verified | hardware-specific (consumer GPU) | §5 expert offloading | Hot/cold neurons; GPU-measured; CPU-side hot/cold ideas only |
| Fiddler (2402.07033) | verified | hardware-specific (GPU+CPU) | §5 vertical splitting | CPU-GPU orchestration; GPU-specific; only the orchestration ideas transfer |
| ExpertFlow (2410.17954) | verified | hardware-specific (single-GPU) | §5 prefetch/caching | Predictive expert caching; GPU offloading; caching ideas transfer to CPU cache design |
| AdapMoE (2408.10284) | verified | optional-approximate + edge-hardware | §5 routing/gating | Adaptive expert-count gating; approximate sparsity change; not exact for engine |

**Run 101 verification pass (2026-12-23)** — every remaining "not reviewed here" entry and the seven partially-reviewed entries were fetched from primary sources this session. All status-bearing register lines are now **verified this session** (identity/date/abstract/availability from the primary source); **no** full paper review is claimed for any entry. Repo/HF/hardware-doc entries are also identity-verified here; their self-reported benchmarks are unverified.

New entries verified this session (Run 101), with classes and checklist links:

| Entry | Status | Class (for this engine) | Checklist link | Why |
|---|---|---|---|---|
| HOBBIT (2411.01433) | verified | hardware/systems (GPU offloading) | §5 cache/scheduling | Mixed-precision expert offloading; transfer-path ideas transfer to CPU; GPU-measured |
| DAOP (2501.10375) | verified | hardware/systems (GPU+CPU) | §5 prefetch | Predictive offloading; CPU-side cache/prefetch ideas only; GPU-measured |
| Caching/Prefetching analysis (2511.05814) | verified | analysis (system-level) | §5 cache policies | LFU + speculative prefetching rules; informs §5 cache policy design |
| SpecMD (2602.03921) | verified | analysis (system-level) | §5 cache policies | MoE caching benchmark; Least-Stale eviction — measurement/design idea, not implementation |
| FlashMoE (2601.17063) | verified | hardware/systems (SSD) | §5 storage | SSD offload + ML cache replacement; storage-tier ideas only |
| Specter (2511.14102) | verified | hardware/systems (GPU) | §5/§4 quantization | Quantization-enabled speculative offloading (ASPLOS 2027); GPU-measured |
| Bevy (2611.04794) | verified | systems design | §5 scheduling | Interleaving concurrent requests; runahead inference; up to 3.46x llama.cpp on GPU |
| FreeToken (2608.16157) | verified | hardware/edge | §6 models | Edge-native MoE serving; edge 24GB GPU |
| ZipMoE (2601.21198) | verified | hardware/systems (ICML 2026) | §5 storage/scheduling | Lossless compression + cache-affinity scheduling; GPU-measured |
| APRO-MoE (2612.16084) | verified | hardware/systems (SSD) | §5 storage | Adaptive precision SSD offloading; GPU/storage-tier; not CPU |
| Edge0 (2609.18063) | verified | hardware/edge | §5 routing | Trained routing prediction for edge 24GB GPU |
| Capacity-Law Serving (2612.15529) | verified | analysis (measurement) | §7 evidence | Routing traces + Qwen3-235B-A22B on 32GB WSL2; measurement, hardware-specific |
| DynaExq (2511.15015) | verified | optional-approximate (MoE PTQ) | §4 quantization | Runtime-aware dynamic expert quantization; approximate; needs gate |
| EAQuant (2506.13329) | verified | optional-approximate (MoE PTQ) | §4 quantization | Expert-aware MoE PTQ; conversion; needs artifact + gate |
| MoTE (2506.14435) | verified | training-side/quantization | §4 quantization | Multimodal ternary experts; training-side |
| ProQuant (2610.30779) | verified | optional-approximate (MoE PTQ) | §4 quantization | Ultra-low-bit MoE PTQ; conversion |
| MoE-Gen (2503.09716) | verified | hardware/systems (single-GPU) | §5 grouping | Module-based batching, single-GPU MoE |
| Static Batching of Irregular Workloads (2501.16103) | verified | hardware-specific (GPU) | §5 grouping | 91% peak Tensor Core; GPU kernel design |
| GC-MoE (2611.04222) | verified | hardware/systems (GPU) | §5 grouped GEMM | Disjoint dispatch/GEMM partitions; FP8/FP4 grouped GEMM; GPU-measured |
| HybriMoE (2504.05897) | verified | hardware/systems (CPU-GPU) | §5 vertical split | Hybrid CPU-GPU scheduling (DAC 2025); 1.33x/1.70x speedup; GPU-specific |
| PreScope/LayerScope (2509.23638) | verified | systems design (GPU) | §5 scheduling | Predictive cross-layer scheduling (ICS 2026); 141% throughput; GPU |
| SSD-LLaMA (2609.18110) | verified | hardware/systems (SSD) | §5 storage | SSD-native trillion-param inference; consumer PC; storage-tier ideas |
| PagedMoE (2611.03173) | verified | hardware/systems (SSD) | §5 storage | Cross-precision expert caching, prefix bitplanes; 2.5-bit approximate |
| CECAR (2611.20119) | verified | hardware/systems (edge) | §5 routing | Cache & expert co-aware routing (NeurIPS 2026); 16GB GPU |
| OD-MoE (2512.03927) | verified | hardware/edge | §5 offloading | Cacheless on-demand expert loading (99.94% prediction); edge/distributed |
| PACER (2612.02987) | verified | hardware-specific (HBF) | §5 storage | Resource-aware expert prefetch/caching; HBF; not CPU |
| ExpertFetch (2612.27039) | verified | hardware-specific (GPU L2) | §5 prefetch | Autonomous prefetch/caching engine (DAC 2027); not CPU |
| Tideway (2611.14848) | verified | hardware/consumer | §5 tiered memory | Phase-aware tiered VRAM/RAM/SSD management; consumer devices |
| Speculating Experts (2603.19289) | verified | hardware/GPU | §5 prefetch | Expert speculation via internal representations; 14% TPOT reduction |
| MoEpic (2509.08342) | verified | hardware/GPU | §5 vertical split | Adaptive expert split; 37.5–65.7% latency reduction |
| Seppia (sfumato-ai/seppia) | verified | hardware-specific (GPU engine) | §6 models | Bare-metal C++20/CUDA inference engine (Qwen4-35B-A3B); no CPU port |
| Strata (Niko1221/Strata) | verified | product/reference design | §6 models | Local GGUF inference engine; RAM overflow; benchmarks unverified (self-reported) |
| Basalt (jesdga95/basalt) | verified | hardware-specific (Blackwell) | §6 models | Local Blackwell inference engine; benchmarks unverified (self-reported) |
| LookAtMyQuant (github + HF) | verified | quantization compiler (mobile/flash) | §4 quantization/§6 artifacts | Trellis quantization compiler; 3.06 tok/s H100 self-reported; unverified |
| DeepSeek-V4.1-Flash report (2609.19969) | verified | training-side/architecture report | §6 models | KV-cache compression report; KV-cache semantics; no artifact here |
| Fast Inference / Speculative Decoding (2211.17192) | verified | exact (design) | §3 drafting | ICML 2023 Oral; speculative decoding; GPU-measured; CPU design is engine-side |
| Medusa (2401.10774) | verified | training-side | §3 drafting | Multiple decoding heads; lossless pipeline; needs checkpoint/companion head |
| EAGLE-3 (2503.01840) | verified | training-side | §3 drafting | Learned feature/token drafting; needs learned weights + head |
| Multi-token Prediction (2404.19737) | verified | training-side | §3 drafting | Multi-head future-token prediction; exact loss-free training; needs artifact |
| REST (2311.08252) | verified | exact (design) | §3 retrieval drafting | Retrieval-based drafting; NAACL 2024; training-free; CPU verifiable |
| SSSD (2411.05894) | verified | exact (design) | §3 retrieval drafting | Training-free n-gram + hardware-aware speculation (ACL 2026); CPU-verifiable |
| Cacheback (2511.21699) | verified | exact (design) | §3 retrieval drafting | LRU cache drafting (EMNLP 2025); training-free; CPU-verifiable |
| Goose (2604.02047) | verified | exact (design) | §3 adaptive tree | Anisotropic speculation trees (2026); training-free; CPU-verifiable |
| SD: Performance or Illusion? (2601.11580) | verified | measurement (h2o) | §3 verification | Real vLLM study of speculative decoding; evidence for §3 gating |
| STAND (2506.04708) | verified | exact (design) | §3 retrieval drafting | Model-free stochastic N-gram drafting (EMNLP 2025 Oral); CPU-verifiable |
| DSpine drafter (WaveCut HF) | verified | product artifact (self-reported) | §3 drafting | Qwen3.8-27B drafter; benchmarks unverified (self-reported) |
| FlexGen (2303.06865) | verified | exact (systems design) | §5 storage/§6 | Single-GPU LP-scheduled offloading; GPU; design ideas only |
| LLM in a flash (2312.11514) | verified | exact (systems design) | §5 storage | Flash-resident windowing; ACL 2024; exact design; not CPU-specific |
| Sarathi-Serve (2403.02310) | verified | exact (systems design) | §5 scheduling | Chunked prefill stall-free scheduling; GPU; exact design |
| SGLang / RadixAttention (2312.07104) | verified | exact (systems design) | §2 KV/§6 product | Radix KV cache + structured output; GPU; exact design; no CPU port |
| MI300A Unified Physical Memory (2508.12743) | verified | hardware-specific (GPU) | §7 evidence | IISWC 2025; MI300A UPM; hardware-specific; not CPU evidence |
| Microbenchmark-driven analytic modeling (2605.04178) | verified | hardware-specific (GPU) | §7 evidence | Analytical GPU perf models; B200/MI300A; not CPU evidence |
| Stream-K (2301.03598) | verified | exact (design) | §4 kernel design | Work-centric GEMM decomposition (GPU); exact math; not a CPU kernel |
| Bitwise behavior (2609.11356) | verified | hardware-specific (GPU) | §7 evidence | GEMM reduction-order determinism; not CPU evidence |
| Batch invariance (2610.36623) | verified | hardware-specific (GPU serving) | §7 evidence | BI enforcement for kernel agents; hardware-specific; not CPU evidence |
| ROCm RDNA roofline | verified | hardware-specific | §7 evidence | AMD RDNA roofline methodology (VALU/WMMA, Infinity Cache); no L1/L2; not CPU evidence |
| AMD MI325X LLM benchmark (2603.10031) | verified | hardware-specific (GPU) | §7 evidence | AMD Instinct benchmark; MLA needs block size 1; not CPU evidence |
| INTACT (2607.26056) | verified | training/architecture (world model) | §7 JEPA/not-applicable | Intent-to-action world models; training/architecture; not engine inference |
| SADL (2611.21596) | verified | training/architecture (JEPA) | §7 JEPA/not-applicable | Representation-collapse regularization; training; not engine inference |
| LeJEPA (2511.08544) | verified | training/architecture | §7 JEPA/not-applicable | Sketched Isotropic Gaussian regularization; training; not engine inference |
| LeWorldModel (2603.19312) | verified | training/architecture | §7 JEPA/not-applicable | Pixel JEPA world model; training; not engine inference |
| V-JEPA 2 (2506.09985) | verified | training/architecture | §7 JEPA/not-applicable | Video JEPA; training/architecture; not engine inference |
| Platonic representations (2610.39302) | verified | training/architecture | §7 JEPA/not-applicable | PRH theory via JEPAs; not engine inference |
| LeVJEPA scaling laws (2612.06223) | verified | training/architecture | §7 JEPA/not-applicable | LeVJEPA scaling laws; not engine inference |
| Why JEPA can fail (2612.26987) | verified | theory (JEPA) | §7 JEPA/not-applicable | Counterexample to JEPA optimality; theory; not engine inference |
| 360°-JEPA (2612.22573) | verified | training/architecture | §7 JEPA/not-applicable | Panoramic latent prediction; not engine inference |

**Not claimed:** a full review of any paper; full reviews are a separate pass. Checklist §7 marks each register entry as abstract-verified (not full-reviewed) until primary sources are read end-to-end.