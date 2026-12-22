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

Except the seven partially reviewed entries above, entries are **unreviewed in this pass**; next action is fetch the primary source, verify identity/date and assess applicability/requirements, then update the checklist and evidence. The reference register's last-updated date and performance figures are not independently verified. Papers proposing altered model/training semantics require explicit artifacts and accuracy gates; hardware-specific work requires appropriate hardware.

## Source index — review outstanding


### 2.1 Quantization, ternary weights and low-bit GEMM

- [ ] The Era of 1-bit LLMs — <https://arxiv.org/abs/2402.17764> — not reviewed here
- [ ] BitNet b1.58 2B4T Technical Report — <https://arxiv.org/abs/2504.12285> — not reviewed here
- [ ] bitnet.cpp — <https://arxiv.org/abs/2502.11880> — not reviewed here
- [ ] T-MAC — <https://arxiv.org/abs/2407.00088> — selected passages reviewed; full review pending
- [ ] LUT-GEMM — <https://arxiv.org/abs/2206.09557> — not reviewed here
- [ ] MARLIN — <https://arxiv.org/abs/2408.11743> — not reviewed here
- [ ] QuIP# — <https://arxiv.org/abs/2402.04396> — not reviewed here
- [ ] QuaRot — <https://arxiv.org/abs/2404.00456> — not reviewed here
- [ ] SpinQuant — <https://arxiv.org/abs/2405.16406> — not reviewed here
- [ ] FlatQuant — <https://arxiv.org/abs/2410.09426> — not reviewed here
- [ ] Massive Activations in LLMs — <https://arxiv.org/abs/2402.17762> — not reviewed here
- [ ] SmoothQuant — <https://arxiv.org/abs/2211.10438> — not reviewed here
- [ ] Pretraining LLMs with NVFP4 — <https://arxiv.org/abs/2509.25149> — not reviewed here

### 2.2 Attention, KV cache and long context

- [ ] FlashAttention — <https://arxiv.org/abs/2205.14135> — not reviewed here
- [ ] FlashAttention-2 — <https://arxiv.org/abs/2307.08691> — not reviewed here
- [ ] GQA — <https://arxiv.org/abs/2305.13245> — selected method/setup reviewed; full review pending
- [ ] FlashDecoding++ — <https://arxiv.org/abs/2311.01282> — selected passages reviewed; full review pending
- [ ] PagedAttention / vLLM — <https://arxiv.org/abs/2309.06180> — not reviewed here
- [ ] KIVI — <https://arxiv.org/abs/2402.02750> — not reviewed here
- [ ] KVQuant — <https://arxiv.org/abs/2401.18079> — not reviewed here
- [ ] QServe — <https://arxiv.org/abs/2405.04532> — not reviewed here
- [ ] RotateKV — <https://arxiv.org/abs/2501.16383> — not reviewed here
- [ ] PolarQuant — <https://arxiv.org/abs/2502.02617> — not reviewed here
- [ ] SageAttention / SageAttention2 — <https://arxiv.org/abs/2410.02367>, <https://arxiv.org/abs/2411.10958> — not reviewed here
- [ ] InfiniGen — <https://arxiv.org/abs/2406.19707> — not reviewed here
- [ ] MFlashKV — <https://arxiv.org/abs/2612.09588> — not reviewed here
- [ ] FlagRot (ROT/HAV/FlagRot-QW codec reference) — <https://arxiv.org/abs/2611.03992> — not reviewed here
- [ ] LooM: Loop-Invariant Memory for Causal Encoder–Decoder Language Models — <https://arxiv.org/html/2611.06835v1> — not reviewed here

### 2.3 GDN / linear attention recurrence

- [ ] Gated Linear Attention (GLA) — <https://arxiv.org/abs/2312.06635> — not reviewed here
- [ ] Mamba-2 / SSD — <https://arxiv.org/abs/2405.21060> — not reviewed here
- [ ] Parallelizing Linear Transformers with Delta Rule — <https://arxiv.org/abs/2406.06484> — not reviewed here
- [ ] Gated Delta Networks — <https://arxiv.org/abs/2412.06464> — selected passages reviewed; full review pending
- [ ] Persistent-State Dataflow Accelerator for Linear Attention — <https://arxiv.org/abs/2603.05931> — not reviewed here
- [ ] FlashQLA — <https://arxiv.org/abs/2611.32039> — not reviewed here
- [ ] SPARE — <https://arxiv.org/abs/2611.07552> — not reviewed here
- [ ] SpecLA — <https://arxiv.org/abs/2607.16673> — selected passages reviewed; full review pending
- [ ] Twig — <https://arxiv.org/abs/2608.01651> — not reviewed here

### 2.4 MoE inference, expert caching and CPU-GPU/disk streaming

- [ ] Switch Transformers — <https://arxiv.org/abs/2101.03961> — not reviewed here
- [ ] DeepSeekMoE — <https://arxiv.org/abs/2401.06066> — not reviewed here
- [ ] Sparsely-Gated MoE (Shazeer et al.) — <https://arxiv.org/abs/1701.06538> — not reviewed here
- [ ] Conditional Memory via Scalable Lookup (Engram) — <https://arxiv.org/abs/2601.07372> — not reviewed here
- [ ] Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines (SlackTier) — <https://arxiv.org/abs/2611.13413> — not reviewed here
- [ ] DeepSeek-V3 Technical Report — <https://arxiv.org/abs/2412.19437> — not reviewed here
- [ ] Pre-gated MoE — <https://arxiv.org/abs/2308.12066> — not reviewed here
- [ ] PowerInfer — <https://arxiv.org/abs/2312.12456> — not reviewed here
- [ ] Fast Inference of MoE with Offloading — <https://arxiv.org/abs/2312.17238> — selected methods/evaluation reviewed; full review pending
- [ ] MoE-Infinity — <https://arxiv.org/abs/2401.14361> — selected methods/evaluation reviewed; full review pending
- [ ] Fiddler — <https://arxiv.org/abs/2402.07033> — not reviewed here
- [ ] ExpertFlow — <https://arxiv.org/abs/2410.17954> — not reviewed here
- [ ] AdapMoE — <https://arxiv.org/abs/2408.10284> — not reviewed here
- [ ] HOBBIT — <https://arxiv.org/abs/2411.01433> — not reviewed here
- [ ] DAOP — <https://arxiv.org/abs/2501.10375> — not reviewed here
- [ ] In-depth Analysis on Caching/Pre-fetching in MoE — <https://arxiv.org/abs/2511.05814> — not reviewed here
- [ ] SpecMD — <https://arxiv.org/abs/2602.03921> — not reviewed here
- [ ] FlashMoE — <https://arxiv.org/abs/2601.17063> — not reviewed here
- [ ] Specter / MoE-SpeQ — <https://arxiv.org/abs/2511.14102> — not reviewed here
- [ ] Bevy — <https://arxiv.org/abs/2611.04794> — not reviewed here
- [ ] FreeToken — <https://arxiv.org/abs/2608.16157> — not reviewed here
- [ ] ZipMoE — <https://arxiv.org/abs/2601.21198> — not reviewed here
- [ ] APRO-MoE — <https://arxiv.org/abs/2612.16084> — not reviewed here
- [ ] Edge0 — <https://arxiv.org/abs/2609.18063> — not reviewed here
- [ ] Capacity-Law Serving of a 235B MoE — <https://arxiv.org/abs/2612.15529> — not reviewed here
- [ ] Dynamic Expert Quantization — <https://arxiv.org/abs/2511.15015> — not reviewed here
- [ ] EAQuant — <https://arxiv.org/abs/2506.13329> — not reviewed here
- [ ] MoTE — <https://arxiv.org/abs/2506.14435> — not reviewed here
- [ ] ProQuant — <https://arxiv.org/abs/2610.30779> — not reviewed here
- [ ] MoE-Gen — <https://arxiv.org/abs/2503.09716> — not reviewed here
- [ ] Static Batching of Irregular Workloads on GPUs — <https://arxiv.org/abs/2501.16103> — not reviewed here
- [ ] GC-MoE — <https://arxiv.org/abs/2611.04222> — not reviewed here
- [ ] HybriMoE — <https://arxiv.org/abs/2504.05897> — not reviewed here
- [ ] PreScope / LayerScope — <https://arxiv.org/abs/2509.23638> — not reviewed here
- [ ] SSD-LLaMA — <https://arxiv.org/abs/2609.18110> — not reviewed here
- [ ] PagedMoE — <https://arxiv.org/abs/2611.03173> — not reviewed here
- [ ] CECAR — <https://arxiv.org/abs/2611.20119> — not reviewed here
- [ ] OD-MoE — <https://arxiv.org/abs/2512.03927> — not reviewed here
- [ ] PACER — <https://arxiv.org/abs/2612.02987> — not reviewed here
- [ ] ExpertFetch — <https://arxiv.org/abs/2612.27039> — not reviewed here
- [ ] Tideway — <https://arxiv.org/abs/2611.14848> — not reviewed here
- [ ] Speculating Experts — <https://arxiv.org/abs/2603.19289> — not reviewed here
- [ ] MoEpic — <https://arxiv.org/abs/2509.08342> — not reviewed here
- [ ] Seppia — <https://github.com/sfumato-ai/seppia> — not reviewed here
- [ ] Strata — <https://github.com/Niko1221/Strata> — not reviewed here
- [ ] Basalt — <https://github.com/jesdga95/basalt> — not reviewed here
- [ ] LookAtMyQuant — <https://github.com/ShinMegamiBoson/lookatmyquant>, <https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB> — not reviewed here
- [ ] DeepSeek-V4.1-Flash report — <https://arxiv.org/abs/2609.19969> — not reviewed here

### 2.5 Speculative decoding and drafting

- [ ] Fast Inference from Transformers via Speculative Decoding — <https://arxiv.org/abs/2211.17192> — not reviewed here
- [ ] Medusa — <https://arxiv.org/abs/2401.10774> — not reviewed here
- [ ] EAGLE-3 — <https://arxiv.org/abs/2503.01840> — not reviewed here
- [ ] Multi-token Prediction — <https://arxiv.org/abs/2404.19737> — not reviewed here
- [ ] REST — <https://arxiv.org/abs/2311.08252> — not reviewed here
- [ ] SSSD — <https://arxiv.org/abs/2411.05894> — not reviewed here
- [ ] Cacheback — <https://arxiv.org/abs/2511.21699> — not reviewed here
- [ ] Goose — <https://arxiv.org/abs/2604.02047> — not reviewed here
- [ ] Speculative Decoding: Performance or Illusion? — <https://arxiv.org/abs/2601.11580> — not reviewed here
- [ ] STAND — <https://arxiv.org/abs/2506.04708> — not reviewed here
- [ ] DSpine drafter (Tencent) — <https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-all> — not reviewed here

### 2.6 Systems, scheduling and measurement papers

- [ ] FlexGen — <https://arxiv.org/abs/2303.06865> — not reviewed here
- [ ] LLM in a flash — <https://arxiv.org/abs/2312.11514> — not reviewed here
- [ ] Sarathi-Serve — <https://arxiv.org/abs/2403.02310> — not reviewed here
- [ ] SGLang / RadixAttention — <https://arxiv.org/abs/2312.07104> — not reviewed here
- [ ] Dissecting CPU-GPU Unified Physical Memory on AMD MI300A — <https://arxiv.org/abs/2508.12743> — not reviewed here
- [ ] Microbenchmark-Driven Analytical Performance Modeling — <https://arxiv.org/abs/2605.04178> — not reviewed here
- [ ] Stream-K — <https://arxiv.org/abs/2301.03598> — not reviewed here
- [ ] Taming Bitwise Behavior in GPU Kernels with Tensor Core — <https://arxiv.org/abs/2609.11356> — not reviewed here
- [ ] God Does Not Play Dice: Batch Invariance — <https://arxiv.org/abs/2610.36623> — not reviewed here
- [ ] ROCm Compute Profiler RDNA Roofline — <https://rocm.docs.amd.com/projects/rocprofiler-compute/en/develop/conceptual/rdna/roofline.html> — not reviewed here
- [ ] AMD Instinct LLM inference benchmark — <https://arxiv.org/abs/2603.10031> — not reviewed here

### 2.7 JEPA / representation-learning papers (reviewed, not applicable as engine code)

- [ ] INTACT — <https://arxiv.org/abs/2607.26056> — not reviewed here
- [ ] SADL — <https://arxiv.org/abs/2611.21596> — not reviewed here
- [ ] LeJEPA — <https://arxiv.org/abs/2511.08544> — not reviewed here
- [ ] LeWorldModel — <https://arxiv.org/abs/2603.19312> — not reviewed here
- [ ] V-JEPA 2 — <https://arxiv.org/abs/2506.09985> — not reviewed here
- [ ] Platonic representations — <https://arxiv.org/abs/2610.39302> — not reviewed here
- [ ] LeVJEPA scaling laws — <https://arxiv.org/abs/2612.06223> — not reviewed here
- [ ] Chen, Why JEPA and LeJEPA Can Fail — <https://arxiv.org/abs/2612.26987> — not reviewed here
- [ ] 360°-JEPA — <https://arxiv.org/abs/2612.22573> — not reviewed here
