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

- [ ] The Era of 1-bit LLMs — <https://arxiv.org/abs/2402.17764> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] BitNet b1.58 2B4T Technical Report — <https://arxiv.org/abs/2504.12285> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] bitnet.cpp — <https://arxiv.org/abs/2502.11880> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] T-MAC — <https://arxiv.org/abs/2407.00088> — selected passages reviewed; full review pending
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
- [ ] GQA — <https://arxiv.org/abs/2305.13245> — selected method/setup reviewed; full review pending
- [ ] FlashDecoding++ — <https://arxiv.org/abs/2311.01282> — selected passages reviewed; full review pending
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
- [ ] Gated Delta Networks — <https://arxiv.org/abs/2412.06464> — selected passages reviewed; full review pending
- [ ] Persistent-State Dataflow Accelerator for Linear Attention — <https://arxiv.org/abs/2603.05931> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] FlashQLA — <https://arxiv.org/abs/2611.32039> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] SPARE — <https://arxiv.org/abs/2611.07552> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] SpecLA — <https://arxiv.org/abs/2607.16673> — selected passages reviewed; full review pending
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
- [ ] Fast Inference of MoE with Offloading — <https://arxiv.org/abs/2312.17238> — selected methods/evaluation reviewed; full review pending
- [ ] MoE-Infinity — <https://arxiv.org/abs/2401.14361> — selected methods/evaluation reviewed; full review pending
- [ ] Fiddler — <https://arxiv.org/abs/2402.07033> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] ExpertFlow — <https://arxiv.org/abs/2410.17954> — **verified this session**: identity/date/abstract from the primary source; full review pending
- [ ] AdapMoE — <https://arxiv.org/abs/2408.10284> — **verified this session**: identity/date/abstract from the primary source; full review pending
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

## Run 100 review pass — verification status (2026-12-22)

Honest status for each register entry. **Verified this session** = identity/date/abstract checked against the primary source (arXiv abstract or the linked paper/repo) for that entry; full paper review is NOT done for any entry. **Not re-verified this session** = identity/title assembled from the register's own listing; do not treat as reviewed.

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

**Not re-verified this session** (their '— not reviewed here' status is unchanged; classified from the register's titles and domain knowledge, **not** from a primary-source read). Honestly: do NOT treat any unlisted entry as reviewed or as a license to imitate it. Full reviews remain pending for every entry, verified or not, until the primary sources are read; the two-and-a-half-page-per-entry abstract pass here is the strongest verification available in one session.
