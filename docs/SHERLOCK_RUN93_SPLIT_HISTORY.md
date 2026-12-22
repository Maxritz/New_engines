# Run 93: CPU history-partition experiment

## Reference setup

Pinned llama.cpp `de66854b32405bd7a174e32a4b7f6782cc960ed9` was checked out and built separately for reference. Falcon, Qwen3.5 and Prism synthetic fixture setup/comparison gates passed 6/6. Independent comparisons are synthetic F32 fixtures, not proof of quantized real-model parity. Recreate on a clean environment with CMake (3.16+), C++17, git and threads:

```sh
mkdir -p build
git clone https://github.com/ggml-org/llama.cpp.git build/llama-reference
git -C build/llama-reference checkout de66854b32405bd7a174e32a4b7f6782cc960ed9
cmake -S build/llama-reference -B build/reference-build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build build/reference-build --target llama -j2
cmake -S . -B build/ref-tests -DCMAKE_BUILD_TYPE=Release -DGGML_REF_LIBDIR="$PWD/build/reference-build/bin" -DLLAMA_REF_SOURCE="$PWD/build/llama-reference"
cmake --build build/ref-tests -j2 --target falcon_h1_model_test falcon_h1_real_llama_compare qwen35_model_test qwen35_real_llama_compare
ctest --test-dir build/ref-tests -R '^(falcon_h1|qwen35|qwen35_prism)_fixture_(create|reference)$' --output-on-failure
```

Build tools were transient; no external source code was copied into this project. The earlier local Tiny-MoE copy was not retained in the current workspace; Drive was later confirmed enabled, and the comparison was continued as described below.

## Experimental split history

An original CPU implementation computes partial running-max softmax and value sums independently over disjoint key ranges, followed by a stable fixed-order merge. Scratch is bounded by thread count and head width. The caller selects the visible history; GQA is handled by the existing per-head cache offsets. This is mathematically the same softmax but floating-point reduction order differs. Invalid shapes/nonfinite scores return failure without writing output. It is opt-in via `LlamaModel::set_split_history_attention(true)`, and only wired for the default-sequence single-token decode path; prefill, continuous batches and Qwen3.5/Falcon remain unchanged. It is not GPU FlashAttention nor a full implementation of the checklist attention item.

Synthetic tests cover uneven partitions, 1/2/4 threads, strided K/V, lengths 1–513, dimensions including non-SIMD widths, extreme finite scores, invalid inputs, nonfinite scores and comparison against an independent FP64 full softmax. Synthetic two-layer GQA model tests compare seven forced decodes, rewind and reset versus the default implementation. Release 26/26, scalar targeted 2/2, ASan/UBSan targeted 2/2 and unrelated independent fixture gates 6/6 passed. Longer real-model/logit/context, causal/window coverage and performance remain open.

`bench/split_history_attention_bench.cpp` benchmarks the kernel only, same synthetic input, 2 warmup cycles and 9 alternating samples, including split path allocation and thread scheduling, with existing scratch reused for strided baseline. Results `docs/evidence/run93/split-history-kernel-bench.txt` were collected on a shared VM while other compilations/tests were active; they are noisy and not end-to-end performance. Split was slower in most measured cases (e.g. 2 threads/512: 48.7 vs 35.7 microseconds; 4 threads/16384: 1489 vs 1307 microseconds), with one modest kernel-only win at 4 threads/4096 (317 vs 340 microseconds). It therefore remains default off, with no automatic dispatch. Full sample logs, representative models and repeated controlled A/B studies are required before making a deployment decision.

## Real Tiny-MoE expert activation arithmetic

Downloaded the previously tested Drive GGUF (90,008,224 bytes; MD5 `42686b875636d57e93d1b4d5c11ddcbe`); original was never changed. Same-file, four forced tokens, single thread, CPU, F32 KV, FlashAttention disabled; compare matching intermediate tensors and selected expert IDs against the pinned reference. `--ggml-q8` is a partial experimental activation policy, not a guarantee that every quant type or offload mode matches ggml. The first token diverged at layer-0 MoE output (max abs 0.0111182), despite FFN norm max 5.44e-7 and attention output max 2.98e-7. Expert gate/up Q4_K and down Q6_K were still consuming FP32 activations. Added GGML Q8_K activation packing and quantized matrix rows in the **resident, unsplit, two-expert** path when this policy is enabled; default FP32, cache-backed, split-expert, and general top-k paths are unchanged. This executes graph projections rather than just an operator. New token-zero MoE output max error 2.38419e-7; token-zero final logits max error 2.86102e-6 (previously 0.474172). Subsequent tokens still differ: max logit error 0.296113, 0.203306, 0.396603, respectively. Four argmaxes matched, but **real quantized parity remains open**.

All 12 layers select both available experts; selected sets match on all four tokens. Observer order differs in 11–12 layers because native's special two-expert path traverses expert IDs in fixed order while the reference sorts by score. This comparison establishes selected *sets*, not identical route order or routing weights. Native Q8 expert path passed real-model batch versus serial prefill, 1 versus 2 threads and rewind checks (max logged error 0). Those are self-consistency tests, not independent parity. The diagnostic has callbacks and must not be used for timing. Independent stage/error logs are `docs/evidence/run93/tiny-moe-q8-stages.txt` and `tiny-moe-q8-experts-stages.txt`; real state evidence is `tiny-moe-q8-state.txt`. Do not extrapolate to cache-backed, split or general-expert models; these remain to implement/test and the activation mode can be slower.

For token 1, early layer 0–9 diagnostics remained close (for example layer 9 `l_out` max 1.91e-6); layer 10 attention output differed 0.00047208, followed by MoE output 0.014201. Quantization threshold amplification is plausible but unproven; further isolation is required. The full Release suite passed 26/26 and targeted scalar/ASan/UBSan synthetic suites each passed 3/3 after the Q8 integration. A separate ASan/UBSan run on the real model was stopped after exceeding three minutes and **did not complete**; only its Release real state test passed. A final condition-only dispatch adjustment was followed by the Release model test and the real state test, not another full sanitizer run. The verified local GGUF was deleted; Drive originals were untouched.
