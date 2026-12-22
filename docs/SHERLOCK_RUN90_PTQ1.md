# Run 90: native CPU PTQ1_0 matrices

Added GGUF type 143 extent tracking, scalar PTQ1_0 128-value block dequantization,
and `Matrix` FP32-activation row, vector and batch operations. Column slicing
uses 128-element blocks. The new code is independent of the optional external
backend. It is a correctness-oriented scalar path, not a speed optimization.
Qwen3.5/Bonsai architecture dispatch still rejects the native graph; this is
not end-to-end model support.

## Validation

* A generated GGUF fixture exercises extent, independently encoded ternary
  trits, row extraction, vector/batch, row partitions, invalid dimensions and
  overflow handling. Forced-scalar and ASan+UBSan tests passed.
* Pinned external ggml commit `de66854b32405bd7a174e32a4b7f6782cc960ed9`
  provided independent reference quantization/dequantization. 1,152,000
  synthetic values were exactly equal to ggml dequantization; matrix results
  vs double-precision dots over ggml-dequantized weights had max abs
  `0.000186067`. This is not a comparison with ggml's Q8 activation matrix dot.
* For the assembled Drive `Ternary-Bonsai-2-2B-PTQ1_0.gguf`, checked each
  shard's MD5 and whole-file MD5 `657fbddf50cbf66a36d1d0e46d98f03c`.
  Sampled four rows from each of 150 eligible PTQ matrices (the large embedding
  is excluded by the test's 8 MiB tensor limit). All 1,622,016 dequantized
  values matched ggml exactly; 600 native FP32-input dots versus independent
  FP64 dots over ggml-dequantized weights had max abs `1.93285e-6`.
  Before/after SHA-256 and raw results are in `docs/evidence/run90/`. Local
  model deleted after test; Drive originals unchanged.
* Default Release CTest passed 22/22. This build does not include the optional
  llama.cpp adapter; the additional test replaces its optional test in the
  count. No full-model logits, projection speed benchmark or GPU test was run.

## Reproduce optional independent comparison

Build ggml shared libraries from the pinned commit, then (adjust paths as needed):

```sh
g++ -std=c++17 -O2 -Iinclude -I<ggml-src>/ggml/include \
  tests/ptq1_ggml_compare.cpp build/native/libengine_cpu.a build/native/libengine_gguf.a \
  -L<ggml-build>/bin -Wl,-rpath,<ggml-build>/bin -lggml-base -pthread -o ptq1_ggml_compare
./ptq1_ggml_compare
# Build tests/ptq1_real_ggml_compare.cpp with the same flags and pass a local GGUF.
```

The reference generated quantized inputs for the synthetic check; the real
file check independently dequantizes the actual file. Neither establishes the
full hybrid graph or equivalence to ggml's Q8-activation arithmetic.
