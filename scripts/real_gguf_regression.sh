#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${1:-/tmp/gguf_models}"
BUILD_DIR="${BUILD_DIR:-/tmp/ne_reg_build}"
mkdir -p "$BUILD_DIR"

ZEN3_BASE="${ZEN3_BASE:-1}"
EXTRA_DEFS=""
if [[ "$ZEN3_BASE" == "1" ]]; then
  EXTRA_DEFS="-DENGINE_DISABLE_AVX512=1 -DENGINE_DISABLE_AVXVNNI=1"
fi
CXXFLAGS="-std=c++17 -O3 -DNDEBUG -pthread ${EXTRA_DEFS} -I${REPO_ROOT}/include"
SRCS=(
  thread_pool cpu quant tensor ops gguf expert_file_cache memory_preflight
  paged_kv tuning drafter_artifact prefix_cache hybrid qwen35_mixer
  qwen35_model falcon_h1_model dory2_model loopres decoder llama_model
  microbatch speculative prompt_lookup experimental_speculative
  sampling_primitives parallel_speculative
)

echo "=== Building engine objects into ${BUILD_DIR} ==="
for s in "${SRCS[@]}"; do
  src="${REPO_ROOT}/src/${s}.cpp"
  obj="${BUILD_DIR}/${s}.o"
  if [[ ! -f "$obj" || "$src" -nt "$obj" ]]; then
    g++ $CXXFLAGS -c "$src" -o "$obj"
  fi
done

g++ $CXXFLAGS "${REPO_ROOT}/tools/real_gguf_regression.cpp" "${BUILD_DIR}"/*.o -o "${BUILD_DIR}/real_gguf_regression"
g++ $CXXFLAGS "${REPO_ROOT}/tests/dory2_model_test.cpp" "${BUILD_DIR}"/*.o -o "${BUILD_DIR}/dory2_model_test"

echo "=== Running dory2 synthetic unit test ==="
"${BUILD_DIR}/dory2_model_test"

echo "=== Running real-GGUF regression suite (${MODEL_DIR}) ==="
"${BUILD_DIR}/real_gguf_regression" "$MODEL_DIR"

# Validate split-part-1 header schema for any dory2 .001 file in MODEL_DIR
for part in "${MODEL_DIR}"/*Dory2*.gguf.001 "${MODEL_DIR}"/*dory2*.gguf.001; do
  if [[ -f "$part" ]]; then
    echo "=== Validating dory2 split-part-1 header: $(basename "$part") ==="
    python3 - "$part" <<'PY'
import struct, sys
p = sys.argv[1]
with open(p, "rb") as f:
    magic = f.read(4)
    assert magic == b"GGUF", f"bad magic: {magic!r}"
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
    def rstr():
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")
    def rval(t):
        if t in (0,1,7): return struct.unpack("<B", f.read(1))[0]
        if t in (2,3): return struct.unpack("<H", f.read(2))[0]
        if t in (4,5,6): return struct.unpack({4:"<I",5:"<i",6:"<f"}[t], f.read(4))[0]
        if t == 8: return rstr()
        if t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et == 8:
                for _ in range(cnt): rstr()
                return f"str[{cnt}]"
            f.read({0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et] * cnt)
            return f"arr[{cnt}]"
        return struct.unpack({10:"<Q",11:"<q",12:"<d"}[t], f.read(8))[0]
    meta = {}
    for _ in range(nkv):
        k = rstr(); t, = struct.unpack("<I", f.read(4)); meta[k] = rval(t)
    assert meta.get("general.architecture") == "dory2"
    nb = meta["dory2.block_count"]
    pat = meta["dory2.layer_pattern"]
    assert len(pat) == nb
    assert meta["dory2.input_layer_count"] + meta["dory2.recurrent_layer_count"] + meta["dory2.output_layer_count"] == nb
    assert meta["dory2.recurrent_kv_cache_mode"] == "per_loop"
    print(f"DORY2_PART1_SCHEMA_OK ver={ver} tensors={nt} blocks={nb} "
          f"(in={meta['dory2.input_layer_count']} rec={meta['dory2.recurrent_layer_count']} out={meta['dory2.output_layer_count']}) "
          f"loops={meta['dory2.num_loops']} hh={meta['dory2.ssm.householder_count']} mode={meta['dory2.recurrent_kv_cache_mode']}")
PY
  fi
done
