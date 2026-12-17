#!/usr/bin/env bash
# Build tuned rocBLAS (Tensile) GEMM kernels for RDNA1 GPUs (gfx1010: RX 5700 / 5700 XT) that match the rocBLAS
# shipped in an AMD TheRock PyTorch wheel. Takes ~15 min on 12 cores; no GPU needed.
#
#   PYTHON=/path/to/venv/bin/python scripts/build.sh          # venv with torch[device-gfx1010] from AMD's index
#   export ROCBLAS_TENSILE_LIBPATH=$PWD/library                # then use it
#
# Variables: PYTHON (default python3), ARCH (gfx1010; gfx1011/gfx1012 untested), OUT (default ./library),
#            WORK (default ./_build), ROCM_LIBRARIES_REF (default: the commit of the installed rocBLAS), JOBS,
#            ROCM_VERSION (default: the version of the venv's ROCm SDK).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
PYTHON=${PYTHON:-python3}
ARCH=${ARCH:-gfx1010}
OUT=${OUT:-$ROOT/library}
WORK=${WORK:-$ROOT/_build}
JOBS=${JOBS:-$(nproc)}

# 1) the ROCm SDK inside the torch venv: compiler, device libraries, installed rocBLAS version
read -r SDK ROCBLAS_VERSION < <("$PYTHON" - <<'EOF'
import ctypes, glob, os
import _rocm_sdk_core, _rocm_sdk_libraries
lib = ctypes.CDLL(glob.glob(os.path.join(os.path.dirname(_rocm_sdk_libraries.__file__), "lib", "librocblas.so*"))[0])
buf = ctypes.create_string_buffer(256)
lib.rocblas_get_version_string(buf, ctypes.c_size_t(256))
print(os.path.dirname(_rocm_sdk_core.__file__), buf.value.decode())
EOF
)
LLVM=$SDK/lib/llvm/bin
REF=${ROCM_LIBRARIES_REF:-${ROCBLAS_VERSION##*.}}
# Tensile (rocBLAS 5.9 and later) reads the ROCm version from share/hip/version, which the SDK wheel does not
# ship; without it TensileCreateLibrary stops with "Failed to get ROCm version". The wheel records it here.
if [ -z "${ROCM_VERSION:-}" ]; then
  ROCM_VERSION=$(cat "$SDK/.info/version" 2>/dev/null) || { echo "cannot read $SDK/.info/version; set ROCM_VERSION"; exit 1; }
fi
export ROCM_VERSION
echo "rocBLAS $ROCBLAS_VERSION -> rocm-libraries commit $REF, arch $ARCH, ROCm $ROCM_VERSION"

# 2) a libstdc++ the device compiler can use (highest installed version that has headers)
TRIPLE=$(gcc -dumpmachine 2>/dev/null || echo x86_64-linux-gnu)
GCCVER=$(ls /usr/include/c++ 2>/dev/null | sort -V | while read -r v; do [ -d "/usr/lib/gcc/$TRIPLE/$v" ] && echo "$v"; done | tail -1)
[ -n "$GCCVER" ] || { echo "no libstdc++ headers found (install g++ / libstdc++-dev)"; exit 1; }

mkdir -p "$WORK" && cd "$WORK"

# 3) Tensile + rocBLAS logic files at the exact commit of the installed rocBLAS (sparse checkout)
if [ ! -d rocm-libraries ]; then
  git clone -q --filter=blob:none --no-checkout https://github.com/ROCm/rocm-libraries.git
  git -C rocm-libraries sparse-checkout set --no-cone /shared/tensile /projects/rocblas/library/src/blas3/Tensile
fi
git -C rocm-libraries checkout -q "$REF"

# 4) Python environment for Tensile
if [ ! -x tensile-venv/bin/python ]; then
  if command -v uv >/dev/null; then
    uv venv -q --python 3.12 tensile-venv && uv pip install -q --python tensile-venv/bin/python pyyaml msgpack joblib rich
  else
    python3 -m venv tensile-venv && tensile-venv/bin/pip install -q pyyaml msgpack joblib rich
  fi
fi

# 5) compiler wrapper: ROCm device libraries from the SDK + system libstdc++ headers
mkdir -p bin
cat > bin/amdclang++ <<EOW
#!/bin/sh
exec "$LLVM/amdclang++" --rocm-path="$SDK" --rocm-device-lib-path="$SDK/lib/llvm/amdgcn/bitcode" \\
  --gcc-install-dir="/usr/lib/gcc/$TRIPLE/$GCCVER" -Wno-gcc-install-dir-libstdcxx "\$@"
EOW
# assembler: the clang driver otherwise writes its own install path into every tuned kernel file as an rpath
# (Tensile accepts only known compiler names, hence a second folder)
mkdir -p bin-asm
cat > bin-asm/amdclang++ <<EOW
#!/bin/sh
exec "$LLVM/amdclang++" -fno-rtlib-add-rpath -Wno-unused-command-line-argument "\$@"
EOW
chmod +x bin/amdclang++ bin-asm/amdclang++

# 6) logic: rocBLAS's generic fallback + navi21 (gfx1030) tuned fp16 (HHS, HB) and fp32 (SB), retargeted
L=rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full
rm -rf logic
tensile-venv/bin/python -I "$HERE/retarget.py" --arch "$ARCH" "$L" logic '(HHS_BH|_SB|_HB)(_GB)?\.yaml$'

# 7) build the library the way rocBLAS does (lazy loading, one directory per architecture)
T=rocm-libraries/shared/tensile
rm -rf tbuild "$T/build_tmp"
echo "building (log: $WORK/tensile.log) ..."
PYTHONPATH=$T tensile-venv/bin/python "$T/Tensile/bin/TensileCreateLibrary" \
  --cxx-compiler "$PWD/bin/amdclang++" --c-compiler "$LLVM/amdclang" --assembler "$PWD/bin-asm/amdclang++" \
  --offload-bundler "$LLVM/clang-offload-bundler" --architecture "$ARCH" --code-object-version default \
  --library-format msgpack --separate-architectures --lazy-library-loading --merge-files --no-enumerate \
  --jobs "$JOBS" "$PWD/logic" "$PWD/tbuild" HIP > tensile.log 2>&1 || { tail -c 3000 tensile.log; exit 1; }

rm -rf "$OUT" && mkdir -p "$(dirname "$OUT")" && cp -r "tbuild/library/$ARCH" "$OUT"
rm -f "$OUT/TensileManifest.txt"   # build-time file list with local paths; not used at runtime
echo "rocBLAS $ROCBLAS_VERSION, $ARCH, rocm-libraries $REF" > "$OUT/BUILT_FOR.txt"
echo "done: export ROCBLAS_TENSILE_LIBPATH=$OUT"
