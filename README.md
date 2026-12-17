# Tuned rocBLAS kernels for RDNA1 (gfx1010: RX 5700 / 5700 XT)

**Drop-in tuned GEMM kernels that make PyTorch training on an RX 5700 50-70 % faster in fp32, with no rebuild of PyTorch or ROCm.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![ROCm](https://img.shields.io/badge/ROCm-TheRock%20wheels-red.svg)](https://github.com/ROCm/TheRock)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-ee4c2c.svg)](https://pytorch.org)
[![GPU](https://img.shields.io/badge/GPU-gfx1010%20%7C%20RX%205700-informational.svg)](#limitations)

![Training throughput and GEMM TFLOPS, stock vs tuned rocBLAS](docs/media/hero.png)

*Left: GPT training throughput on TinyStories (RX 5700). Right: GEMM throughput range over transformer shapes. Numbers from the tables below; `docs/make_hero.py` redraws the figure.*

## Quick start

```bash
PYTHON=/path/to/your/venv/bin/python scripts/build.sh             # ~15 min, CPU only -> ./library
export ROCBLAS_TENSILE_LIBPATH=$PWD/library                        # point rocBLAS at the tuned kernels
export PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_FILENAME=tunableop_gfx1010.csv
python train.py                                                    # run in fp32, without autocast
```

Or unpack a matching [release](https://github.com/fekoester/gfx1010-tuned-rocblas/releases) instead of building. Details are in [Use](#use).

## Why

AMD's [TheRock](https://github.com/ROCm/TheRock) PyTorch wheels (`torch[device-gfx1010]`) run natively on
RDNA1. However, their rocBLAS contains only **generic "fallback" GEMM kernels** for gfx1010, with no tuned
kernels for any data type. Matrix multiplies therefore run well below what the card can do. A few fp16/bf16
layouts are even 30-150x slower: the `nn.Linear` weight gradient runs at 0.03-0.2 TFLOPS.

This repository rebuilds rocBLAS's own tuned kernels for **navi21 (gfx1030, RDNA2)** for gfx1010, using
AMD's Tensile at the exact commit of the installed rocBLAS. rocBLAS loads the result through
`ROCBLAS_TENSILE_LIBPATH`, so PyTorch and ROCm stay untouched and nothing needs rebuilding.

**Upstream:** the same logic is proposed for rocBLAS itself in
[ROCm/rocm-libraries#18065](https://github.com/ROCm/rocm-libraries/pull/18065) (draft, waiting for a
`rocblas-test` run on gfx1010). Once it ships in the TheRock wheels, the fp32 and fp16 GEMM part of this
repository is no longer needed.

## Results (RX 5700, torch 2.15.0+rocm10.2.0)

GEMM throughput (TFLOPS). Results match stock rocBLAS: relative error ~1e-6 in fp32, ~3e-4 in fp16.

| | stock rocBLAS | tuned library |
|---|---|---|
| fp32, transformer shapes | 4.7-6.3 | **7.2-7.9** (fp32 peak ≈ 7.95) |
| fp16 (fp32 accumulation) | 0.03-4.8 | 5.3-6.6 |
| fp16 (fp16 accumulation, `rocblas_hgemm`) | slow fallback | **15-15.8** (fp16 peak ≈ 15.9) |

[@PelaGB17 reproduced this](https://github.com/ROCm/TheRock/issues/7609) on an **RX 5700 XT** with
rocBLAS 5.9.0.6bdc2324 (torch 2.15.0+rocm10.3.0a20261112): fp32 6.9-8.9 TFLOPS (stock 4.9-7.2), fp16 NN/TN
with fp32 accumulation 6.2-7.3 TFLOPS (stock TN 0.06-0.23), with the same error as stock.

Training a GPT on TinyStories (4096-token BPE), tokens/s:

| model | stock fp32 | tuned + TunableOp, fp32 | tuned, pure fp16 (see below) |
|---|---|---|---|
| 4.3M params (d256, 4 layers, ctx 256) | 92k | **156k** (+70 %) | 182k |
| 12.3M params (d384, 6 layers, ctx 256) | 42k | **64k** (+52 %) | 85k |
| 27.6M params (d512, 8 layers, ctx 512) | 18k | **27k** (+51 %) | 35k |

In a character-level Transformer training run, switching from the old default (bf16 autocast, stock rocBLAS)
to tuned fp32 shortened an epoch from 580 s to 61 s.

Over 300 training steps from the same initialisation, the loss curves of stock fp32 and tuned fp32 match
(3.419 vs 3.418; the first steps are identical).

## Requirements

- Linux, an RDNA1 GPU (tested: RX 5700 / gfx1010)
- A Python venv with AMD's TheRock torch for gfx1010:
  `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1010]"`
- For building: `git`, a system `g++` with libstdc++ headers, and `uv` or `python3 -m venv`. No GPU is needed.

## Use

### 1. Get the library

The library must match the **exact rocBLAS** in your torch wheel. Kernel indices and the file format
change between versions. Check yours:

```bash
python -c "import ctypes,glob,os,_rocm_sdk_libraries as m; l=ctypes.CDLL(glob.glob(os.path.dirname(m.__file__)+'/lib/librocblas.so*')[0]); b=ctypes.create_string_buffer(99); l.rocblas_get_version_string(b,99); print(b.value.decode())"
```

- If a [release](https://github.com/fekoester/gfx1010-tuned-rocblas/releases) matches that version (for example `5.8.0.8faffed0f` = torch 2.15.0+rocm10.2.0), unpack it.
  `library/BUILT_FOR.txt` names the version it was built for.
- Otherwise, build it yourself. This takes about 15 minutes; the script finds the rocBLAS version and source
  commit itself:

```bash
PYTHON=/path/to/your/venv/bin/python scripts/build.sh      # -> ./library
```

### 2. Point rocBLAS at it, and turn on TunableOp

```bash
export ROCBLAS_TENSILE_LIBPATH=/path/to/gfx1010-tuned-rocblas/library
export PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_FILENAME=tunableop_gfx1010.csv
python train.py
```

TunableOp tries the library's kernels for every new GEMM shape and caches the choice in the CSV. This adds
another 10-12 %. The first run spends about a minute tuning. Later runs reuse the cache.

Alternatively, from Python, before the first GPU matrix multiply:

```python
import sys; sys.path.insert(0, "/path/to/gfx1010-tuned-rocblas/python")
import gfx1010
gfx1010.setup(lib="/path/to/gfx1010-tuned-rocblas/library", tunableop_file="tunableop_gfx1010.csv")
with gfx1010.tuning_paused():   # optional: no tuning for one-off shapes, e.g. evaluation
    ...
```

`setup()` also works around two gfx1010 problems (see Known issues).

### 3. Use fp32

With the tuned kernels, **fp32 is the fastest accurate precision** on gfx1010. Run without autocast.
RDNA1 has no `dot2` instruction, so fp16 with fp32 accumulation runs at the fp32 rate plus conversion
overhead. bf16 has no tuned kernels at all (rocBLAS has no navi21 bf16 logic).

### Optional: pure fp16 for about 1.3x more speed

`python/fp16_gemm.py` calls rocBLAS's pure-fp16 GEMM (`rocblas_hgemm`, packed `v_pk_fma_f16`, ~15 TFLOPS)
through ctypes. `enable()` makes it handle every `F.linear` under fp16 autocast. The weight gradient is
accumulated in chunks of 256 rows that are summed in fp32. Each GEMM is accurate to 0.2-0.9 %, about bf16
level.

There is a cost: in a long run (1500 steps, about 4.5 passes over 5.5M tokens) the loss ended **0.09-0.13
nats above fp32**. Smaller chunks and a larger loss scale did not close the gap. Use it when speed matters
more than the last bit of loss, together with `torch.amp.GradScaler`. `bench/check_fp16.py` measures the
accuracy and speed.

## Check it on your card

```bash
export ROCBLAS_TENSILE_LIBPATH=$PWD/library
python bench/mmcheck.py                                    # TFLOPS and error for all GEMM layouts, fp16 + fp32
python bench/tokenize_tinystories.py TinyStoriesV2-GPT4-valid.txt data/
python bench/train_speed.py data/tokens.npy --cfg 384,6,6,256,64 --precision fp32
unset ROCBLAS_TENSILE_LIBPATH; python bench/mmcheck.py     # compare with stock rocBLAS
```

## Known issues on gfx1010 (torch 2.15, TheRock)

- **Triton does not support gfx1010** ("unsupported target"), so `torch.compile` cannot use the GPU.
  torch 2.15 also sends some *eager* ops to Triton through `torch._native`, for example batched outer
  products (`bmm` with K=1), and these crash. Fix: call
  `torch._native.registry.deregister_op_overrides(disable_dsl_names="triton")`, or set
  `TORCH_DISABLE_NATIVE_JIT=1` before importing torch. `gfx1010.setup()` does the former.
  [triton-lang/triton#12747](https://github.com/triton-lang/triton/pull/12747) (open) adds RDNA1/RDNA2
  support to Triton. With it, these overrides compile and run correctly, but the stock wheels do not include it yet.
- **Never set `HSA_OVERRIDE_GFX_VERSION`** with these wheels. It runs gfx1030 code on gfx1010, which
  silently corrupts training. `gfx1010.setup()` removes it when torch has native gfx1010 kernels.
- Only the math backend of `scaled_dot_product_attention` exists. Flash and memory-efficient attention are
  not compiled for gfx1010. hipBLASLt does not support gfx1010 either; PyTorch falls back to rocBLAS.
- With the tuned library, TunableOp has hundreds of candidate kernels per shape. Keep its timings short
  (`setup()` uses 5 ms / 10 iterations) and pause tuning for evaluation loops with many batch shapes.

## How it works

1. `scripts/build.sh` reads the rocBLAS version from the installed wheel (`5.8.0.<commit>`). It then does a
   sparse checkout of `ROCm/rocm-libraries` at that commit (Tensile plus rocBLAS's Tensile logic files).
   It also sets `ROCM_VERSION` from the venv's ROCm SDK. Tensile from rocBLAS 5.9 on needs it and would
   otherwise look for `share/hip/version`, which the wheel does not ship.
2. `scripts/retarget.py` copies rocBLAS's generic fallback logic and the navi21 logic for fp32 (`SB`), fp16
   with fp32 accumulation (`HHS`) and pure fp16 (`HB`). Only the architecture fields change (`gfx1030` →
   `gfx1010`, ISA `[10,3,0]` → `[10,1,0]`). Tile sizes and kernel parameters stay as tuned for navi21.
   Tensile chooses instructions per target: on gfx1010, fp16 with fp32 accumulation uses `v_fma_mix_f32`
   instead of `dot2`.
3. `TensileCreateLibrary` builds the library the same way rocBLAS's build does (lazy loading, msgpack, one
   directory per architecture). It uses the compiler and device libraries from the torch venv's ROCm SDK.

The kernels are navi21-tuned, not tuned on gfx1010 itself. Tuning on the card with the Tensile benchmark
client could gain a few percent more, but fp32 is already within 1-10 % of peak.

## Limitations

- Tested on one RX 5700 (gfx1010) with torch 2.15.0+rocm10.2.0 / rocBLAS 5.8.0.8faffed0f, and by
  @PelaGB17 on an RX 5700 XT with torch 2.15.0+rocm10.3.0a20261112 / rocBLAS 5.9.0.6bdc2324 (see Results).
- `ARCH=gfx1011` / `gfx1012` (Radeon Pro V520 / RX 5500) are accepted by the scripts but untested. Those chips
  have `dot2`, so their fp16 path differs.
- Only fp32, fp16 and pure-fp16 GEMMs are tuned. Everything else (bf16, int8, fp64, complex) uses rocBLAS's
  generic fallback kernels, the same as stock.

## Related projects

- [Causal-Convolution-Transformer-CCT](https://github.com/fekoester/Causal-Convolution-Transformer-CCT): a compact GPT-style language model with a causal-convolution path in every block.
- [latent-class-priors-lm](https://github.com/fekoester/latent-class-priors-lm): do word-class priors help LM embeddings? Experiments on TinyStories and FineWeb, run on an AMD GPU with ROCm.
- [PowerForecastMLOps](https://github.com/fekoester/PowerForecastMLOps): live electricity-demand forecasting with an end-to-end MLOps pipeline.
- [QuantCryptoKaggle](https://github.com/fekoester/QuantCryptoKaggle): walk-forward crypto return forecasting.

## License

The scripts and Python code are MIT (`LICENSE`). The generated kernel library is derived from AMD's Tensile
and rocBLAS (MIT, Copyright Advanced Micro Devices, Inc.); see `NOTICE` and `licenses/`. This project is not
affiliated with AMD.
