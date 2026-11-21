"""
One-call PyTorch setup for RDNA1 GPUs (gfx1010: RX 5700 / 5700 XT) with AMD's TheRock wheels.

    import gfx1010
    gfx1010.setup(lib="/path/to/gfx1010-tuned-rocblas/library", tunableop_file="tunableop_gfx1010.csv")

Call it before the first GPU matrix multiply (rocBLAS reads its kernel library when it first starts). It:

- points rocBLAS at the tuned kernel library (ROCBLAS_TENSILE_LIBPATH),
- enables PyTorch TunableOp with short timings and a CSV cache (loaded on first use, saved at exit),
- turns off torch's native Triton overrides: torch 2.15 sends some eager ops (e.g. batched outer products)
  to Triton kernels, and Triton cannot compile for gfx1010 ("unsupported target"),
- drops HSA_OVERRIDE_GFX_VERSION if torch has native gfx1010 kernels (the override runs gfx1030 code on
  gfx1010, which silently corrupts training). This part runs at import time, before HIP starts.

Use fp32 (no autocast) on gfx1010: with the tuned kernels it is faster than bf16 and PyTorch's fp16 GEMMs.
`tuning_paused()` stops new TunableOp tuning, e.g. around evaluation passes with many batch shapes.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import torch

__all__ = ["setup", "tuning_paused"]


def _drop_hsa_override():
    if "HSA_OVERRIDE_GFX_VERSION" not in os.environ or not torch.version.hip:
        return
    try:
        if "gfx1010" in torch._C._cuda_getArchFlags().split():
            os.environ.pop("HSA_OVERRIDE_GFX_VERSION")
    except Exception:
        pass


_drop_hsa_override()


def _disable_triton_overrides():
    try:
        from torch._native.registry import deregister_op_overrides
    except ImportError:  # older torch: no native overrides
        return
    deregister_op_overrides(disable_dsl_names="triton")


def setup(lib: str | None = None, tunableop_file: str | None = "tunableop_gfx1010.csv", tune: bool = True,
          device: int = 0, verbose: bool = True) -> str:
    """Returns the GPU architecture. Does nothing beyond reporting it on GPUs other than gfx1010."""
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] if torch.version.hip else ""
    if arch != "gfx1010":
        if verbose:
            print(f"gfx1010.setup: GPU is {arch or 'not AMD'}, nothing changed")
        return arch
    _disable_triton_overrides()
    if lib:
        if not os.path.isfile(os.path.join(lib, "TensileLibrary_lazy_gfx1010.dat")):
            raise FileNotFoundError(f"no gfx1010 Tensile library in {lib}")
        os.environ.setdefault("ROCBLAS_TENSILE_LIBPATH", lib)
    if tunableop_file:
        import torch.cuda.tunable as tunable

        tunable.enable(True)
        tunable.tuning_enable(tune)
        tunable.set_max_tuning_duration(5)  # hundreds of candidate kernels per GEMM shape
        tunable.set_max_tuning_iterations(10)
        tunable.set_filename(tunableop_file, insert_device_ordinal=False)
    if verbose:
        print(f"gfx1010.setup: rocBLAS kernels {os.environ.get('ROCBLAS_TENSILE_LIBPATH', 'stock')}, "
              f"TunableOp {'off' if not tunableop_file else tunableop_file + (' (tuning)' if tune else '')}")
    return arch


@contextmanager
def tuning_paused():
    """No new TunableOp tuning inside the block; cached choices are still used."""
    import torch.cuda.tunable as tunable

    was = tunable.is_enabled() and tunable.tuning_is_enabled()
    if was:
        tunable.tuning_enable(False)
    try:
        yield
    finally:
        if was:
            tunable.tuning_enable(True)
