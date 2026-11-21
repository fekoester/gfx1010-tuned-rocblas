"""GEMM speed (TFLOPS) and accuracy for all four transpose layouts, fp16 and fp32, at transformer-like shapes.

    python bench/mmcheck.py [fp16,fp32]

Accuracy in parentheses: max |C - ref| / max |ref| against a float64 reference on the GPU.
Run once with and once without ROCBLAS_TENSILE_LIBPATH to compare tuned and stock kernels.
"""
import sys
import time

import torch

DEV = "cuda"
SHAPES = [("square 4096", 4096, 4096, 4096), ("x @ W^T", 16384, 1536, 384), ("weight grad", 1536, 384, 16384),
          ("head weight grad", 4096, 384, 16384), ("head forward", 16384, 4096, 384), ("attention-like", 8192, 256, 64)]
DTYPES = {"fp16": torch.float16, "fp32": torch.float32}


def run(a, b, reps=5):
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        a @ b
    torch.cuda.synchronize()
    return (time.time() - t) / reps


names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["fp16", "fp32"]
for name in names:
    dt = DTYPES[name]
    for label, M, N, K in SHAPES:
        res = []
        for ta in (False, True):
            for tb in (False, True):
                a = torch.randn(K, M, device=DEV, dtype=dt).t() if ta else torch.randn(M, K, device=DEV, dtype=dt)
                b = torch.randn(N, K, device=DEV, dtype=dt).t() if tb else torch.randn(K, N, device=DEV, dtype=dt)
                c = a @ b
                ref = a.double() @ b.double()
                err = ((c.double() - ref).abs().max() / ref.abs().max()).item()
                tflops = 2 * M * N * K / run(a, b) / 1e12
                res.append(f"{'T' if ta else 'N'}{'T' if tb else 'N'} {tflops:5.2f} ({err:.0e})")
        print(f"{name} {label:16s} {M:5d}x{N:5d}x{K:5d} | " + "  ".join(res), flush=True)
