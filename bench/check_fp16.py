"""Accuracy and speed of the pure-fp16 linear layer (python/fp16_gemm.py) against float64 and PyTorch.

    ROCBLAS_TENSILE_LIBPATH=$PWD/library python bench/check_fp16.py
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import fp16_gemm  # noqa: E402


def rel(a, b):
    return ((a.double() - b).norm() / b.norm()).item()


torch.manual_seed(0)
print("relative error vs float64 of output and gradients (fp16 accumulation):")
for B, T, i, o in [(32, 256, 256, 768), (32, 256, 1024, 256), (32, 256, 256, 4096)]:
    x = torch.randn(B, T, i, device="cuda", requires_grad=True)
    w = (torch.randn(o, i, device="cuda") * 0.02).requires_grad_()
    b = torch.zeros(o, device="cuda").uniform_(-0.1, 0.1).requires_grad_()
    gy = torch.randn(B, T, o, device="cuda")
    ref = F.linear(x.double(), w.double(), b.double())
    ref_g = torch.autograd.grad(ref, (x, w, b), gy.double())
    with torch.autocast("cuda", dtype=torch.float16):
        y = fp16_gemm.HLinearFn.apply(x, w, b)
    g = torch.autograd.grad(y, (x, w, b), gy)
    print(f"  x {B}x{T}x{i} -> {o}: y {rel(y, ref):.1e}, grad x {rel(g[0], ref_g[0]):.1e}, "
          f"grad W {rel(g[1], ref_g[1]):.1e}, grad b {rel(g[2], ref_g[2]):.1e}")

print("GEMM TFLOPS, fp16 inputs: PyTorch (fp32 accumulation) vs hgemm (fp16 accumulation):")
for M, N, K in [(4096, 4096, 4096), (16384, 1536, 384)]:
    a = torch.randn(M, K, device="cuda").half()
    b = torch.randn(K, N, device="cuda").half()
    res = []
    for f in (lambda: a @ b, lambda: fp16_gemm.hgemm(a, b)):
        f()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(10):
            f()
        torch.cuda.synchronize()
        res.append(2 * M * N * K * 10 / (time.time() - t) / 1e12)
    print(f"  {M}x{N}x{K}: torch {res[0]:.2f}, hgemm {res[1]:.2f}")
