"""GPT training throughput (tokens/s) and optionally the loss curve.

    python bench/train_speed.py tokens.npy --cfg 384,6,6,256,64 --precision fp32
    python bench/train_speed.py tokens.npy --cfg 384,6,6,256,64 --precision fp16-hh   # pure-fp16 linear layers

--cfg is d,layers,heads,context,batch. Precisions: fp32; fp16 (autocast, PyTorch's fp16 GEMMs with fp32
accumulation); fp16-hh (autocast + python/fp16_gemm.py: rocblas_hgemm, fp16 accumulation). Combine with
ROCBLAS_TENSILE_LIBPATH and TunableOp (see the README) to compare against stock rocBLAS.
tokens.npy: a 1-D array of token ids, e.g. from bench/tokenize_tinystories.py.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, n_params  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("tokens")
ap.add_argument("--cfg", default="384,6,6,256,64")
ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "fp16-hh"])
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--vocab", type=int, default=4096)
ap.add_argument("--curve", action="store_true", help="also print the loss of every step")
a = ap.parse_args()

DEV = "cuda"
d, L, h, T, B = map(int, a.cfg.split(","))
amp = a.precision != "fp32"
data = torch.from_numpy(np.load(a.tokens).astype(np.int64)).to(DEV)

if a.precision == "fp16-hh":
    import fp16_gemm
    fp16_gemm.enable()

torch.manual_seed(0)
model = GPT(a.vocab, d, L, h, T).to(DEV)
params = list(model.parameters())
opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.1, fused=True)
scaler = torch.amp.GradScaler("cuda", enabled=amp)
ar = torch.arange(T + 1, device=DEV)
gen = torch.Generator(device=DEV).manual_seed(0)


def step():
    ix = torch.randint(0, len(data) - T - 1, (B, 1), device=DEV, generator=gen)
    chunk = data[ix + ar]
    x, y = chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        loss = model(x, y)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
    scaler.step(opt)
    scaler.update()
    return loss


for _ in range(5):  # warm-up (and TunableOp tuning, if enabled)
    step()
torch.cuda.synchronize()
losses, t0 = [], time.time()
for _ in range(a.steps):
    loss = step()
    if a.curve:
        losses.append(round(loss.item(), 4))
torch.cuda.synchronize()
dt = time.time() - t0
tok_s = a.steps * B * T / dt
flops_tok = 6 * n_params(model) + 6 * a.vocab * d + 12 * L * T * d
out = dict(cfg=a.cfg, precision=a.precision, rocblas_lib=os.environ.get("ROCBLAS_TENSILE_LIBPATH", "stock"),
           tunableop=os.environ.get("PYTORCH_TUNABLEOP_ENABLED", "0"),
           params_M=round(n_params(model, False) / 1e6, 2), tok_per_s=round(tok_s), Mtok_per_h=round(tok_s * 3.6e-3, 1),
           tflops=round(tok_s * flops_tok / 1e12, 2), peak_mem_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
           last_loss=round(float(loss), 3), finite=math.isfinite(float(loss)))
if a.curve:
    out["loss_curve"] = losses
print(json.dumps(out))
