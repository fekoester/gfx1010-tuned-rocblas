"""Hero figure for the README. All numbers are copied from the README's results tables (RX 5700, torch 2.15.0+rocm10.2.0).

    python docs/make_hero.py   # -> docs/media/hero.png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Training throughput (tokens/s), GPT on TinyStories, from the README table.
models = ["4.3M params\n(d256, 4L, ctx 256)", "12.3M params\n(d384, 6L, ctx 256)", "27.6M params\n(d512, 8L, ctx 512)"]
stock = np.array([92, 42, 18])
tuned = np.array([156, 64, 27])
fp16 = np.array([182, 85, 35])

# GEMM throughput ranges (TFLOPS), from the README table.
gemm = [  # label, stock (lo, hi), tuned (lo, hi), peak
    ("fp32", (4.7, 6.3), (7.2, 7.9), 7.95),
    ("fp16, fp32 accumulation", (0.03, 4.8), (5.3, 6.6), None),
]

C_STOCK, C_TUNED, C_FP16 = "#9aa0a6", "#d9480f", "#f59f00"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})

x = np.arange(len(models))
w = 0.26
for off, vals, c, lab in [(-w, stock, C_STOCK, "stock rocBLAS, fp32"), (0, tuned, C_TUNED, "tuned + TunableOp, fp32"),
                          (w, fp16, C_FP16, "tuned, pure fp16")]:
    bars = ax1.bar(x + off, vals, w, color=c, label=lab)
    ax1.bar_label(bars, labels=[f"{v}k" for v in vals], fontsize=8, padding=2)
gain = ["+70%", "+52%", "+51%"]  # as stated in the README (from unrounded throughputs)
ax1.set_xticks(x, [f"{m}\ntuned fp32: {g}" for m, g in zip(models, gain)], fontsize=9)
ax1.set_ylabel("training throughput (k tokens/s)")
ax1.set_ylim(0, 215)
ax1.set_title("GPT training on TinyStories, RX 5700")
ax1.legend(frameon=False, fontsize=8, loc="upper right")

y = np.arange(len(gemm))[::-1]
for yi, (lab, s, t, peak) in zip(y, gemm):
    ax2.barh(yi + 0.18, s[1] - s[0], left=s[0], height=0.3, color=C_STOCK)
    ax2.barh(yi - 0.18, t[1] - t[0], left=t[0], height=0.3, color=C_TUNED)
    ax2.text(s[1] + 0.1, yi + 0.18, f"{s[0]:g}-{s[1]:g}", va="center", fontsize=8)
    ax2.text(t[1] + 0.1, yi - 0.18, f"{t[0]:g}-{t[1]:g}", va="center", fontsize=8)
    if peak:
        ax2.plot([peak, peak], [yi - 0.4, yi + 0.4], "k--", lw=1)
        ax2.text(peak, yi + 0.45, "fp32 peak", ha="center", fontsize=7)
ax2.set_yticks(y, [g[0] for g in gemm], fontsize=9)
ax2.set_xlim(0, 9.5)
ax2.set_ylim(-0.6, 1.75)
ax2.set_xlabel("GEMM throughput, transformer shapes (TFLOPS)")
ax2.set_title("GEMM range: stock (grey) vs tuned")
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "media", "hero.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=120)
print(out)
