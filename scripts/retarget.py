"""Copy rocBLAS's fallback logic and its navi21 (gfx1030) tuned logic, retargeted to an RDNA1 architecture.

    python retarget.py [--arch gfx1010] LOGIC_DIR OUT_DIR REGEX

LOGIC_DIR is rocBLAS's library/src/blas3/Tensile/Logic/asm_full. REGEX selects navi21 files by name.
Only the architecture fields change; tile sizes and kernel parameters stay as tuned for navi21. Tensile picks
the instructions per target: fp16 with fp32 accumulation uses v_fma_mix_f32 on gfx1010, which has no dot2.
"""
import argparse
import glob
import os
import re
import shutil

ISA = {"gfx1010": "10, 1, 0", "gfx1011": "10, 1, 1", "gfx1012": "10, 1, 2"}
# Tensile selects logic files by this name (Tensile/Common.py architectureMap), and a PCI device id per chip
NAME = {"gfx1010": ("navi10", "0x731F"), "gfx1011": ("navi12", "0x7360"), "gfx1012": ("navi14", "0x7340")}
SPLIT = "\n- AllowNoFreeDims"

ap = argparse.ArgumentParser()
ap.add_argument("--arch", default="gfx1010", choices=sorted(ISA))
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("pattern")
a = ap.parse_args()

os.makedirs(a.dst, exist_ok=True)
fallback = glob.glob(f"{a.src}/hip/*.yaml")
for f in fallback:
    shutil.copy(f, a.dst)
n = 0
for f in sorted(glob.glob(f"{a.src}/navi21/*.yaml")):
    name = os.path.basename(f)
    if not re.search(a.pattern, name):
        continue
    head, sep, rest = open(f).read().partition(SPLIT)
    assert sep, f"unexpected logic file layout: {name}"
    chip, device = NAME[a.arch]
    head = head.replace("- navi21", f"- {chip}").replace("- gfx1030", f"- {a.arch}")
    head = re.sub(r"- \[Device [^\]]*\]", f"- [Device {device}]", head)
    rest = rest.replace("ISA: [10, 3, 0]", f"ISA: [{ISA[a.arch]}]")
    with open(os.path.join(a.dst, name.replace("navi21", chip)), "w") as out:
        out.write(head + SPLIT + rest)
    n += 1
print(f"{n} navi21 logic files retargeted to {a.arch}; {len(fallback)} fallback files")
