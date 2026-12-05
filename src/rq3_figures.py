"""Compact report figures for RQ3 (run after gradcam.py and masking.py eval).

    python src/rq3_figures.py   -> figures/rq3/gradcam_examples.{png,pdf}
Two Grad-CAM examples per look-alike-pair error type plus stinky tofu (the class with most off-pair errors),
picked deterministically (first by path) from outputs/rq3/gradcam_index.csv.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import class_names  # noqa: E402

SHORT = {"jipai": "cutlet", "yansuji": "popcorn chk", "diguaqiu": "sw. potato ball", "zhimaqiu": "sesame ball",
         "bawan": "ba-wan", "wagui": "wa-gui", "luroufan": "pork rice", "jiroufan": "turkey rice",
         "oajian": "oyster omelette", "choudoufu": "stinky tofu"}
WANT = [("jipai", "yansuji"), ("yansuji", "jipai"), ("bawan", "wagui"), ("wagui", "bawan"),
        ("bawan", "oajian"), ("choudoufu", "yansuji"), ("choudoufu", "jipai"), ("choudoufu", "oajian")]

names = class_names()
idx = sorted(csv.DictReader(open(ROOT / "outputs/rq3/gradcam_index.csv", encoding="utf-8")), key=lambda r: r["path"])
pick = []
for t, p in WANT:
    hit = [r for r in idx if names[int(r["label"])] == t and names[int(r["pred"])] == p]
    if hit:
        pick.append(hit[0])
fig, axes = plt.subplots(2, 4, figsize=(8, 4.5))
for ax, r in zip(axes.flat, pick):
    im = Image.open(ROOT / r["overlay"])
    w, h = im.size
    ax.imshow(im.crop((w - h, 0, w, h)))  # right half = overlay
    ax.set_title(f"{SHORT[names[int(r['label'])]]} → {SHORT[names[int(r['pred'])]]}", fontsize=8)
    ax.axis("off")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "figures/rq3" / f"gradcam_examples.{ext}", dpi=200)
print(len(pick), "examples -> figures/rq3/gradcam_examples.png")
