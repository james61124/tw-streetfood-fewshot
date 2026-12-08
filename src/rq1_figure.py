"""RQ1 main figure: test accuracy vs. labeled photos per class (mean +- std over 3 seeds).
    python src/rq1_figure.py
Reads results/rq1_{baseline,resnet50,clip_probe}_k*_s*.json and results/rq1_clip_zs_{name,desc}.json.
Writes figures/rq1/accuracy_vs_k.{png,pdf} and results/rq1_summary.json.
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common.config import results_dir  # noqa: E402

ALL = 81  # "all" = 81 per class (balanced)
SERIES = [("clip_probe", "CLIP linear probe", "#2a78d6", "o"),
          ("resnet50", "ResNet-50 fine-tune", "#eb6834", "s"),
          ("baseline", "ResNet-18 from scratch", "#1baf7a", "^")]
INK, MUTED = "#1d1d1b", "#6b6b66"


def kval(k):
    return ALL if str(k) == "all" else int(k)


def main():
    acc = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(str(results_dir() / "rq1_*_k*_s*.json")):
        r = json.load(open(f))
        acc[r["method"]][kval(r["k"])].append(r["acc"])
    zs = {n: json.load(open(results_dir() / f"rq1_clip_zs_{n}.json"))["acc"] for n in ("name", "desc")}

    summary = {"zero_shot": zs}
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for name, lab, c, mk in SERIES:
        ks = sorted(acc[name])
        m = np.array([np.mean(acc[name][k]) for k in ks])
        s = np.array([np.std(acc[name][k], ddof=1) for k in ks])
        summary[name] = {str(k): {"mean": float(a), "std": float(b), "n": len(acc[name][k])} for k, a, b in zip(ks, m, s)}
        ax.fill_between(ks, m - s, m + s, color=c, alpha=0.15, lw=0)
        ax.plot(ks, m, "-", c=c, lw=2, marker=mk, ms=6, mec="white", mew=1.2, label=lab)
        ax.annotate(f"{m[-1]:.3f}", (ks[-1], m[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    for n, lab, ls in (("desc", "CLIP zero-shot, name + description", "--"), ("name", "CLIP zero-shot, name only", ":")):
        ax.axhline(zs[n], c=MUTED, ls=ls, lw=1.3, label=f"{lab} ({zs[n]:.3f})")
    ax.axhline(0.1, c="#bbb", lw=0.8)
    ax.text(1.05, 0.115, "chance", fontsize=7, color=MUTED)
    ticks = [1, 2, 3, 5, 10, 20, 50, ALL]
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(t) if t != ALL else "81\n(all)" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.9, 120)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Labeled training photos per class ($k$, log scale)")
    ax.set_ylabel("Test accuracy (500 images)")
    ax.grid(axis="y", c="#e6e6e3", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#999")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    out = ROOT / "figures" / "rq1"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"accuracy_vs_k.{ext}", dpi=200)
    (results_dir() / "rq1_summary.json").write_text(json.dumps(summary, indent=2))
    print("-> figures/rq1/accuracy_vs_k.{png,pdf}, results/rq1_summary.json")


if __name__ == "__main__":
    main()
