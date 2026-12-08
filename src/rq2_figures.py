"""Report / poster figures for RQ2, built only from saved outputs (no model is run).

    python src/rq2_figures.py

Reads results/rq2_*.json, results/rq2_tune_*.json, outputs/rq2/scores_*.csv and splits/manifest.csv.
Writes figures/rq2/paper/*.png (300 dpi) and *.pdf:
    fig_protocol       data and threshold protocol (val + unknown_A -> freeze -> test + unknown_B)
    fig_roc_final      ROC of the six scores, known test vs unknown_B
    fig_unknown_accept share of each unknown class accepted at the frozen threshold, per score
    fig_energy_hist    Energy score, known test vs unknown_B, with the frozen threshold
    fig_failures       unknown foods accepted with high confidence, next to a real chicken cutlet
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common.config import classes, data_root, results_dir  # noqa: E402

OUT = ROOT / "figures" / "rq2" / "paper"
SCORES = ["msp", "energy", "clipmax", "mcm", "knn_resnet", "knn_clip"]
LABEL = {"msp": "MSP", "energy": "Energy", "clipmax": "CLIP max", "mcm": "MCM",
         "knn_resnet": "KNN (ResNet)", "knn_clip": "KNN (CLIP)"}
# categorical slots 1-6 of the reference palette, fixed order (validated, adjacent pairs)
COLOR = dict(zip(SCORES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
KNOWN_C, UNK_C = "#257de0", "#f47230"
CLASS_C = ("#6a4ce2", "#00b894")  # two unknown classes in one panel (validated pair)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def cls_name(key: str) -> str:
    cfg = classes()
    for role in ("known", "unknown_A", "unknown_B"):
        if key in (cfg.get(role) or {}):
            en = cfg[role][key]["en"]
            return {"tempura fish cake (tianbula)": "tianbula (fish cake)",
                    "Taiwanese fried chicken cutlet": "chicken cutlet",
                    "taro balls (fried)": "fried taro balls",
                    "ba-wan meatball dumpling": "ba-wan"}.get(en, en)
    return key


def load_json(name: str) -> dict:
    return json.loads((results_dir() / f"{name}.json").read_text(encoding="utf-8"))


def load_scores(name: str) -> list[dict]:
    rows = list(csv.DictReader(open(ROOT / "outputs" / "rq2" / name, encoding="utf-8")))
    for r in rows:
        for k in SCORES:
            r[k] = float(r[k])
    return rows


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"  {name}")


def roc_points(known: np.ndarray, unknown: np.ndarray):
    scores = np.concatenate([known, unknown])
    labels = np.concatenate([np.ones(len(known)), np.zeros(len(unknown))])
    labels = labels[np.argsort(-scores, kind="mergesort")]
    tpr = np.concatenate([[0.0], np.cumsum(labels) / labels.sum()])
    fpr = np.concatenate([[0.0], np.cumsum(1 - labels) / (len(labels) - labels.sum())])
    return fpr, tpr


def fig_roc(rows, final):
    known = [r for r in rows if r["split"] == "test"]
    unk = [r for r in rows if r["split"] == "unknown_B"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=0)
    ax.axhline(0.95, color=TEXT2, lw=0.8, ls=":", zorder=0)
    ax.text(0.015, 0.94, "95% of known accepted", ha="left", va="top", fontsize=8, color=TEXT2)
    for k in sorted(SCORES, key=lambda s: -final[s]["auroc"]):
        fpr, tpr = roc_points(np.array([r[k] for r in known]), np.array([r[k] for r in unk]))
        ax.plot(fpr, tpr, lw=2, color=COLOR[k], ls=(0, (4, 2)) if k.startswith("knn") else "-",
                label=f"{LABEL[k]}  {final[k]['auroc']:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Unknown foods accepted (FPR)")
    ax.set_ylabel("Known foods accepted (TPR)")
    ax.set_title("Known test vs unknown_B")
    ax.legend(title="Score  AUROC", title_fontsize=9, fontsize=9, loc="lower right", handlelength=2.6)
    save(fig, "fig_roc_final")


def fig_unknown_accept(final, tune):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    order = SCORES[::-1]
    y = np.arange(len(order))
    for ax, (title, pair, split) in zip(axes, [
            ("unknown_B (final test)", ("zhuxuegao", "tianbula"), "final"),
            ("unknown_A (tuning)", ("zhupai", "yutouqiu"), "tune")]):
        h = 0.38
        for j, (cls, col) in enumerate(zip(pair, CLASS_C)):
            vals = []
            for k in order:
                if split == "final":
                    vals.append(final[k]["unknown_accepted_per_class"][cls]["accepted"])
                else:
                    vals.append(tune[k][cls])
            vals = np.array(vals) * 100
            pos = y + (h / 2 + 0.02) * (1 if j == 0 else -1)
            ax.barh(pos, vals, height=h, color=col, label=cls_name(cls))
            for p, v in zip(pos, vals):
                ax.text(v + 1.5, p, f"{v:.0f}%", va="center", fontsize=7.5, color=TEXT)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, pad=24)
        ax.set_xlabel("Unknown images accepted (%)")
        ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.2,
                  borderaxespad=0.2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL[k] for k in order])
    fig.suptitle("Unknown foods wrongly accepted at the frozen threshold (lower is better)",
                 fontsize=10.5, y=1.03)
    fig.tight_layout()
    save(fig, "fig_unknown_accept")


def tune_per_class(rows) -> dict:
    """{score: {class: accepted share}} on the tuning set at the 95% known-val threshold."""
    known = {k: np.array([r[k] for r in rows if r["split"] == "val"]) for k in SCORES}
    out = {}
    for k in SCORES:
        thr = float(load_json(f"rq2_tune_{k}")["threshold_95_known"])
        out[k] = {}
        for cls in ("zhupai", "yutouqiu"):
            v = np.array([r[k] for r in rows if r["split"] == "unknown_A" and r["label"] == cls])
            out[k][cls] = float((v >= thr).mean())
        assert abs((known[k] >= thr).mean() - 0.95) < 0.011
    return out


def fig_energy_hist(rows, final):
    k = "energy"
    known = np.array([r[k] for r in rows if r["split"] == "test"])
    unk = np.array([r[k] for r in rows if r["split"] == "unknown_B"])
    thr = final[k]["threshold_frozen"]
    bins = np.linspace(min(known.min(), unk.min()), max(known.max(), unk.max()), 30)
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.hist(known, bins=bins, density=True, color=KNOWN_C, alpha=0.75, label=f"known test (n={len(known)})",
            edgecolor="white", linewidth=0.6)
    ax.hist(unk, bins=bins, density=True, color=UNK_C, alpha=0.75, label=f"unknown_B (n={len(unk)})",
            edgecolor="white", linewidth=0.6)
    top = ax.get_ylim()[1] * 1.28
    ax.set_ylim(0, top)
    ax.axvline(thr, color=TEXT, lw=1.2, ls="--")
    ax.text(thr, top * 0.985, "frozen threshold ", ha="right", va="top", fontsize=8, color=TEXT)
    ax.text(thr, top * 0.90, "← rejected ", ha="right", va="top", fontsize=8, color=TEXT2)
    ax.text(thr, top * 0.90, " accepted →", ha="left", va="top", fontsize=8, color=TEXT2)
    ax.set_xlabel("Energy score (higher = more like a known food)")
    ax.set_ylabel("Density")
    ax.set_yticks([])
    ax.set_title(f"Energy: {final[k]['unknown_accepted']:.0%} of unknown_B still accepted")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "fig_energy_hist")


def fig_failures(test_rows, tune_rows):
    """A real chicken cutlet next to unknown foods the model calls known with high MSP."""
    root = data_root()
    thr_final = load_json("rq2_msp")["threshold_frozen"]
    thr_tune = load_json("rq2_tune_msp")["threshold_95_known"]

    def top(rows, cls, n, pred=None):
        pool = [r for r in rows if r["label"] == cls and (pred is None or r["pred"] == pred)]
        return sorted(pool, key=lambda r: -r["msp"])[:n]

    manifest = list(csv.DictReader(open(ROOT / "splits" / "manifest.csv", encoding="utf-8")))
    cutlet = "clean/jipai/jipai_8536ec3936f47702.jpg"  # hand-picked: cutlet in a paper bag, no overlay text
    assert any(r["path"] == cutlet and r["split"] == "train" for r in manifest)
    panels = [{"path": cutlet, "title": "KNOWN: chicken cutlet\n(training image)\n ", "known": True}]
    picks = [(r, thr_tune) for r in top(tune_rows, "zhupai", 1, "jipai")] \
        + [(r, thr_final) for r in top(test_rows, "zhuxuegao", 2, "jipai")] \
        + [(r, thr_tune) for r in top(tune_rows, "yutouqiu", 1, "diguaqiu")] \
        + [(r, thr_final) for r in top(test_rows, "tianbula", 1)]
    for r, t in picks:
        assert r["msp"] >= t, f"{r['path']} is below the MSP threshold"
        panels.append({"path": r["path"],
                       "title": f"{cls_name(r['label'])}\n→ {cls_name(r['pred'])}\nMSP {r['msp']:.2f}",
                       "known": False})
    fig, axes = plt.subplots(1, len(panels), figsize=(2.05 * len(panels), 2.75))
    for ax, p in zip(axes, panels):
        with Image.open(root / p["path"]) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((400, 400))
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(KNOWN_C if p["known"] else UNK_C)
            sp.set_linewidth(3 if p["known"] else 2)
        ax.set_title(p["title"], fontsize=8, fontweight="normal", color=TEXT)
    fig.suptitle("Unknown foods (orange) accepted as known with high confidence, all above the frozen MSP threshold",
                 fontsize=10, y=1.06)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_failures")


def box(ax, xy, w, h, text, fc, ec, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color=TEXT,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, a, b, text=None):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.2))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.025, text, ha="center", fontsize=7.5, color=TEXT2)


def fig_protocol():
    man = list(csv.DictReader(open(ROOT / "splits" / "manifest.csv", encoding="utf-8")))

    def n(split, label=None):
        return sum(1 for r in man if r["split"] == split and (label is None or r["label"] == label))

    kfew = sum(1 for _ in csv.DictReader(open(ROOT / "splits" / "fewshot_kall_s0.csv", encoding="utf-8")))
    known_fc, unk_fc, step_fc = "#e9f2fc", "#fdeee6", "#f4f4f4"
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.08, 1)
    ax.axis("off")

    box(ax, (0.01, 0.70), 0.22, 0.22, f"10 known foods\ntrain {kfew} → handoff\nResNet-50 (fixed)", known_fc, KNOWN_C)
    box(ax, (0.01, 0.40), 0.22, 0.20, f"known val\n{n('val')} images", known_fc, KNOWN_C)
    box(ax, (0.01, 0.10), 0.22, 0.20,
        f"unknown_A\nfried pork chop {n('unknown_A', 'zhupai')}\nfried taro balls {n('unknown_A', 'yutouqiu')}",
        unk_fc, UNK_C)

    box(ax, (0.31, 0.18), 0.28, 0.58,
        "Tuning set\nscore every image:\nMSP, Energy, CLIP max,\nMCM, KNN (ResNet / CLIP)\n\npick threshold so 95%\nof known val is accepted\n(and k for KNN)",
        step_fc, TEXT2)
    arrow(ax, (0.23, 0.50), (0.31, 0.50))
    arrow(ax, (0.23, 0.20), (0.31, 0.30))
    arrow(ax, (0.23, 0.80), (0.31, 0.68))

    box(ax, (0.635, 0.38), 0.10, 0.16, "freeze", "#ffffff", TEXT, bold=True)
    arrow(ax, (0.59, 0.46), (0.635, 0.46))

    box(ax, (0.80, 0.66), 0.19, 0.20, f"known test\n{n('test')} images", known_fc, KNOWN_C)
    box(ax, (0.80, 0.30), 0.19, 0.30,
        f"unknown_B\npig blood cake {n('unknown_B', 'zhuxuegao')}\ntianbula {n('unknown_B', 'tianbula')}",
        unk_fc, UNK_C)
    box(ax, (0.80, 0.02), 0.19, 0.18, "AUROC, FPR@95%TPR,\nshare accepted", step_fc, TEXT2, fs=8)
    arrow(ax, (0.735, 0.46), (0.80, 0.46))
    ax.text(0.6855, 0.33, "evaluate\nonce", ha="center", va="top", fontsize=7.5, color=TEXT2)
    arrow(ax, (0.895, 0.30), (0.895, 0.20))
    ax.text(0.40, -0.06, "unknown_A and unknown_B share no class; test and unknown_B are never used for any choice",
            ha="center", fontsize=7.5, color=TEXT2)
    save(fig, "fig_protocol")


def main():
    final = {k: load_json(f"rq2_{k}") for k in SCORES}
    test_rows = load_scores("scores_test_unkB.csv")
    tune_rows = load_scores("scores_val_unkA.csv")
    tune = tune_per_class(tune_rows)
    print(f"writing to {OUT}")
    fig_protocol()
    fig_roc(test_rows, final)
    fig_unknown_accept(final, tune)
    fig_energy_hist(test_rows, final)
    fig_failures(test_rows, tune_rows)


if __name__ == "__main__":
    main()
