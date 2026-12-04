"""RQ3 step 1: confusion analysis of the handoff ResNet-50 on the known test set.

    python src/rq3_confusion.py
Reads outputs/resnet50_full/preds.csv (split == test). Writes:
    figures/rq3/confusion_test.{png,pdf}   row-normalised 10x10 confusion matrix (counts in cells)
    results/rq3_confusion.json             per-pair confusion rates + top off-pair confusions
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import class_names  # noqa: E402
from common.config import classes, results_dir  # noqa: E402

SHORT = {"jipai": "chicken cutlet", "yansuji": "popcorn chicken", "diguaqiu": "sweet potato ball",
         "zhimaqiu": "sesame ball", "bawan": "ba-wan", "wagui": "wa-gui", "luroufan": "braised pork rice",
         "jiroufan": "turkey rice", "oajian": "oyster omelette", "choudoufu": "stinky tofu"}


def main():
    names = class_names()
    n = len(names)
    rows = [r for r in csv.DictReader(open(ROOT / "outputs/resnet50_full/preds.csv", encoding="utf-8"))
            if r["split"] == "test"]
    cm = np.zeros((n, n), dtype=int)
    for r in rows:
        cm[int(r["label"]), int(r["pred"])] += 1
    acc = np.trace(cm) / cm.sum()
    rate = cm / cm.sum(1, keepdims=True)

    known = classes()["known"]
    pairs, seen = [], set()
    for a in names:
        b = known[a].get("confusable_with")
        if b and (b, a) not in seen:
            seen.add((a, b))
            i, j = names.index(a), names.index(b)
            pairs.append({"pair": f"{a}-{b}", "a_to_b": int(cm[i, j]), "b_to_a": int(cm[j, i]),
                          "a_to_b_rate": float(rate[i, j]), "b_to_a_rate": float(rate[j, i]),
                          "pair_errors": int(cm[i, j] + cm[j, i])})
    in_pair = {(names.index(p["pair"].split("-")[0]), names.index(p["pair"].split("-")[1])) for p in pairs}
    in_pair |= {(j, i) for i, j in in_pair}
    errors = int(cm.sum() - np.trace(cm))
    pair_err = sum(p["pair_errors"] for p in pairs)
    off = sorted(((int(cm[i, j]), names[i], names[j]) for i in range(n) for j in range(n)
                  if i != j and (i, j) not in in_pair and cm[i, j] > 0), reverse=True)

    res = {"exp": "rq3_confusion", "model": "resnet50_full (k=all, seed 0)", "split": "test",
           "n": int(cm.sum()), "acc": float(acc), "errors": errors,
           "errors_within_pairs": pair_err, "share_errors_within_pairs": pair_err / errors,
           "pairs": pairs,
           "top_off_pair": [{"true": t, "pred": p, "count": c} for c, t, p in off[:8]],
           "per_class_acc": {c: float(rate[i, i]) for i, c in enumerate(names)},
           "confusion_matrix": cm.tolist(), "labels": names}
    results_dir().mkdir(exist_ok=True)
    (results_dir() / "rq3_confusion.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if rate[i, j] > 0.5 else "#1d1d1b")
    for i, j in in_pair:  # outline the look-alike pair cells
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="#c0392b", lw=1.4))
    lab = [SHORT[c] for c in names]
    ax.set_xticks(range(n), lab, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n), lab, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"ResNet-50 on known test (acc {acc:.3f}); red = look-alike pair", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised rate")
    fig.tight_layout()
    out = ROOT / "figures" / "rq3"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"confusion_test.{ext}", dpi=200)

    print(f"test acc {acc:.3f}, {errors} errors, {pair_err} ({pair_err / errors:.0%}) within look-alike pairs")
    for p in pairs:
        print(f"  {p['pair']:20s} {p['a_to_b']:2d} / {p['b_to_a']:2d}")
    print("top off-pair:", ", ".join(f"{t}->{p} {c}" for c, t, p in off[:6]))


if __name__ == "__main__":
    main()
