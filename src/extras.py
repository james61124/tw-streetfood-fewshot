"""Follow-up analyses promised on the poster; none of them retrain a model.

    .venv/bin/python src/extras.py pairs    # per-pair accuracy vs k from the RQ1 result files
    .venv/bin/python src/extras.py mcm      # MCM with CLIP's own temperature (T = 0.01)
    .venv/bin/python src/extras.py ci       # bootstrap 95% CIs for the RQ2 AUROCs (incl. MCM T=0.01)

pairs: a pair's accuracy is the mean test accuracy of its two classes (50 test images each), averaged over the
       three seeds. Writes results/extra_pairs.json and figures/extra/pairs_vs_k.{png,pdf}.
mcm:   T = 0.01 is fixed a priori (CLIP's learned logit scale is 100), not tuned on set B. The threshold is fit on
       known val (95% accepted) exactly as in src/ood.py and applied once to known test vs unknown set B.
       Writes results/extra_mcm_t001.json.
ci:    1,000 bootstrap resamples of known and unknown images separately. Writes results/extra_rq2_ci.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import class_names, split_table  # noqa: E402
from common.config import classes  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "figures" / "extra"
PAIRS = {"Cutlet / popcorn chk.": ("jipai", "yansuji"), "Sweet potato / sesame": ("diguaqiu", "zhimaqiu"),
         "Ba-wan / wa-gui": ("bawan", "wagui"), "Two rice dishes": ("luroufan", "jiroufan")}
UNPAIRED = ("oajian", "choudoufu")
KS = {"clip_probe": ["1", "2", "3", "5", "10", "20", "50", "all"], "resnet50": ["5", "10", "20", "50", "all"],
      "baseline": ["5", "10", "20", "50", "all"]}
T_CLIP = 0.01


def per_class(method, k):
    runs = [json.loads((RES / f"rq1_{method}_k{k}_s{s}.json").read_text())["per_class_acc"] for s in range(3)]
    return {c: float(np.mean([r[c] for r in runs])) for c in runs[0]}


def pairs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = {}
    for m, ks in KS.items():
        out[m] = {}
        for k in ks:
            pc = per_class(m, k)
            row = {name: (pc[a] + pc[b]) / 2 for name, (a, b) in PAIRS.items()}
            row["Unpaired (2 dishes)"] = float(np.mean([pc[c] for c in UNPAIRED]))
            out[m][k] = row
    (RES / "extra_pairs.json").write_text(json.dumps(
        {"exp": "extra_pairs", "note": "Mean test accuracy of the two classes in each designed pair, mean of 3 seeds.",
         "by_method": out}, indent=2))

    colors = ["#2f5fd0", "#c0663b", "#2f8f5b", "#8a4fbf", "#777777"]
    titles = {"clip_probe": "CLIP linear probe", "resnet50": "ResNet-50 fine-tune"}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.5), sharey=True)
    for ax, m in zip(axes, titles):
        ks = KS[m]
        x = [81 if k == "all" else int(k) for k in ks]
        for (name, col) in zip(list(out[m][ks[0]]), colors):
            ax.plot(x, [out[m][k][name] for k in ks], "o-" if "Unpaired" not in name else "s--", c=col, ms=3.5,
                    lw=1.6, label=name)
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in x])
        ax.minorticks_off()
        ax.set_title(titles[m], fontsize=7.5)
        ax.set_xlabel("Photos per class", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test accuracy", fontsize=7)
    axes[0].set_ylim(0.3, 1.0)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=5.8, frameon=False, loc="lower center", ncol=3, columnspacing=0.8, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"pairs_vs_k.{ext}", dpi=200)
    for m in titles:
        print(m, {k: {n[:12]: round(v, 3) for n, v in r.items()} for k, r in out[m].items()})


def auroc(known, unknown):
    diff = known[:, None] - unknown[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def softmax_max(sims, t):
    z = sims / t
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).max(axis=1)


def mcm():
    from common import encode_images, encode_texts
    prompt = "A photo of {en}, a Taiwanese street food."
    text = encode_texts([prompt.format(en=c["en"]) for c in classes()["known"].values()])
    names = class_names()
    sims = {}
    for split in ("val", "unknown_A", "test", "unknown_B"):
        paths, _ = split_table(split)
        sims[split] = (encode_images(paths) @ text.T, paths)
    out = {"exp": "extra_mcm_t001", "T": T_CLIP,
           "note": "T fixed a priori to CLIP's logit scale (1/100); threshold = 5% quantile of known val scores."}
    for t in (1.0, T_CLIP):
        val = softmax_max(sims["val"][0], t)
        thr = float(np.quantile(val, 0.05))
        a = softmax_max(sims["unknown_A"][0], t)
        te = softmax_max(sims["test"][0], t)
        b = softmax_max(sims["unknown_B"][0], t)
        truth = np.array([names.index(Path(p).parts[1]) for p in sims["test"][1]])
        pred = sims["test"][0].argmax(1)
        acc = (te >= thr) & (pred == truth)
        out[f"T={t:g}"] = {"auroc_val_vs_A": auroc(val, a), "fpr95_val_vs_A": float((a >= thr).mean()),
                           "auroc_test_vs_B": auroc(te, b),
                           "fpr95_test_vs_B": float((b >= np.quantile(te, 0.05)).mean()),
                           "threshold": thr, "unknown_B_accepted": float((b >= thr).mean()),
                           "known_acc_at_threshold": float(acc.mean()), "closed_set_acc": float((pred == truth).mean())}
        print(f"T={t:g}", {k: round(v, 3) for k, v in out[f"T={t:g}"].items()})
    (RES / "extra_mcm_t001.json").write_text(json.dumps(out, indent=2))


def ci(n_boot=1000):
    rows = list(csv.DictReader(open(ROOT / "outputs/rq2/scores_test_unkB.csv", encoding="utf-8")))
    known = [r for r in rows if r["split"] == "test"]
    unk = [r for r in rows if r["split"] != "test"]
    rng = np.random.default_rng(0)
    out = {}
    cols = ["msp", "energy", "clipmax", "mcm", "knn_resnet", "knn_clip"]
    data = {c: (np.array([float(r[c]) for r in known]), np.array([float(r[c]) for r in unk])) for c in cols}
    # MCM with T = 0.01, recomputed from CLIP features
    from common import encode_images, encode_texts
    prompt = "A photo of {en}, a Taiwanese street food."
    text = encode_texts([prompt.format(en=c["en"]) for c in classes()["known"].values()])
    data["mcm_t001"] = tuple(softmax_max(encode_images([r["path"] for r in g]) @ text.T, T_CLIP) for g in (known, unk))
    for c, (k, u) in data.items():
        boots = [auroc(k[rng.integers(0, len(k), len(k))], u[rng.integers(0, len(u), len(u))]) for _ in range(n_boot)]
        out[c] = {"auroc": auroc(k, u), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]}
        print(f"{c:11s} AUROC {out[c]['auroc']:.3f}  95% CI {out[c]['ci95'][0]:.3f}-{out[c]['ci95'][1]:.3f}")
    (RES / "extra_rq2_ci.json").write_text(json.dumps(
        {"exp": "extra_rq2_ci", "note": f"{n_boot} bootstrap resamples (known and unknown resampled separately), "
         "known test vs unknown set B.", "scores": out}, indent=2))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"pairs": pairs, "mcm": mcm, "ci": ci}.get(cmd, lambda: sys.exit(__doc__))()
