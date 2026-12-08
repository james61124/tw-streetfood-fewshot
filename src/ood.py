"""RQ2 open-set rejection scores.

    python src/ood.py                                   # tuning: known val vs unknown_A -> results/rq2_tune_*.json
    python src/ood.py --final                           # once: known test vs unknown_B  -> results/rq2_*.json
    python src/ood.py --final --scores knn_resnet,knn_clip   # final for some scores only

Tuning fits, for each score, the threshold that accepts 95% of known val (and k for the KNN scores).
--final reads those frozen values from results/rq2_tune_*.json and applies them unchanged to
test + unknown_B. It refuses to run when unknown_B is empty or when a requested rq2_<score>.json
already exists (use --force to redo).

Planned scores (PLAN.md), higher = more like a known class:
    MSP = max softmax. Energy = logsumexp(logits).
    CLIP max = max cosine to the 10 known class prompts. MCM = max softmax(cosine / T), T = 1.
Added after the first final run (chosen on the tuning set only; Sun et al. 2022 deep KNN):
    knn_resnet = cosine similarity to the k-th nearest training image, handoff ResNet-50 avgpool features
    knn_clip   = the same with CLIP ViT-B/32 image features
    Reference set = the handoff model's training images (fewshot_kall_s0, 81 per class).
Known-class accuracy at the threshold counts rejected known images as wrong. It uses the handoff
ResNet-50 prediction for MSP / Energy / both KNN scores and CLIP zero-shot for CLIP max / MCM.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import class_names, encode_images, encode_texts, get_device, load_resnet, split_table  # noqa: E402
from common.config import classes, data_root, results_dir  # noqa: E402
from common.data import eval_transform  # noqa: E402
from PIL import Image  # noqa: E402

TUNE_NOTE = ("Tuning set only: threshold fit so 95% of known val is accepted. "
             "AUROC and FPR@95%TPR compare known val with unknown_A. "
             "test and unknown_B were not evaluated.")
FINAL_NOTE = ("Final evaluation: thresholds frozen from rq2_tune_* (95% of known val accepted) "
              "and applied unchanged to known test vs unknown_B. FPR@95%TPR uses the 95% point of "
              "known test itself. Rejected known images count as wrong in known_acc_at_threshold.")
KNN_NOTE = ("Added after the first final run of the four planned scores. k and the threshold were "
            "chosen on known val + unknown_A only; test + unknown_B were scored once with them frozen.")
T_GRID = (0.5, 1.0, 2.0, 5.0, 10.0)
K_GRID = (1, 5, 10, 20, 50)
BASE_SCORES = ("msp", "energy", "clipmax", "mcm")
KNN_SCORES = ("knn_resnet", "knn_clip")
SCORES = BASE_SCORES + KNN_SCORES
CLASSIFIER = {"msp": "pred_resnet", "energy": "pred_resnet", "clipmax": "pred_clip", "mcm": "pred_clip",
              "knn_resnet": "pred_resnet", "knn_clip": "pred_resnet"}
PROMPT = "A photo of {en}, a Taiwanese street food."
HANDOFF = ROOT / "outputs" / "resnet50_full"
REF_SPLIT = ("train", "all", 0)  # what the handoff model was trained on


def msp_energy(logits: torch.Tensor):
    msp = torch.softmax(logits, dim=1).max(dim=1).values
    energy = torch.logsumexp(logits, dim=1)
    return msp, energy


def auroc(known: np.ndarray, unknown: np.ndarray) -> float:
    """P(score_known > score_unknown), ties count as 0.5. Higher score = known."""
    diff = known[:, None] - unknown[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def threshold_95(known: np.ndarray) -> float:
    return float(np.quantile(known, 0.05))


def roc_points(known: np.ndarray, unknown: np.ndarray):
    scores = np.concatenate([known, unknown])
    labels = np.concatenate([np.ones(len(known)), np.zeros(len(unknown))])
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    tps = np.cumsum(labels)
    fps = np.cumsum(1 - labels)
    tpr = np.concatenate([[0.0], tps / labels.sum()])
    fpr = np.concatenate([[0.0], fps / (len(labels) - labels.sum())])
    return fpr, tpr


def softmax_max(sims: np.ndarray, temperature: float) -> np.ndarray:
    z = sims / temperature
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    prob = exp / exp.sum(axis=1, keepdims=True)
    return prob.max(axis=1)


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def top_sims(feats: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(N, max(K_GRID)) cosine similarities to the nearest reference images, best first."""
    sims = l2norm(feats) @ l2norm(ref).T
    return -np.sort(-sims, axis=1)[:, :max(K_GRID)]


def batched_forward(model, paths: list[str], device, batch_size: int):
    """(logits, avgpool features) for paths, in order."""
    transform = eval_transform()
    root = data_root()
    pooled = []
    hook = model.avgpool.register_forward_hook(lambda m, i, o: pooled.append(o.flatten(1).float().cpu()))
    outs = []
    try:
        for i in range(0, len(paths), batch_size):
            batch = []
            for rel in paths[i:i + batch_size]:
                with Image.open(root / rel) as im:
                    batch.append(transform(im.convert("RGB")))
            xb = torch.stack(batch).to(device)
            with torch.no_grad():
                outs.append(model(xb).float().cpu())
    finally:
        hook.remove()
    return torch.cat(outs, 0), torch.cat(pooled, 0).numpy()


def check_handoff(logits: torch.Tensor, split: str, paths: list[str]):
    """The recomputed logits must match the handoff logits.npy rows for this split."""
    rows = list(csv.DictReader(open(HANDOFF / "preds.csv", encoding="utf-8")))
    idx = [i for i, r in enumerate(rows) if r["split"] == split]
    if [rows[i]["path"] for i in idx] != paths:
        raise SystemExit(f"{split} paths differ from handoff preds.csv")
    ref = np.load(HANDOFF / "logits.npy")[idx]
    gap = np.abs(logits.numpy() - ref).max()
    if gap > 0.05:
        raise SystemExit(f"{split} logits do not match handoff logits.npy (max abs {gap:.3f})")


class Scorer:
    """Handoff ResNet-50, CLIP prompts and the KNN reference features, loaded once."""

    def __init__(self, device):
        self.device = device
        self.model = load_resnet(str(HANDOFF / "model.pt"))
        self.text = encode_texts([PROMPT.format(en=c["en"]) for c in classes()["known"].values()])
        split, k, seed = REF_SPLIT
        ref_paths, _ = split_table(split, k, seed)
        _, self.ref_resnet = batched_forward(self.model, ref_paths, device, batch_size=16)
        self.ref_clip = encode_images(ref_paths)
        self.n_ref = len(ref_paths)

    def score(self, paths: list[str], k: dict[str, int] | None = None) -> dict:
        """All scores plus the ResNet and CLIP zero-shot predictions, rows in the order of paths.
        k: KNN neighbour count per KNN score; None leaves the KNN scores out until k is chosen."""
        logits, feats = batched_forward(self.model, paths, self.device, batch_size=16)
        msp, energy = (x.numpy() for x in msp_energy(logits))
        clip_feats = encode_images(paths)
        sims = clip_feats @ self.text.T
        s = {
            "logits": logits,
            "sims": sims,
            "msp": msp,
            "energy": energy,
            "clipmax": sims.max(axis=1),
            "mcm": softmax_max(sims, 1.0),
            "pred_resnet": logits.argmax(1).numpy(),
            "pred_clip": sims.argmax(1),
            "top_knn_resnet": top_sims(feats, self.ref_resnet),
            "top_knn_clip": top_sims(clip_feats, self.ref_clip),
        }
        for name, kk in (k or {}).items():
            s[name] = s[f"top_{name}"][:, kk - 1]
        return s


def pred_counts(labels: list[str], pred: np.ndarray, names: list[str]) -> dict:
    out = {}
    for lab in dict.fromkeys(labels):
        p = pred[np.array([x == lab for x in labels])]
        out[lab] = {names[i]: int((p == i).sum()) for i in range(len(names)) if (p == i).any()}
    return out


def score_rows(split: str, paths: list[str], labels: list[str], s: dict, names: list[str]) -> list[dict]:
    return [{
        "split": split,
        "label": labels[i],
        "path": path,
        "pred": names[int(s["pred_resnet"][i])],
        "pred_clip": names[int(s["pred_clip"][i])],
        **{k: float(s[k][i]) for k in SCORES if k in s},
    } for i, path in enumerate(paths)]


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tune_metrics(known: np.ndarray, unknown: np.ndarray) -> dict:
    thr = threshold_95(known)
    return {
        "n_known_val": int(len(known)),
        "n_unknown_A": int(len(unknown)),
        "auroc": auroc(known, unknown),
        "fpr_at_95_tpr": float((unknown >= thr).mean()),
        "threshold_95_known": thr,
        "known_mean": float(known.mean()),
        "unknown_mean": float(unknown.mean()),
    }


def final_metrics(known: np.ndarray, unknown: np.ndarray, thr: float,
                  pred: np.ndarray, truth: np.ndarray) -> dict:
    accepted = known >= thr
    correct = pred == truth
    return {
        "n_known_test": int(len(known)),
        "n_unknown_B": int(len(unknown)),
        "auroc": auroc(known, unknown),
        "fpr_at_95_tpr": float((unknown >= threshold_95(known)).mean()),
        "threshold_frozen": thr,
        "known_accepted": float(accepted.mean()),
        "unknown_accepted": float((unknown >= thr).mean()),
        "closed_set_acc": float(correct.mean()),
        "known_acc_at_threshold": float((accepted & correct).mean()),
        "known_mean": float(known.mean()),
        "unknown_mean": float(unknown.mean()),
    }


def write_result(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{payload['method']:10s}  AUROC={payload['auroc']:.3f}  FPR@95%TPR={payload['fpr_at_95_tpr']:.1%}"
          + (f"  unknown accepted={payload['unknown_accepted']:.1%}"
             f"  known acc@thr={payload['known_acc_at_threshold']:.1%}" if "unknown_accepted" in payload else ""))


def save_figures(scores: dict[str, tuple[np.ndarray, np.ndarray]], thresholds: dict[str, float],
                 rows: list[dict], fig_dir: Path, tag: str, known_name: str, unknown_name: str, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for name, (known, unknown) in scores.items():
        fpr, tpr = roc_points(known, unknown)
        ax.plot(fpr, tpr, lw=2, ls="--" if name in KNN_SCORES else "-",
                label=f"{name}  {auroc(known, unknown):.3f}")
    ax.plot([0, 1], [0, 1], color="0.7", lw=1)
    ax.set_xlabel("FPR (unknown accepted)")
    ax.set_ylabel(f"TPR ({known_name} accepted)")
    ax.set_title(f"{title}: {known_name} vs {unknown_name}")
    ax.legend(frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(fig_dir / f"roc_{tag}.png", dpi=150)
    plt.close(fig)

    ncols = 3
    nrows = math.ceil(len(scores) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.2 * nrows))
    for ax, (name, (known, unknown)) in zip(axes.ravel(), scores.items()):
        lo = min(known.min(), unknown.min())
        hi = max(known.max(), unknown.max())
        bins = np.linspace(lo, hi, 28)
        ax.hist(known, bins=bins, density=True, alpha=0.65, label=known_name)
        ax.hist(unknown, bins=bins, density=True, alpha=0.65, label=unknown_name)
        ax.axvline(thresholds[name], color="k", lw=1, ls="--")
        ax.set_title(name)
        ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel()[len(scores):]:
        ax.axis("off")
    fig.suptitle(f"{title} scores (dashed line accepts 95% of known val)")
    fig.tight_layout()
    fig.savefig(fig_dir / f"hist_{tag}.png", dpi=150)
    plt.close(fig)

    # accepted unknowns with the highest MSP
    accepted = sorted((r for r in rows if r["split"] == unknown_name and r["msp"] >= thresholds["msp"]),
                      key=lambda r: -r["msp"])[:8]
    if not accepted:
        return
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    root = data_root()
    for ax, r in zip(axes.ravel(), accepted):
        with Image.open(root / r["path"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{r['label']}→{r['pred']}\nMSP {r['msp']:.2f}", fontsize=9)
        ax.axis("off")
    for ax in axes.ravel()[len(accepted):]:
        ax.axis("off")
    fig.suptitle(f"{title} examples: {unknown_name} accepted at the frozen MSP threshold")
    fig.tight_layout()
    fig.savefig(fig_dir / f"examples_{tag}_high_msp.png", dpi=140)
    plt.close(fig)
    print(f"figures -> {fig_dir}")


def run_tune(device):
    names = class_names()
    val_paths, _ = split_table("val")
    unk_paths, _ = split_table("unknown_A")
    val_labels = [Path(p).parts[1] for p in val_paths]
    unk_labels = [Path(p).parts[1] for p in unk_paths]
    print(f"device {device}  val {len(val_paths)}  unknown_A {len(unk_paths)}", flush=True)

    scorer = Scorer(device)
    val = scorer.score(val_paths)
    unk = scorer.score(unk_paths)
    check_handoff(val["logits"], "val", val_paths)

    # pick k per KNN score by tuning-set AUROC (ties -> smaller k)
    k_search, chosen_k = {}, {}
    for name in KNN_SCORES:
        k_search[name] = [{"k": k, **tune_metrics(val[f"top_{name}"][:, k - 1], unk[f"top_{name}"][:, k - 1])}
                          for k in K_GRID]
        best = max(k_search[name], key=lambda r: (r["auroc"], -r["k"]))
        chosen_k[name] = best["k"]
        val[name] = val[f"top_{name}"][:, best["k"] - 1]
        unk[name] = unk[f"top_{name}"][:, best["k"] - 1]

    t_search = [{"T": t, **tune_metrics(softmax_max(val["sims"], t), softmax_max(unk["sims"], t))}
                for t in T_GRID]
    counts = pred_counts(unk_labels, unk["pred_resnet"], names)
    rows = (score_rows("val", val_paths, val_labels, val, names)
            + score_rows("unknown_A", unk_paths, unk_labels, unk, names))
    write_csv(ROOT / "outputs" / "rq2" / "scores_val_unkA.csv", rows)

    extras = {
        "msp": {"pred_counts_unknown_A": counts},
        "energy": {},
        "clipmax": {"prompt": PROMPT},
        "mcm": {"T": 1.0, "t_search_on_val_and_unknown_A": t_search,
                "note_T": "Reported MCM uses T=1. t_search is not applied to test."},
    }
    for name in KNN_SCORES:
        extras[name] = {"k": chosen_k[name], "k_search_on_val_and_unknown_A": k_search[name],
                        "reference": f"fewshot_kall_s0 ({scorer.n_ref} train images)",
                        "features": "ResNet-50 avgpool (2048-d)" if name == "knn_resnet" else "CLIP ViT-B/32 image (512-d)",
                        "note_knn": KNN_NOTE}
    pairs = {k: (val[k], unk[k]) for k in SCORES}
    for name, (known, unknown) in pairs.items():
        payload = {"exp": f"rq2_tune_{name}", "method": name, "note": TUNE_NOTE, "device": str(device),
                   **tune_metrics(known, unknown), **extras[name]}
        write_result(results_dir() / f"rq2_tune_{name}.json", payload)
    save_figures(pairs, {k: threshold_95(v[0]) for k, v in pairs.items()}, rows,
                 ROOT / "figures" / "rq2", "unkA", "val", "unknown_A", "Tuning set")
    print("chosen k", chosen_k)
    print("pred counts unknown_A", json.dumps(counts, ensure_ascii=False))


def run_final(device, which=SCORES, known_split="test", unknown_split="unknown_B", results=None,
              out_csv=None, fig_dir=None, force=False):
    """Score known_split vs unknown_split with the frozen tuning thresholds and k.
    Writes rq2_<score>.json only for the scores in `which`; the CSV and figures show every score.
    The split arguments exist only so the code can be checked on val + unknown_A without reading test."""
    results = results or results_dir()
    out_csv = out_csv or ROOT / "outputs" / "rq2" / "scores_test_unkB.csv"
    fig_dir = fig_dir or ROOT / "figures" / "rq2"
    names = class_names()

    tune = {}
    for k in SCORES:
        path = results_dir() / f"rq2_tune_{k}.json"
        if not path.exists():
            raise SystemExit(f"missing {path.name}: run `python src/ood.py` (tuning) first")
        tune[k] = json.loads(path.read_text(encoding="utf-8"))
    thresholds = {k: float(tune[k]["threshold_95_known"]) for k in SCORES}
    chosen_k = {k: int(tune[k]["k"]) for k in KNN_SCORES}

    done = [k for k in which if (results / f"rq2_{k}.json").exists()]
    if done and not force:
        raise SystemExit(f"rq2_{done[0]}.json already exists: the final split is evaluated once. "
                         "Pass --force only if you really mean to redo it.")
    try:
        unk_paths, _ = split_table(unknown_split)
    except ValueError:
        raise SystemExit(f"{unknown_split} has no images in splits/manifest.csv yet")
    known_paths, known_idx = split_table(known_split)
    known_labels = [Path(p).parts[1] for p in known_paths]
    unk_labels = [Path(p).parts[1] for p in unk_paths]
    truth = np.array(known_idx)
    print(f"device {device}  {known_split} {len(known_paths)}  {unknown_split} {len(unk_paths)}  "
          f"writing {', '.join(which)}", flush=True)

    scorer = Scorer(device)
    known = scorer.score(known_paths, chosen_k)
    unk = scorer.score(unk_paths, chosen_k)
    check_handoff(known["logits"], known_split, known_paths)

    rows = (score_rows(known_split, known_paths, known_labels, known, names)
            + score_rows(unknown_split, unk_paths, unk_labels, unk, names))
    write_csv(out_csv, rows)

    for k in which:
        pred_key = CLASSIFIER[k]
        per_class = {}
        for lab in dict.fromkeys(unk_labels):
            m = np.array([x == lab for x in unk_labels])
            per_class[lab] = {"n": int(m.sum()), "accepted": float((unk[k][m] >= thresholds[k]).mean())}
        payload = {
            "exp": f"rq2_{k}", "method": k, "note": FINAL_NOTE, "device": str(device),
            "known_split": known_split, "unknown_split": unknown_split,
            "classifier": "resnet50_full" if pred_key == "pred_resnet" else "clip_zeroshot",
            **final_metrics(known[k], unk[k], thresholds[k], known[pred_key], truth),
            "unknown_accepted_per_class": per_class,
            "pred_counts_unknown": pred_counts(unk_labels, unk[pred_key], names),
            "tuning": {"auroc": tune[k]["auroc"], "fpr_at_95_tpr": tune[k]["fpr_at_95_tpr"]},
        }
        if k in ("clipmax", "mcm"):
            payload["prompt"] = PROMPT
        if k == "mcm":
            payload["T"] = 1.0
        if k in KNN_SCORES:
            payload.update({"k": chosen_k[k], "reference": tune[k]["reference"],
                            "features": tune[k]["features"], "note_knn": KNN_NOTE})
        write_result(results / f"rq2_{k}.json", payload)
    pairs = {k: (known[k], unk[k]) for k in SCORES}
    save_figures(pairs, thresholds, rows, fig_dir, "unkB", known_split, unknown_split, "Final")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="evaluate known test vs unknown_B with frozen thresholds")
    ap.add_argument("--scores", default=",".join(SCORES),
                    help=f"with --final: comma list of scores to write (default: all of {','.join(SCORES)})")
    ap.add_argument("--force", action="store_true", help="with --final: overwrite existing rq2_*.json")
    a = ap.parse_args()
    device = get_device()
    if a.final:
        which = tuple(s.strip() for s in a.scores.split(",") if s.strip())
        unknown = [s for s in which if s not in SCORES]
        if unknown:
            raise SystemExit(f"unknown score(s): {unknown}; choose from {SCORES}")
        run_final(device, which=which, force=a.force)
    else:
        run_tune(device)


if __name__ == "__main__":
    main()
