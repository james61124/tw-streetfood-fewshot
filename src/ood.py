"""RQ2 open-set scores on the tuning set.

    python src/ood.py

Scores known val and unknown_A only. The threshold accepts 95% of known val.
test and unknown_B are not read.

MSP = max softmax. Energy = logsumexp(logits). Higher means more like a known class.
CLIP max = max cosine to the 10 known class prompts.
MCM = max softmax(cosine / T), T = 1. A few other T are recorded, not used for the saved score.
"""
from __future__ import annotations

import csv
import json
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

NOTE = ("Tuning set only: threshold fit so 95% of known val is accepted. "
        "AUROC and FPR@95%TPR compare known val with unknown_A. "
        "test and unknown_B were not evaluated.")
T_GRID = (0.5, 1.0, 2.0, 5.0, 10.0)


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


def batched_logits(model, paths: list[str], device, batch_size: int) -> torch.Tensor:
    transform = eval_transform()
    root = data_root()
    outs = []
    for i in range(0, len(paths), batch_size):
        batch = []
        for rel in paths[i:i + batch_size]:
            with Image.open(root / rel) as im:
                batch.append(transform(im.convert("RGB")))
        xb = torch.stack(batch).to(device)
        with torch.no_grad():
            outs.append(model(xb).float().cpu())
    return torch.cat(outs, 0)


def metrics(known: np.ndarray, unknown: np.ndarray) -> dict:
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


def write_result(name: str, payload: dict):
    results_dir().mkdir(exist_ok=True)
    path = results_dir() / f"rq2_tune_{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{name:8s}  AUROC={payload['auroc']:.3f}  FPR@95%TPR={payload['fpr_at_95_tpr']:.1%}")


def save_figures(scores: dict[str, tuple[np.ndarray, np.ndarray]], rows: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = ROOT / "figures" / "rq2"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for name, (known, unknown) in scores.items():
        fpr, tpr = roc_points(known, unknown)
        ax.plot(fpr, tpr, lw=2, label=f"{name}  {auroc(known, unknown):.3f}")
    ax.plot([0, 1], [0, 1], color="0.7", lw=1)
    ax.set_xlabel("FPR (unknown accepted)")
    ax.set_ylabel("TPR (known val accepted)")
    ax.set_title("Tuning set: known val vs unknown_A")
    ax.legend(frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_unkA.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.5))
    for ax, (name, (known, unknown)) in zip(axes.ravel(), scores.items()):
        lo = min(known.min(), unknown.min())
        hi = max(known.max(), unknown.max())
        bins = np.linspace(lo, hi, 28)
        ax.hist(known, bins=bins, density=True, alpha=0.65, label="known val")
        ax.hist(unknown, bins=bins, density=True, alpha=0.65, label="unknown_A")
        ax.axvline(threshold_95(known), color="k", lw=1, ls="--")
        ax.set_title(name)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Tuning set scores (dashed line accepts 95% of known val)")
    fig.tight_layout()
    fig.savefig(fig_dir / "hist_unkA.png", dpi=150)
    plt.close(fig)

    picked = [r for r in rows if r["split"] == "unknown_A" and r["msp"] >= scores["msp"][0].min()]
    # accepted unknowns with the highest MSP, tuning set only
    thr = threshold_95(scores["msp"][0])
    accepted = sorted((r for r in rows if r["split"] == "unknown_A" and r["msp"] >= thr),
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
    fig.suptitle("Tuning-set examples: unknown_A accepted at the 95% known-val MSP threshold")
    fig.tight_layout()
    fig.savefig(fig_dir / "examples_unkA_high_msp.png", dpi=140)
    plt.close(fig)
    print(f"figures -> {fig_dir}")


def main():
    device = get_device()
    names = class_names()
    val_paths, _ = split_table("val")
    unk_paths, _ = split_table("unknown_A")
    unk_labels = [Path(p).parts[1] for p in unk_paths]
    print(f"device {device}  val {len(val_paths)}  unknown_A {len(unk_paths)}", flush=True)

    model = load_resnet(str(ROOT / "outputs" / "resnet50_full" / "model.pt"))
    val_logits = batched_logits(model, val_paths, device, batch_size=16)
    unk_logits = batched_logits(model, unk_paths, device, batch_size=16)
    ref = np.load(ROOT / "outputs" / "resnet50_full" / "logits.npy")
    if not np.allclose(val_logits.numpy(), ref[:len(val_paths)], atol=0.05):
        gap = np.abs(val_logits.numpy() - ref[:len(val_paths)]).max()
        raise SystemExit(f"val logits do not match handoff logits.npy (max abs {gap:.3f})")
    val_msp, val_energy = (x.numpy() for x in msp_energy(val_logits))
    unk_msp, unk_energy = (x.numpy() for x in msp_energy(unk_logits))
    val_pred = val_logits.argmax(1).numpy()
    unk_pred = unk_logits.argmax(1).numpy()

    prompts = [f"A photo of {c['en']}, a Taiwanese street food."
               for c in classes()["known"].values()]
    text = encode_texts(prompts)
    image = encode_images(val_paths + unk_paths)
    sims = image @ text.T
    val_clip = sims[:len(val_paths)].max(axis=1)
    unk_clip = sims[len(val_paths):].max(axis=1)
    val_mcm = softmax_max(sims[:len(val_paths)], 1.0)
    unk_mcm = softmax_max(sims[len(val_paths):], 1.0)
    t_search = []
    for t in T_GRID:
        known_t = softmax_max(sims[:len(val_paths)], t)
        unk_t = softmax_max(sims[len(val_paths):], t)
        t_search.append({"T": t, **metrics(known_t, unk_t)})

    score_pairs = {
        "msp": (val_msp, unk_msp),
        "energy": (val_energy, unk_energy),
        "clipmax": (val_clip, unk_clip),
        "mcm": (val_mcm, unk_mcm),
    }
    pred_counts = {}
    for lab in dict.fromkeys(unk_labels):
        mask = np.array([x == lab for x in unk_labels])
        pred_counts[lab] = {names[i]: int((unk_pred[mask] == i).sum()) for i in range(len(names)) if (unk_pred[mask] == i).any()}

    rows = []
    for split, paths, labels, msp, energy, clip, mcm, pred in (
        ("val", val_paths, [Path(p).parts[1] for p in val_paths], val_msp, val_energy, val_clip, val_mcm, val_pred),
        ("unknown_A", unk_paths, unk_labels, unk_msp, unk_energy, unk_clip, unk_mcm, unk_pred),
    ):
        for i, path in enumerate(paths):
            rows.append({
                "split": split,
                "label": labels[i],
                "path": path,
                "pred": names[int(pred[i])],
                "msp": float(msp[i]),
                "energy": float(energy[i]),
                "clipmax": float(clip[i]),
                "mcm": float(mcm[i]),
            })
    out_dir = ROOT / "outputs" / "rq2"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "scores_val_unkA.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "label", "path", "pred", "msp", "energy", "clipmax", "mcm"])
        w.writeheader()
        w.writerows(rows)

    extras = {
        "msp": {"pred_counts_unknown_A": pred_counts},
        "energy": {},
        "clipmax": {"prompt": "A photo of {en}, a Taiwanese street food."},
        "mcm": {"T": 1.0, "t_search_on_val_and_unknown_A": t_search,
                "note_T": "Reported MCM uses T=1. t_search is not applied to test."},
    }
    for name, (known, unknown) in score_pairs.items():
        payload = {
            "exp": f"rq2_tune_{name}",
            "method": name,
            "note": NOTE,
            "device": str(device),
            **metrics(known, unknown),
            **extras[name],
        }
        write_result(name, payload)
    save_figures(score_pairs, rows)
    print("pred counts unknown_A", json.dumps(pred_counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
