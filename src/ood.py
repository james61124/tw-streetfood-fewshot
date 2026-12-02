"""RQ2 open-set scores.

First look (unscreened unknown_A, threshold fit on val only):
    python src/ood.py --first

MSP = max softmax. Energy = logsumexp(logits). Higher means more like a known class.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import class_names, get_device, load_resnet, split_table  # noqa: E402
from common.config import classes, data_root  # noqa: E402
from common.data import eval_transform  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def msp_energy(logits: torch.Tensor):
    """logits (N, C) -> MSP, Energy. Energy is logsumexp, so higher is more in-distribution."""
    msp = torch.softmax(logits, dim=1).max(dim=1).values
    energy = torch.logsumexp(logits, dim=1)
    return msp, energy


def auroc(known: np.ndarray, unknown: np.ndarray) -> float:
    """P(score_known > score_unknown), ties count as 0.5. Higher score = known."""
    diff = known[:, None] - unknown[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def batched_logits(model, images: list[torch.Tensor], device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(images), batch_size):
        xb = torch.stack(images[i:i + batch_size]).to(device)
        with torch.no_grad():
            outs.append(model(xb).float().cpu())
    return torch.cat(outs, 0)


def load_images(paths: list[Path], transform):
    images, kept, skipped = [], [], []
    for p in paths:
        try:
            with Image.open(p) as im:
                images.append(transform(im.convert("RGB")))
            kept.append(p)
        except Exception as e:
            skipped.append((str(p), str(e)))
    return images, kept, skipped


def raw_images(key: str) -> list[Path]:
    d = data_root() / "raw" / key
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def score_group(name: str, scores: dict[str, np.ndarray], pred: np.ndarray, paths: list[str]):
    names = class_names()
    rows = []
    for i, path in enumerate(paths):
        rows.append({
            "group": name,
            "path": path,
            "pred": names[int(pred[i])],
            "msp": float(scores["msp"][i]),
            "energy": float(scores["energy"][i]),
        })
    return rows


def summarize(known: np.ndarray, unknown: np.ndarray) -> dict:
    thr = float(np.quantile(known, 0.05))  # accept 95% of known val
    return {
        "n_known": int(len(known)),
        "n_unknown": int(len(unknown)),
        "known_mean": float(known.mean()),
        "known_median": float(np.median(known)),
        "unknown_mean": float(unknown.mean()),
        "unknown_median": float(np.median(unknown)),
        "auroc": auroc(known, unknown),
        "threshold_95_known": thr,
        "unknown_accepted": float((unknown >= thr).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", action="store_true", help="val vs unscreened data/raw unknown_A")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    if not a.first:
        raise SystemExit("only --first is implemented so far")

    device = get_device()
    model = load_resnet(str(ROOT / "outputs" / "resnet50_full" / "model.pt"))
    transform = eval_transform()
    names = class_names()

    val_rel, _ = split_table("val")
    val_paths = [data_root() / p for p in val_rel]
    val_imgs, val_kept, val_skip = load_images(val_paths, transform)
    if val_skip:
        raise SystemExit(f"{len(val_skip)} val images failed to load, e.g. {val_skip[0]}")
    val_logits = batched_logits(model, val_imgs, device, a.batch_size)
    ref = np.load(ROOT / "outputs" / "resnet50_full" / "logits.npy")
    if val_logits.shape[0] != 200 or not np.allclose(val_logits.numpy(), ref[:200], atol=0.05):
        gap = np.abs(val_logits.numpy() - ref[: val_logits.shape[0]]).max()
        raise SystemExit(f"val logits do not match handoff logits.npy (max abs {gap:.3f})")
    val_msp, val_energy = msp_energy(val_logits)
    val_pred = val_logits.argmax(1).numpy()

    unk_keys = list((classes().get("unknown_A") or {}))
    groups = {"val": {"msp": val_msp.numpy(), "energy": val_energy.numpy(), "pred": val_pred, "paths": val_rel}}
    skipped = []
    for key in unk_keys:
        paths = raw_images(key)
        imgs, kept, bad = load_images(paths, transform)
        skipped.extend(bad)
        if not imgs:
            print(f"{key}: no images in data/raw/{key}")
            continue
        logits = batched_logits(model, imgs, device, a.batch_size)
        msp, energy = msp_energy(logits)
        groups[key] = {
            "msp": msp.numpy(),
            "energy": energy.numpy(),
            "pred": logits.argmax(1).numpy(),
            "paths": [str(p.relative_to(data_root())) for p in kept],
        }

    rows = []
    summary = {}
    for key, g in groups.items():
        rows.extend(score_group(key, g, g["pred"], g["paths"]))
    for key, g in groups.items():
        if key == "val":
            continue
        summary[key] = {
            "msp": summarize(groups["val"]["msp"], g["msp"]),
            "energy": summarize(groups["val"]["energy"], g["energy"]),
            "pred_counts": {names[i]: int((g["pred"] == i).sum()) for i in range(len(names)) if (g["pred"] == i).any()},
        }

    out_dir = ROOT / "outputs" / "rq2_first"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["group", "path", "pred", "msp", "energy"])
        w.writeheader()
        w.writerows(rows)
    payload = {
        "note": "Preliminary. Unknown images are unscreened Bing downloads, not the frozen unknown_A split. "
                "Threshold accepts 95% of known val. Higher MSP and Energy mean more like a known class.",
        "device": str(device),
        "summary": summary,
        "skipped": skipped,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"device: {device}")
    print(f"val n={len(groups['val']['msp'])}  "
          f"MSP mean={groups['val']['msp'].mean():.3f} median={np.median(groups['val']['msp']):.3f}  "
          f"Energy mean={groups['val']['energy'].mean():.2f} median={np.median(groups['val']['energy']):.2f}")
    for key, s in summary.items():
        zh = classes()["unknown_A"][key]["zh"]
        print(f"\n{key} ({zh})  n={s['msp']['n_unknown']}")
        for score in ("msp", "energy"):
            d = s[score]
            print(f"  {score:6s}  unknown mean={d['unknown_mean']:.3f} median={d['unknown_median']:.3f}  "
                  f"AUROC={d['auroc']:.3f}  accepted@95%val={d['unknown_accepted']:.1%}")
        top = ", ".join(f"{c} {n}" for c, n in sorted(s["pred_counts"].items(), key=lambda kv: -kv[1])[:4])
        print(f"  predicted as: {top}")
    if skipped:
        print(f"\nskipped {len(skipped)} unreadable images")
    print(f"\nwrote {out_dir / 'scores.csv'}")


if __name__ == "__main__":
    main()
