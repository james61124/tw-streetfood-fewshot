"""RQ3 step 4: background masking. Does the handoff ResNet-50 still work with only the food, or only the background?

    python src/masking.py masks      # 1. rembg foreground masks for every known test image (~5-10 min on CPU)
    python src/masking.py check      # 2. contact sheet of 30 random masks -> figures/rq3/mask_check.png (inspect by eye)
    python src/masking.py eval       # 3. accuracy on original / food only / background only + CAM-in-food ratio
All work happens on the exact 224x224 centre crop the model sees. Masked-out pixels are grey (128,128,128).
Outputs:
    outputs/rq3/masks.npz                          uint8 224x224 foreground masks (0/255) keyed by path
    results/rq3_mask_{orig,food_only,bg_only}.json  accuracy per version (save_result)
    results/rq3_cam_in_food.json                    share of Grad-CAM mass inside the food mask, for coded images
    figures/rq3/mask_examples.png, figures/rq3/mask_acc.png
"""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import class_names, get_device, load_resnet, save_result, split_table  # noqa: E402
from common.config import results_dir  # noqa: E402
from common.data import MEAN, STD  # noqa: E402
from gradcam import view  # noqa: E402  (same 224 crop as the model input)

OUT = ROOT / "outputs" / "rq3"
MASKS = OUT / "masks.npz"
GREY = 128 / 255
FIG = ROOT / "figures" / "rq3"


def load_masks():
    z = np.load(MASKS)
    return dict(zip(z["paths"].tolist(), z["masks"]))


def make_masks():
    from rembg import new_session, remove
    sess = new_session("u2net")
    paths, _ = split_table("test")
    masks = {}
    for i, p in enumerate(paths, 1):
        img = Image.fromarray((view(p) * 255).astype(np.uint8))
        m = remove(img, session=sess, only_mask=True)
        masks[p] = (np.asarray(m) > 127).astype(np.uint8) * 255
        if i % 50 == 0:
            print(f"  {i}/{len(paths)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MASKS, paths=np.array(list(masks)), masks=np.stack(list(masks.values())))
    fg = np.mean([m.mean() / 255 for m in masks.values()])
    print(f"{len(masks)} masks -> {MASKS.relative_to(ROOT)} (mean foreground {fg:.0%})")


def versions(img, m):
    f = (m > 0)[..., None]
    return {"orig": img, "food_only": np.where(f, img, GREY), "bg_only": np.where(f, GREY, img)}


def check(n=30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    masks = load_masks()
    paths = random.Random(1).sample(sorted(masks), n)
    fig, axes = plt.subplots(5, 6, figsize=(12, 10.5))
    for ax, p in zip(axes.flat, paths):
        ax.imshow(versions(view(p), masks[p])["food_only"])
        ax.set_title(f"#{paths.index(p) + 1} {p.split('/')[1]}", fontsize=7)
        ax.axis("off")
    fig.suptitle("Mask spot check: food-only version of 30 random test images (good = whole food kept, "
                 "background grey)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "mask_check.png", dpi=130)
    print(f"-> figures/rq3/mask_check.png  ({', '.join(f'#{i + 1}' for i in range(n))})")


@torch.no_grad()
def evaluate():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    masks = load_masks()
    dev = get_device()
    model = load_resnet(str(ROOT / "outputs/resnet50_full/model.pt"))
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    paths, labels = split_table("test")
    y = np.array(labels)
    preds = {k: [] for k in ("orig", "food_only", "bg_only")}
    for s in range(0, len(paths), 64):
        batch = {k: [] for k in preds}
        for p in paths[s:s + 64]:
            for k, v in versions(view(p), masks[p]).items():
                batch[k].append((torch.from_numpy(v.astype(np.float32)).permute(2, 0, 1) - mean) / std)
        for k in preds:
            preds[k] += model(torch.stack(batch[k]).to(dev)).argmax(1).cpu().tolist()
    fg = np.array([masks[p].mean() / 255 for p in paths])
    names = class_names()
    res = {}
    for k, pr in preds.items():
        res[k] = save_result(f"rq3_mask_{k}", "resnet50_full", "all", 0, y, np.array(pr),
                             {"split": "test", "version": k, "fill": "grey 128", "mask": "rembg u2net",
                              "mean_foreground_share": float(fg.mean())})
    for k, r in res.items():
        print(f"  {k:10s} acc {r['acc']:.3f}   " + " ".join(f"{c[:5]}={v:.2f}" for c, v in r["per_class_acc"].items()))

    # Grad-CAM mass inside the food mask, for the 81 coded images
    z = np.load(OUT / "cams.npz")
    code = {r["path"]: r for r in csv.DictReader(open(ROOT / "labels/gradcam_cc323.csv", encoding="utf-8"))}
    rows = []
    for p, c in zip(z["paths"].tolist(), z["cams"].astype(np.float32)):
        m = masks[p] > 0
        share = float(c[m].sum() / max(c.sum(), 1e-8))
        rows.append({"path": p, "correct": int(code[p]["correct"]), "focus": code[p]["focus"],
                     "cam_in_food": share, "food_area": float(m.mean())})
    summ = {}
    for name, sub in (("correct", [r for r in rows if r["correct"]]), ("wrong", [r for r in rows if not r["correct"]])):
        summ[name] = {"n": len(sub), "mean_cam_in_food": float(np.mean([r["cam_in_food"] for r in sub])),
                      "mean_food_area": float(np.mean([r["food_area"] for r in sub]))}
    by_code = {f: float(np.mean([r["cam_in_food"] for r in rows if r["focus"] == f]))
               for f in ("food", "both", "background") if any(r["focus"] == f for r in rows)}
    (results_dir() / "rq3_cam_in_food.json").write_text(json.dumps(
        {"exp": "rq3_cam_in_food", "note": "Share of Grad-CAM mass (predicted class) inside the rembg food mask. "
         "Chance level = food_area.", "by_correct": summ, "mean_by_manual_code": by_code, "images": rows},
        indent=2), encoding="utf-8")
    print("  CAM mass inside food:", {k: round(v["mean_cam_in_food"], 3) for k, v in summ.items()},
          "food area:", {k: round(v["mean_food_area"], 3) for k, v in summ.items()}, "by code:",
          {k: round(v, 3) for k, v in by_code.items()})

    # figures
    labels_ = ["Original", "Food only", "Background only"]
    accs = [res[k]["acc"] for k in ("orig", "food_only", "bg_only")]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    b = ax.bar(labels_, accs, color=["#5b6b7a", "#2f8f5b", "#c0663b"], width=0.6)
    ax.bar_label(b, [f"{a:.1%}" for a in accs], fontsize=9)
    ax.axhline(0.1, ls=":", c="#888")
    ax.text(2.36, 0.11, "chance", fontsize=8, color="#666", ha="left")
    ax.set_xlim(-0.5, 2.85)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Handoff ResNet-50 with parts of the image masked", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"mask_acc.{ext}", dpi=200)

    ex = random.Random(3).sample(paths, 4)
    fig, axes = plt.subplots(4, 3, figsize=(6, 8))
    for row, p in zip(axes, ex):
        for ax, (k, v) in zip(row, versions(view(p), masks[p]).items()):
            ax.imshow(v)
            ax.axis("off")
            if p == ex[0]:
                ax.set_title(dict(zip(("orig", "food_only", "bg_only"), labels_))[k], fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "mask_examples.png", dpi=150)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"masks": make_masks, "check": check, "eval": evaluate}.get(cmd, lambda: sys.exit(__doc__))()
