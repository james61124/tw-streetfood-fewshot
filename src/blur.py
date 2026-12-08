"""Stretch: robustness to motion blur (a hand-held phone photo at a night market).

    python src/blur.py
Applies a horizontal linear motion-blur kernel of length L px (L in SIZES) to the 224x224 model view of every
known test image, then evaluates
    resnet50 = the handoff ResNet-50
    clipzs   = CLIP ViT-B/32 zero-shot, prompt "A photo of {en}, a Taiwanese street food." (same as RQ2)
Writes results/blur_{resnet50,clipzs}_{L}.json and figures/rq3/blur_curve.{png,pdf}.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import class_names, encode_texts, get_device, load_clip, load_resnet, save_result, split_table  # noqa: E402
from common.config import classes  # noqa: E402
from common.data import MEAN, STD  # noqa: E402
from gradcam import view  # noqa: E402

SIZES = (0, 5, 9, 15, 25)
PROMPT = "A photo of {en}, a Taiwanese street food."
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def motion_blur(x, length):
    """x: (B,3,H,W) in [0,1]. Horizontal box kernel of `length` px, reflect padding."""
    if length <= 1:
        return x
    k = torch.zeros(3, 1, length, length)
    k[:, 0, length // 2, :] = 1 / length
    pad = length // 2
    return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), k, groups=3)


@torch.no_grad()
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = get_device()
    paths, labels = split_table("test")
    y = np.array(labels)
    imgs = torch.from_numpy(np.stack([view(p) for p in paths])).permute(0, 3, 1, 2).contiguous()
    resnet = load_resnet(str(ROOT / "outputs/resnet50_full/model.pt"))
    clip, _, _ = load_clip()
    txt = torch.from_numpy(encode_texts([PROMPT.format(en=c["en"]) for c in classes()["known"].values()])).to(dev)
    norm = lambda x, m, s: (x - torch.tensor(m).view(1, 3, 1, 1)) / torch.tensor(s).view(1, 3, 1, 1)  # noqa: E731

    acc = {"resnet50": [], "clipzs": []}
    for L in SIZES:
        pr = {"resnet50": [], "clipzs": []}
        for s in range(0, len(paths), 50):
            xb = motion_blur(imgs[s:s + 50], L)
            pr["resnet50"] += resnet(norm(xb, MEAN, STD).to(dev)).argmax(1).cpu().tolist()
            f = clip.encode_image(norm(xb, CLIP_MEAN, CLIP_STD).to(dev)).float()
            f = f / f.norm(dim=-1, keepdim=True)
            pr["clipzs"] += (f @ txt.T).argmax(1).cpu().tolist()
        for m, p in pr.items():
            r = save_result(f"blur_{m}_{L}", m, "all" if m == "resnet50" else None, 0 if m == "resnet50" else None,
                            y, np.array(p), {"split": "test", "blur_px": L, "kernel": "horizontal linear motion",
                                             **({"prompt": PROMPT} if m == "clipzs" else {})})
            acc[m].append(r["acc"])
        print(f"  L={L:2d}  resnet50 {acc['resnet50'][-1]:.3f}  clip zero-shot {acc['clipzs'][-1]:.3f}", flush=True)

    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for m, lab, c in (("resnet50", "ResNet-50 (fine-tuned)", "#2f5fd0"), ("clipzs", "CLIP zero-shot", "#2f8f5b")):
        ax.plot(SIZES, acc[m], "o-", c=c, label=lab)
        for x_, a_ in zip(SIZES, acc[m]):
            ax.annotate(f"{a_:.2f}", (x_, a_), textcoords="offset points", xytext=(0, 6 if m == "resnet50" else -12),
                        ha="center", fontsize=7, color=c)
    ax.axhline(0.1, ls=":", c="#888")
    ax.set_xticks(SIZES)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Motion blur length (px, on the 224×224 input)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Robustness to motion blur", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures/rq3" / f"blur_curve.{ext}", dpi=200)

    ex = imgs[:1]
    fig, axes = plt.subplots(1, len(SIZES), figsize=(2 * len(SIZES), 2.2))
    for ax, L in zip(axes, SIZES):
        ax.imshow(motion_blur(ex, L)[0].permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_title(f"{L} px", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/rq3/blur_examples.png", dpi=150)


if __name__ == "__main__":
    main()
