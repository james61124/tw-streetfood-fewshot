"""Generate the two report figures from paired test predictions."""
import json
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from common.config import ROOT, data_root, results_dir


def main():
    out = ROOT / "figures/rq1_clip"
    out.mkdir(parents=True, exist_ok=True)
    name, desc = [json.loads((results_dir() / f"rq1_clip_zs_{v}.json").read_text()) for v in ("name", "desc")]
    assert name["paths"] == desc["paths"] and name["labels"] == desc["labels"]
    keys = list(name["per_class_acc"])
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8, 3))
    for result, shift, label in ((name, -0.2, "Name"), (desc, 0.2, "Name + description")):
        ax.bar(x + shift, [100 * result["per_class_acc"][k] for k in keys], .4, label=label)
    ax.set_xticks(x, keys, rotation=25, ha="right")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "accuracy.pdf")
    plt.close(fig)
    truth, a, b = map(np.asarray, (name["labels"], name["predictions"], desc["predictions"]))
    selected = []
    for mask, count in (((a != truth) & (b == truth), 3), ((a == truth) & (b != truth), 2)):
        seen = set()
        for i in np.flatnonzero(mask):
            if truth[i] not in seen:
                seen.add(truth[i])
                selected.append(i)
            if len(seen) == count:
                break
    fig, axes = plt.subplots(1, len(selected), figsize=(10, 2.6))
    for ax, i in zip(axes, selected):
        with Image.open(data_root() / name["paths"][i]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"True: {keys[truth[i]]}\n{keys[a[i]]} → {keys[b[i]]}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "examples.jpg", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
