"""Build review/rq3_verify.html: a human check of the three eyeballed numbers in report/sections/rq3.tex.
    python src/rq3_verify.py
A) all 50 chicken-cutlet test images, background-only version: paper bag / wire rack visible? food leaked?
B) the 30 spot-check masks (same sample as masking.py check): good / partial / bad.
Export -> rq3_verify_cc323.csv; put it in labels/.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import split_table  # noqa: E402
from gradcam import view  # noqa: E402
from masking import load_masks, versions  # noqa: E402

OUT = ROOT / "review" / "rq3_verify"


def save(arrs, name):
    im = np.concatenate([np.concatenate([a, np.ones((224, 6, 3))], 1) for a in arrs], 1)[:, :-6]
    Image.fromarray((im * 255).astype(np.uint8)).save(OUT / name, quality=88)
    return f"rq3_verify/{name}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    masks = load_masks()
    paths, labels = split_table("test")
    items = []
    for p in sorted(p for p in paths if p.split("/")[1] == "jipai"):
        v = versions(view(p), masks[p])
        items.append({"task": "A", "path": p, "img": save([v["orig"], v["bg_only"]], "A_" + Path(p).stem + ".jpg")})
    for p in random.Random(1).sample(sorted(masks), 30):
        v = versions(view(p), masks[p])
        items.append({"task": "B", "path": p, "img": save([v["orig"], v["food_only"], v["bg_only"]],
                                                         "B_" + Path(p).stem + ".jpg")})
    page = (ROOT / "src" / "rq3_verify.html").read_text(encoding="utf-8").replace("__ITEMS__", json.dumps(items))
    (ROOT / "review" / "rq3_verify.html").write_text(page, encoding="utf-8")
    print(f"{len(items)} items -> review/rq3_verify.html")


if __name__ == "__main__":
    main()
