"""Handoff acceptance test: run this first after cloning. Every check must print OK.

    python examples/smoke_test.py            # ~1 min; downloads CLIP weights (~350 MB) the first time

Checks the 5 v0 handoff items (PLAN.md 介面與交接): configs, splits, src/common, outputs/resnet50_full.
"""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import (class_names, collect_results, encode_images, encode_texts, get_device,  # noqa: E402
                    load_resnet, load_split, save_result, split_table)
from common.config import cfg, classes, data_root, results_dir, splits_dir  # noqa: E402

t0 = time.time()


def ok(msg):
    print(f"OK   {msg}  ({time.time() - t0:.0f}s)", flush=True)


# 1. configs
names = class_names()
assert len(names) == 10 and names == list(classes()["known"]), names
assert data_root().exists(), f"data_root not found: {data_root()} (check config.yaml)"
ok(f"configs: {len(names)} known classes, data_root = {data_root()}, device = {get_device()}")

# 2. splits
n = {s: len(split_table(s)[0]) for s in ("train", "val", "test")}
assert n["val"] == cfg()["val_per_class"] * 10 and n["test"] == cfg()["test_per_class"] * 10, n
paths = set(split_table("train")[0])
assert not paths & set(split_table("test")[0]) and not paths & set(split_table("val")[0]), "split overlap"
for s in cfg()["seeds"]:
    prev = set()
    for k in cfg()["fewshot_k"] + ["all"]:
        cur = set(split_table("train", k, s)[0])
        assert prev <= cur <= paths, f"few-shot k={k} s={s} not nested in train"
        prev = cur
missing = [p for p in split_table("test")[0] if not (data_root() / p).exists()]
assert not missing, f"{len(missing)} test images missing, e.g. {missing[0]}"
ok(f"splits: {n}, few-shot nested for seeds {cfg()['seeds']}, all test images on disk")

# 3a. data
x, y, p = load_split("train", k=5, seed=0, train_aug=True)[0]
assert x.shape == (3, cfg()["image_size"], cfg()["image_size"]) and 0 <= y < 10, (x.shape, y)
ok(f"load_split: tensor {tuple(x.shape)}, label {y} = {names[y]}")

# 4. outputs/resnet50_full (+ 3b. load_resnet)
out = ROOT / "outputs" / "resnet50_full"
rows = list(csv.DictReader(open(out / "preds.csv", encoding="utf-8")))
logits = np.load(out / "logits.npy")
assert logits.shape == (len(rows), 10), (logits.shape, len(rows))
assert all(int(r["pred"]) == int(i) for r, i in zip(rows, logits.argmax(1))), "preds.csv != logits.npy argmax"
test = [r for r in rows if r["split"] == "test"]
acc = np.mean([r["label"] == r["pred"] for r in test])
model = load_resnet(str(out / "model.pt"))
ds = load_split("val")
xb = torch.stack([ds[i][0] for i in range(8)]).to(get_device())
with torch.no_grad():
    lg = model(xb).float().cpu().numpy()
ref = logits[:8]  # preds.csv lists val first, in manifest order
assert [r["path"] for r in rows[:8]] == [ds.paths[i] for i in range(8)]
assert np.allclose(lg, ref, atol=0.05), f"re-computed logits differ: max {np.abs(lg - ref).max():.3f}"
ok(f"outputs/resnet50_full: {len(rows)} rows, test acc {acc:.3f}; load_resnet reproduces logits")

# 3c. CLIP
vp, vl = split_table("val")
f = encode_images(vp[:20])
t = encode_texts([f"A photo of {c['en']}, a Taiwanese street food." for c in classes()["known"].values()])
assert f.shape == (20, 512) and t.shape == (10, 512) and np.allclose(np.linalg.norm(f, axis=1), 1, atol=1e-3)
ok(f"clip_utils: image feats {f.shape}, text feats {t.shape}, zero-shot on 20 val imgs "
   f"{np.mean((f @ t.T).argmax(1) == np.array(vl[:20])):.2f}")

# 3d. results
r = save_result("_smoke_test", "smoke", 5, 0, [0, 1, 2], [0, 1, 1])
assert abs(r["acc"] - 2 / 3) < 1e-6 and "_smoke_test" in set(collect_results()["exp"])
(results_dir() / "_smoke_test.json").unlink()
ok("results: save_result / collect_results")

print(f"\nALL OK in {time.time() - t0:.0f}s")
