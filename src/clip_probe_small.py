"""CLIP linear probe for k = 1, 2, 3 per class: identical procedure to Liang-Yu's src/clip_probe.py
(logistic regression on frozen ViT-B/32 features, C chosen on val, refit, evaluate on test).
    python src/make_small_k.py && python src/clip_probe_small.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import encode_images, save_result, split_table  # noqa: E402
from common.config import cfg  # noqa: E402


def main():
    paths, vy = split_table("val")
    val = encode_images(paths)
    paths, ty = split_table("test")
    test = encode_images(paths)
    for k in (1, 2, 3):
        accs = []
        for seed in cfg()["seeds"]:
            paths, y = split_table("train", k, seed)
            x = encode_images(paths)
            scores = {}
            for c in (0.01, 0.1, 1, 10, 100):
                model = LogisticRegression(C=c, max_iter=2000).fit(x, y)
                scores[c] = float(np.mean(model.predict(val) == vy))
            best = max(scores, key=scores.get)
            model = LogisticRegression(C=best, max_iter=2000).fit(x, y)
            r = save_result(f"rq1_clip_probe_k{k}_s{seed}", "clip_probe", k, seed, ty, model.predict(test),
                            extra=dict(C=best, val_scores=scores))
            accs.append(r["acc"])
        print(f"k={k}: test {np.mean(accs):.3f} +- {np.std(accs, ddof=1):.3f}  {accs}")


if __name__ == "__main__":
    main()
