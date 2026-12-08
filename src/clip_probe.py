"""Fit logistic regression to frozen CLIP features on each team's few-shot subset."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from common import encode_images, save_result, split_table
from common.config import cfg


def main():
    paths, vy = split_table("val")
    val = encode_images(paths)
    paths, ty = split_table("test")
    test = encode_images(paths)
    for k in cfg()["fewshot_k"] + ["all"]:
        for seed in cfg()["seeds"]:
            paths, y = split_table("train", k, seed)
            x = encode_images(paths)
            scores = {}
            for c in (0.01, 0.1, 1, 10, 100):
                model = LogisticRegression(C=c, max_iter=2000).fit(x, y)
                scores[c] = float(np.mean(model.predict(val) == vy))
            best = max(scores, key=scores.get)
            model = LogisticRegression(C=best, max_iter=2000).fit(x, y)
            save_result(f"rq1_clip_probe_k{k}_s{seed}", "clip_probe", k, seed, ty, model.predict(test),
                        extra=dict(C=best, val_scores=scores))


if __name__ == "__main__":
    main()
