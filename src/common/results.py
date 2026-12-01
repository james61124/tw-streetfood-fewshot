"""One json per experiment in results/<exp>.json; figures are made only from these files."""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.metrics import f1_score

from .config import results_dir
from .data import class_names


def save_result(exp: str, method: str, k=None, seed=None, y_true=None, y_pred=None, extra: dict | None = None) -> dict:
    """k: 5/10/20/50/"all" or None (zero-shot). Computes acc, macro-F1, per-class acc over known classes."""
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    names = class_names()
    res = {
        "exp": exp, "method": method, "k": k, "seed": seed, "n": int(len(yt)),
        "acc": float((yt == yp).mean()),
        "macro_f1": float(f1_score(yt, yp, labels=list(range(len(names))), average="macro", zero_division=0)),
        "per_class_acc": {c: float((yp[yt == i] == i).mean()) if (yt == i).any() else None for i, c in enumerate(names)},
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **(extra or {}),
    }
    d = results_dir()
    d.mkdir(exist_ok=True)
    (d / f"{exp}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def collect_results():
    """All results/*.json as a pandas DataFrame (one row per experiment)."""
    import pandas as pd
    return pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for p in sorted(results_dir().glob("*.json"))])
