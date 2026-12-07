"""Extra nested few-shot subsets k = 1, 2, 3 (for the "how many photos is a description worth" analysis).
    python src/make_small_k.py
Takes the first k rows per class of fewshot_k5_s{S}.csv. Those rows are already in make_splits.py's random
per-class order, so k=1 is contained in k=2 in k=3 in k=5 (and so on). Existing split files are not touched.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common.config import cfg, splits_dir  # noqa: E402

for s in cfg()["seeds"]:
    rows = list(csv.DictReader(open(splits_dir() / f"fewshot_k5_s{s}.csv", encoding="utf-8")))
    for k in (1, 2, 3):
        seen, out = {}, []
        for r in rows:
            if seen.get(r["label"], 0) < k:
                seen[r["label"]] = seen.get(r["label"], 0) + 1
                out.append(r)
        with open(splits_dir() / f"fewshot_k{k}_s{s}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["path", "label"])
            w.writeheader()
            w.writerows(out)
        print(f"fewshot_k{k}_s{s}.csv: {len(out)} rows")
