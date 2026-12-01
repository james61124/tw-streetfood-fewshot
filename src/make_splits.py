"""Split screened clean images into train / val / test and build nested few-shot subsets.

Usage:
    python src/make_splits.py            # reads data/clean/clean_meta.csv (screen == ok)
Output (splits/ is rebuilt every run; deterministic for a given clean set):
    splits/manifest.csv              path,label,split,domain,query   (split: train/val/test/spare/unknown_A/unknown_B)
    splits/fewshot_k{K}_s{S}.csv     path,label   K in config.fewshot_k, S in config.seeds
    splits/fewshot_kall_s{S}.csv     path,label   balanced "all data": every class capped to the smallest train pool
    splits/summary.txt               counts per class and split
Rules:
    - Group split by source domain: all images from one website land in the same split,
      so near-identical shots from one blog cannot leak between train and test.
    - test gets test_per_class images per class, val gets val_per_class, the rest is train.
      Small domains are used first; big domains (>= the remaining slots) stay in train.
      If no domain fits the last few slots, the smallest train domain is taken whole and its
      overflow becomes "spare": not used for training or evaluation, but available to replace
      val/test images rejected by the second annotator without leaking a domain into train.
    - Few-shot subsets are nested: for a seed, k=5 is a subset of k=10 of k=20 of k=50 of kall.
    - Unknown classes (classes.yaml unknown_A / unknown_B) go whole into their own split.
"""
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 576  # fixed: the val/test split must never change between experiments
BRAND_WORDS = ["豪大大", "HOT-STAR", "hot star"]


def split_class(rows, n_test, n_val, rng):
    by_dom = defaultdict(list)
    for r in rows:
        by_dom[r["domain"]].append(r)
    doms = list(by_dom)
    rng.shuffle(doms)
    doms.sort(key=lambda d: len(by_dom[d]))  # stable: small domains first, random order within a size
    need = {"test": n_test, "val": n_val}
    out = {}
    for d in doms:
        dest = next((s for s in ("test", "val") if len(by_dom[d]) <= need[s]), "train")
        if dest != "train":
            need[dest] -= len(by_dom[d])
        for r in by_dom[d]:
            out[r["path"]] = dest
    for s in ("test", "val"):
        if need[s] > 0:  # no domain fits exactly: take the smallest train domain whole, overflow -> spare
            d = min((d for d in doms if out[by_dom[d][0]["path"]] == "train"), key=lambda d: len(by_dom[d]))
            for i, r in enumerate(by_dom[d]):
                out[r["path"]] = s if i < need[s] else "spare"
            need[s] = 0
    return out


def write(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    classes = yaml.safe_load(open(ROOT / "classes.yaml", encoding="utf-8"))
    meta = list(csv.DictReader(open(ROOT / cfg["data_root"] / "clean" / "clean_meta.csv", encoding="utf-8")))
    known = list(classes["known"])
    role = {k: r for r in ("unknown_A", "unknown_B") for k in (classes.get(r) or {})}

    rng = random.Random(SPLIT_SEED)
    manifest = []
    for lab in known:
        rows = sorted((r for r in meta if r["label"] == lab and r.get("screen") == "ok"), key=lambda r: r["path"])
        if not rows:
            raise SystemExit(f"{lab}: no screened images")
        assign = split_class(rows, cfg["test_per_class"], cfg["val_per_class"], rng)
        manifest += [{**r, "split": assign[r["path"]]} for r in rows]
    for r in sorted(meta, key=lambda r: r["path"]):
        if r["label"] in role and r.get("screen") == "ok":
            manifest.append({**r, "split": role[r["label"]]})

    out = ROOT / cfg["splits_dir"]
    out.mkdir(exist_ok=True)
    for f in out.glob("*.csv"):
        f.unlink()
    write(out / "manifest.csv", manifest, ["path", "label", "split", "domain", "query"])

    train = {lab: [r for r in manifest if r["label"] == lab and r["split"] == "train"] for lab in known}
    cap = min(len(v) for v in train.values())
    ks = sorted(cfg["fewshot_k"])
    if ks[-1] > cap:
        raise SystemExit(f"k={ks[-1]} > smallest train pool ({cap})")
    for s in cfg["seeds"]:
        order = {lab: random.Random(f"{s}-{lab}").sample(v, len(v)) for lab, v in train.items()}
        for k in ks + ["all"]:
            n = cap if k == "all" else k
            write(out / f"fewshot_k{k}_s{s}.csv", [r for lab in known for r in order[lab][:n]], ["path", "label"])

    cnt = Counter((r["label"], r["split"]) for r in manifest)
    splits = ["train", "val", "test", "spare"] + sorted(set(role.values()) & {r["split"] for r in manifest})
    brand = Counter(r["split"] for r in manifest
                    if r["label"] == "jipai" and any(b.lower() in r["query"].lower() for b in BRAND_WORDS))
    lines = [f"{'class':12s}" + "".join(f"{s:>10s}" for s in splits) + f"{'domains':>9s}"]
    for lab in sorted({r["label"] for r in manifest}, key=lambda l: (l not in known, l)):
        nd = len({r["domain"] for r in manifest if r["label"] == lab})
        lines.append(f"{lab:12s}" + "".join(f"{cnt[(lab, s)]:10d}" for s in splits) + f"{nd:9d}")
    lines += ["", f"balanced kall = {cap} per class (smallest train pool)",
              f"jipai brand-query images (豪大大 / HOT-STAR) by split: {dict(brand)}"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
