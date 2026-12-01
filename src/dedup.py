"""Clean raw crawled images: drop unreadable / small / banner-shaped / video-thumbnail images,
then remove near-duplicates (pHash) within and across classes.

Usage:
    python src/dedup.py                 # all classes found in data/raw
    python src/dedup.py --role known    # only known classes from classes.yaml
Output (data/clean is rebuilt from scratch every run):
    data/clean/<class>/<class>_0001.jpg   RGB JPEG, longest side <= --max-side
    data/clean/clean_meta.csv             path,label,query,image_url,domain,phash,width,height
    data/clean/dedup_report.csv           every dropped raw image + reason
Rules:
    - short side < config.min_side                         -> too_small
    - aspect ratio > --max-aspect (long/short)             -> bad_aspect (banners, collages strips)
    - domain in THUMB_DOMAINS (video thumbnails, text)     -> thumbnail
    - pHash distance <= config.dedup_hamming, same class   -> keep the largest image, others dup_within
    - pHash duplicate across different classes             -> drop every copy (label conflict) dup_cross
"""
import argparse
import csv
import shutil
from pathlib import Path

import imagehash
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
THUMB_DOMAINS = ["ytimg.com", "youtube.com"]


def load_cfg():
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    classes = yaml.safe_load(open(ROOT / "classes.yaml", encoding="utf-8"))
    return cfg, classes


def scan(raw_dir: Path, label: str, min_side: int, max_aspect: float):
    """Return (kept candidates, dropped) for one class."""
    kept, dropped = [], []
    rows = list(csv.DictReader(open(raw_dir / "meta.csv", encoding="utf-8")))
    for r in rows:
        f = raw_dir / r["filename"]
        base = {"label": label, "raw": str(f.relative_to(ROOT)), "query": r["query"],
                "image_url": r["image_url"], "domain": r["domain"]}
        if any(t in r["domain"] for t in THUMB_DOMAINS):
            dropped.append({**base, "reason": "thumbnail"})
            continue
        try:
            with Image.open(f) as im:
                im = im.convert("RGB")
                w, h = im.size
                if min(w, h) < min_side:
                    dropped.append({**base, "reason": "too_small"})
                    continue
                if max(w, h) / min(w, h) > max_aspect:
                    dropped.append({**base, "reason": "bad_aspect"})
                    continue
                ph = imagehash.phash(im)
        except Exception:
            dropped.append({**base, "reason": "unreadable"})
            continue
        kept.append({**base, "phash": ph, "width": w, "height": h})
    return kept, dropped


def load_screen(thr):
    """{label: [(hash bits, decision)]} from labels/screen_*.csv; any 'no' wins over 'ok'."""
    out = {}
    for f in sorted((ROOT / "labels").glob("screen_*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            bits = imagehash.hex_to_hash(r["phash"]).hash.flatten()
            out.setdefault(r["label"], []).append((bits, r["decision"]))
    return out


def screen_decision(item, screen, thr):
    hits = [d for b, d in screen.get(item["label"], []) if (b != item["phash"].hash.flatten()).sum() <= thr]
    return "no" if "no" in hits else ("ok" if "ok" in hits else "")


def find_groups(items, thr):
    """Union-find over items whose pHash Hamming distance <= thr."""
    bits = np.array([it["phash"].hash.flatten() for it in items], dtype=bool)
    n = len(items)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        d = (bits[i + 1:] != bits[i]).sum(axis=1)
        for j in np.nonzero(d <= thr)[0] + i + 1:
            ri, rj = root(i), root(int(j))
            if ri != rj:
                parent[rj] = ri
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["known", "unknown_A", "unknown_B", "all"], default="all")
    ap.add_argument("--max-aspect", type=float, default=2.5)
    ap.add_argument("--max-side", type=int, default=512)
    a = ap.parse_args()
    cfg, classes = load_cfg()
    data = ROOT / cfg["data_root"]
    roles = ["known", "unknown_A", "unknown_B"] if a.role == "all" else [a.role]
    labels = [k for r in roles for k in (classes.get(r) or {}) if (data / "raw" / k / "meta.csv").exists()]

    items, dropped = [], []
    for lab in labels:
        k, d = scan(data / "raw" / lab, lab, cfg["min_side"], a.max_aspect)
        items += k
        dropped += d

    keep = []
    for g in find_groups(items, cfg["dedup_hamming"]):
        members = [items[i] for i in g]
        if len({m["label"] for m in members}) > 1:
            dropped += [{**m, "reason": "dup_cross"} for m in members]
            continue
        members.sort(key=lambda m: m["width"] * m["height"], reverse=True)
        keep.append(members[0])
        dropped += [{**m, "reason": "dup_within"} for m in members[1:]]

    screen = load_screen(cfg["dedup_hamming"])
    final = []
    for m in keep:
        m["screen"] = screen_decision(m, screen, cfg["dedup_hamming"])
        if m["screen"] == "no":
            dropped.append({**m, "reason": "rejected"})
        else:
            final.append(m)
    keep = final

    clean = data / "clean"
    if clean.exists():
        shutil.rmtree(clean)
    clean.mkdir(parents=True)
    out_rows = []
    for lab in labels:
        mine = sorted((m for m in keep if m["label"] == lab), key=lambda m: m["raw"])
        (clean / lab).mkdir()
        for m in mine:
            rel = Path(lab) / f"{lab}_{m['phash']}.jpg"
            with Image.open(ROOT / m["raw"]) as im:
                im = im.convert("RGB")
                im.thumbnail((a.max_side, a.max_side))
                im.save(clean / rel, quality=92)
            out_rows.append({"path": str(Path("clean") / rel), "label": lab, "query": m["query"],
                             "image_url": m["image_url"], "domain": m["domain"], "phash": str(m["phash"]),
                             "width": m["width"], "height": m["height"], "screen": m["screen"]})

    with open(clean / "clean_meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    with open(clean / "dedup_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["label", "raw", "reason", "query", "image_url", "domain"], extrasaction="ignore")
        w.writeheader()
        w.writerows(dropped)

    reasons = sorted({d["reason"] for d in dropped})
    print(f"{'class':12s} {'raw':>5s} {'clean':>6s} {'':8s} " + "  ".join(f"{r:>10s}" for r in reasons))
    for lab in labels:
        raw = sum(1 for x in items if x["label"] == lab) + sum(1 for d in dropped if d["label"] == lab and d["reason"] in ("thumbnail", "too_small", "bad_aspect", "unreadable"))
        n = sum(1 for r in out_rows if r["label"] == lab)
        cnt = [sum(1 for d in dropped if d["label"] == lab and d["reason"] == r) for r in reasons]
        n_ok = sum(1 for r in out_rows if r["label"] == lab and r["screen"] == "ok")
        print(f"{lab:12s} {raw:5d} {n:6d} ok={n_ok:<4d} " + "  ".join(f"{c:10d}" for c in cnt))


if __name__ == "__main__":
    main()
