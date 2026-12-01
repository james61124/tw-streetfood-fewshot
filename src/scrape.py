"""Crawl images for classes defined in classes.yaml.

Usage:
    python src/scrape.py jipai --per-query 100            # one class
    python src/scrape.py --role known --per-query 100     # all known classes
    python src/scrape.py --role known --engines bing,baidu
    python src/scrape.py --purge-blocked --role known     # delete already-downloaded stock-photo images
Notes:
    - Queries already present in a class's meta.csv are skipped (per engine), so re-running only crawls new queries.
    - Images from BLOCKED_DOMAINS (stock-photo sites, watermarks = shortcut risk) are never kept.
Output:
    data/raw/<class>/*.jpg
    data/raw/<class>/meta.csv   (filename, query, image_url, domain, engine)
"""
import argparse
import csv
import re
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import yaml
from icrawler import ImageDownloader
from icrawler.builtin import BaiduImageCrawler, BingImageCrawler

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["filename", "query", "image_url", "domain", "engine"]
BLOCKED_DOMAINS = [
    "alamy", "shutterstock", "dreamstime", "istockphoto", "gettyimages", "123rf",
    "depositphotos", "stock.adobe", "vecteezy", "bigstockphoto", "pond5", "freepik",
]
ENGINES = {"bing": BingImageCrawler, "baidu": BaiduImageCrawler}
_lock = threading.Lock()


def is_blocked(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return any(b in host for b in BLOCKED_DOMAINS)


def has_cjk(s: str) -> bool:
    return re.search(r"[一-鿿]", s) is not None


def load_classes():
    cfg = yaml.safe_load(open(ROOT / "classes.yaml", encoding="utf-8"))
    out = {}
    for role in ("known", "unknown_A", "unknown_B"):
        for key, c in (cfg.get(role) or {}).items():
            out[key] = {**c, "role": role}
    return out


def read_meta(meta: Path):
    if not meta.exists():
        return []
    rows = list(csv.DictReader(open(meta, encoding="utf-8")))
    for r in rows:
        r.setdefault("engine", "bing")
        if not r.get("engine"):
            r["engine"] = "bing"
    return rows


def write_meta(meta: Path, rows):
    with open(meta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def make_downloader(meta_path: Path, query: str, engine: str):
    class MetaDownloader(ImageDownloader):
        def download(self, task, default_ext, timeout=5, max_retry=3, overwrite=False, **kwargs):
            if is_blocked(task["file_url"]):
                task["success"] = False
                task["filename"] = None
                return
            return super().download(task, default_ext, timeout, max_retry, overwrite, **kwargs)

        def process_meta(self, task):
            if not task.get("success") or not task.get("filename"):
                return
            url = task["file_url"]
            with _lock:
                with open(meta_path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([task["filename"], query, url, urlparse(url).netloc, engine])
    return MetaDownloader


def crawl_class(key, c, per_query, engines):
    out_dir = ROOT / "data" / "raw" / key
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = out_dir / "meta.csv"
    write_meta(meta, read_meta(meta))  # normalise header (adds engine column)
    done = {(r["query"], r["engine"]) for r in read_meta(meta)}
    for engine in engines:
        for q in c["queries"]:
            if engine == "baidu" and not has_cjk(q):
                continue  # Baidu only for Chinese queries
            if (q, engine) in done:
                continue
            crawler = ENGINES[engine](
                downloader_cls=make_downloader(meta, q, engine),
                storage={"root_dir": str(out_dir)},
                log_level=40,
            )
            crawler.crawl(keyword=q, max_num=per_query, min_size=(224, 224), file_idx_offset="auto")
            time.sleep(8)  # avoid being rate-limited
    n = len(read_meta(meta))
    print(f"{key:12s} {c['zh']}\t{n} images")


def purge_class(key, remove_queries=()):
    out_dir = ROOT / "data" / "raw" / key
    meta = out_dir / "meta.csv"
    rows = read_meta(meta)
    keep, drop = [], []
    for r in rows:
        (drop if is_blocked(r["image_url"]) or r["query"] in remove_queries else keep).append(r)
    for r in drop:
        (out_dir / r["filename"]).unlink(missing_ok=True)
    write_meta(meta, keep)
    print(f"{key:12s} removed {len(drop):3d}, kept {len(keep)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("classes", nargs="*", help="class keys from classes.yaml")
    ap.add_argument("--role", choices=["known", "unknown_A", "unknown_B", "all"])
    ap.add_argument("--per-query", type=int, default=100)
    ap.add_argument("--engines", default="bing", help="comma list: bing,baidu")
    ap.add_argument("--purge-blocked", action="store_true",
                    help="delete downloaded images from blocked domains or from queries no longer in classes.yaml")
    a = ap.parse_args()
    classes = load_classes()
    if a.role:
        keys = [k for k, c in classes.items() if a.role == "all" or c["role"] == a.role]
    else:
        keys = a.classes
    for k in keys:
        if k not in classes:
            raise SystemExit(f"unknown class '{k}'. choices: {', '.join(classes)}")
        if a.purge_blocked:
            stale = {r["query"] for r in read_meta(ROOT / "data" / "raw" / k / "meta.csv")} - set(classes[k]["queries"])
            purge_class(k, stale)
        else:
            crawl_class(k, classes[k], a.per_query, a.engines.split(","))


if __name__ == "__main__":
    main()
