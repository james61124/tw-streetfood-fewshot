from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(None)
def cfg() -> dict:
    return yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))


@lru_cache(None)
def classes() -> dict:
    return yaml.safe_load(open(ROOT / "classes.yaml", encoding="utf-8"))


def data_root() -> Path:
    return (ROOT / cfg()["data_root"]).resolve()


def splits_dir() -> Path:
    return ROOT / cfg()["splits_dir"]


def results_dir() -> Path:
    return ROOT / cfg()["results_dir"]
