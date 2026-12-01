"""CLIP features, L2-normalised. Image features are cached per path in cache/clip/images.npz."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ROOT
from .data import ImageList
from .models import CLIP_ARCH, CLIP_WEIGHTS, get_device, load_clip

CACHE = ROOT / "cache" / "clip" / f"images_{CLIP_ARCH}_{CLIP_WEIGHTS}.npz"
_clip = None


def _get():
    global _clip
    if _clip is None:
        _clip = load_clip()
    return _clip


def _load_cache() -> dict:
    if not CACHE.exists():
        return {}
    z = np.load(CACHE, allow_pickle=False)
    return dict(zip(z["paths"].tolist(), z["feats"]))


@torch.no_grad()
def encode_images(paths: list[str], batch_size: int = 64) -> np.ndarray:
    """(N, 512) float32, rows in the order of paths (relative to data_root, as in splits/*.csv)."""
    cache = _load_cache()
    todo = [p for p in dict.fromkeys(paths) if p not in cache]
    if todo:
        model, preprocess, _ = _get()
        dev = get_device()
        dl = DataLoader(ImageList(todo, [0] * len(todo), preprocess), batch_size=batch_size, num_workers=0)
        for x, _, ps in dl:
            f = model.encode_image(x.to(dev)).float()
            f = (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()
            cache.update(zip(ps, f))
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        keys = list(cache)
        np.savez(CACHE, paths=np.array(keys), feats=np.stack([cache[k] for k in keys]).astype(np.float32))
    return np.stack([cache[p] for p in paths]).astype(np.float32)


@torch.no_grad()
def encode_texts(prompts: list[str]) -> np.ndarray:
    """(N, 512) float32, L2-normalised."""
    model, _, tok = _get()
    f = model.encode_text(tok(prompts).to(get_device())).float()
    return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()
