"""Datasets built only from splits/*.csv (never by scanning folders)."""
from __future__ import annotations

import csv
from typing import Optional, Union

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .config import cfg, classes, data_root, splits_dir

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet


def class_names() -> list[str]:
    """Known class keys in classes.yaml order; label_idx i <-> class_names()[i]."""
    return list(classes()["known"])


def split_table(split: str, k: Optional[Union[int, str]] = None, seed: Optional[int] = None):
    """(paths, label_idx) for a split. With k (5/10/20/50/"all") + seed: that few-shot train subset.
    Paths are relative to data_root, e.g. clean/jipai/jipai_<phash>.jpg. Unknown classes get label -1."""
    idx = {c: i for i, c in enumerate(class_names())}
    if k is not None:
        if split != "train" or seed is None:
            raise ValueError("k / seed only apply to split='train' and need both")
        rows = list(csv.DictReader(open(splits_dir() / f"fewshot_k{k}_s{seed}.csv", encoding="utf-8")))
    else:
        rows = [r for r in csv.DictReader(open(splits_dir() / "manifest.csv", encoding="utf-8")) if r["split"] == split]
        if not rows:
            raise ValueError(f"no rows for split={split!r} in manifest.csv")
    return [r["path"] for r in rows], [idx.get(r["label"], -1) for r in rows]


def eval_transform():
    s = cfg()["image_size"]
    return T.Compose([T.Resize(int(s * 256 / 224)), T.CenterCrop(s), T.ToTensor(), T.Normalize(MEAN, STD)])


def train_transform():
    s = cfg()["image_size"]
    return T.Compose([T.RandomResizedCrop(s, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.ToTensor(), T.Normalize(MEAN, STD)])


class ImageList(Dataset):
    """Yields (image_tensor, label_idx, path)."""

    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform
        self.root = data_root()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.root / self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.labels[i], self.paths[i]


def load_split(split: str, k: Optional[Union[int, str]] = None, seed: Optional[int] = None,
               train_aug: bool = False, transform=None) -> Dataset:
    """split in {train, val, test, spare, unknown_A, unknown_B}. transform overrides the default
    (e.g. pass CLIP's preprocess)."""
    paths, labels = split_table(split, k, seed)
    tf = transform or (train_transform() if train_aug else eval_transform())
    return ImageList(paths, labels, tf)
