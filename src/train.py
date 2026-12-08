"""RQ1 CNN line: train Baseline (ResNet-18 from scratch) or ResNet-50 (ImageNet fine-tune) on a few-shot split.

Usage:
    python src/train.py --model resnet50 --k 10 --seed 1
    python src/train.py --model baseline --k all --seed 0
    python src/train.py --model resnet50 --k all --seed 0 --export outputs/resnet50_full   # handoff model
    python src/train.py --model resnet50 --k all --seed 0 --epochs 1 --smoke                # quick check
Output:
    ckpt/rq1_<model>_k<k>_s<seed>.pt            {"arch", "state_dict", "classes", "args", "best_epoch", "val_acc"}
    results/rq1_<model>_k<k>_s<seed>.json       test metrics via common.save_result (val acc in extra)
    --export DIR: DIR/model.pt, DIR/logits.npy, DIR/preds.csv (path,split,label,pred,conf) for val + test
                  (+ unknown_A / unknown_B if they exist in the manifest; label = -1)
Rules (PLAN.md 模型與實驗規格):
    - model selection on val only: the epoch with the best val acc is used for test.
    - small k: epochs are raised so every run gets at least --min-steps optimizer steps.
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_resnet, class_names, get_device, load_split, save_result  # noqa: E402
from common.config import ROOT  # noqa: E402
from common.data import eval_transform, split_table  # noqa: E402
from common.config import data_root  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import Dataset, TensorDataset  # noqa: E402

TRAIN_SHORT = 320  # train images are decoded once and kept in RAM at this short side (>= 224 crop)


def _decode(path, short=None):
    with Image.open(data_root() / path) as im:
        im = im.convert("RGB")
        if short and min(im.size) > short:
            r = short / min(im.size)
            im = im.resize((round(im.width * r), round(im.height * r)), Image.BICUBIC)
        im.load()
        return im


class RamTrain(Dataset):
    """Train split decoded once into RAM (pre-shrunk); augmentation runs on the small image."""

    def __init__(self, ds):
        self.ims = [_decode(p, TRAIN_SHORT) for p in ds.paths]
        self.labels, self.paths, self.tf = ds.labels, ds.paths, ds.transform

    def __len__(self):
        return len(self.ims)

    def __getitem__(self, i):
        return self.tf(self.ims[i]), self.labels[i], self.paths[i]


def eval_tensors(split):
    """Deterministic eval inputs (exact eval_transform), computed once and cached on disk for all runs."""
    f = ROOT / "cache" / "eval" / f"{split}.pt"
    paths, labels = split_table(split)
    if f.exists():
        d = torch.load(f)
        if d["paths"] == paths:
            return d
    tf = eval_transform()
    d = {"x": torch.stack([tf(_decode(p)) for p in paths]).half(), "y": torch.tensor(labels), "paths": paths}
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(d, f)
    return d


def eval_loader(split, bs=64):
    d = eval_tensors(split)
    ds = TensorDataset(d["x"], d["y"], torch.arange(len(d["paths"])))
    ds.paths = d["paths"]
    return DataLoader(ds, batch_size=bs)

PRESETS = {
    # arch, pretrained, default epochs
    "resnet50": ("resnet50", True, 30),
    "baseline": ("resnet18", False, 100),
}


def parse_k(v):
    return v if v == "all" else int(v)


def make_optimizer(model, kind):
    if kind == "resnet50":  # SGD, lr 0.01 head / 0.001 backbone
        head = list(model.fc.parameters())
        ids = {id(p) for p in head}
        body = [p for p in model.parameters() if id(p) not in ids]
        return torch.optim.SGD([{"params": body, "lr": 1e-3}, {"params": head, "lr": 1e-2}],
                               momentum=0.9, weight_decay=1e-4)
    return torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)


@torch.no_grad()
def predict(model, loader, dev, amp):
    model.eval()
    logits, labels, paths = [], [], []
    for x, y, p in loader:
        if torch.is_tensor(p):  # cached eval tensors carry indices instead of paths
            p = [loader.dataset.paths[i] for i in p.tolist()]
        with torch.autocast(dev.type, enabled=amp):
            out = model(x.to(dev, non_blocking=True).float())
        logits.append(out.float().cpu())
        labels += list(y.tolist() if torch.is_tensor(y) else y)
        paths += list(p)
    return torch.cat(logits).numpy(), np.array(labels), paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(PRESETS), required=True)
    ap.add_argument("--k", type=parse_k, default="all", help="5/10/20/50/all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, help="default: 30 for resnet50, 100 for baseline")
    ap.add_argument("--min-steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0, help="0 is fastest: images are cached in RAM")
    ap.add_argument("--export", help="also write model.pt / logits.npy / preds.csv to this dir")
    ap.add_argument("--smoke", action="store_true", help="tiny run; writes nothing to results/")
    a = ap.parse_args()

    arch, pretrained, default_epochs = PRESETS[a.model]
    exp = f"rq1_{a.model}_k{a.k}_s{a.seed}"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = get_device()
    # AMP only pays off with tensor cores; on GTX 16xx (no tensor cores) fp16 is ~3.5x SLOWER than fp32
    amp = dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 7 and "GTX 16" not in torch.cuda.get_device_name()
    torch.backends.cudnn.benchmark = dev.type == "cuda"
    pin = dev.type == "cuda"

    t_load = time.time()
    train_ds = RamTrain(load_split("train", k=a.k, seed=a.seed, train_aug=True))
    g = torch.Generator().manual_seed(a.seed)
    train_dl = DataLoader(train_ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, pin_memory=pin,
                          generator=g, persistent_workers=a.workers > 0)
    val_dl = eval_loader("val")

    steps_per_epoch = math.ceil(len(train_ds) / a.bs)
    epochs = a.epochs or default_epochs
    if not a.smoke:
        epochs = max(epochs, math.ceil(a.min_steps / steps_per_epoch))
    total = epochs * steps_per_epoch
    eval_every = math.ceil(epochs / 30)

    model = build_resnet(arch, pretrained=pretrained).to(dev)
    opt = make_optimizer(model, a.model)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[gr["lr"] for gr in opt.param_groups], total_steps=total, pct_start=0.05,
        anneal_strategy="cos", div_factor=10, final_div_factor=100)
    scaler = torch.amp.GradScaler(enabled=amp)
    loss_fn = nn.CrossEntropyLoss()
    print(f"{exp}: {len(train_ds)} train imgs, {epochs} epochs x {steps_per_epoch} steps on {dev} "
          f"(data loaded in {time.time() - t_load:.0f}s)", flush=True)
    best = (-1.0, 0, None)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        run = 0.0
        for x, y, _ in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, enabled=amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item() * len(y)
        if ep % eval_every and ep != epochs:  # small k = many tiny epochs; validate at most ~30 times per run
            continue
        lg, yv, _ = predict(model, val_dl, dev, amp)
        acc = float((lg.argmax(1) == yv).mean())
        if acc > best[0]:
            best = (acc, ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"  ep {ep:3d}  loss {run / len(train_ds):.3f}  val {acc:.3f}  best {best[0]:.3f}@{best[1]}  "
              f"{time.time() - t0:.0f}s", flush=True)

    model.load_state_dict(best[2])
    lt, yt, _ = predict(model, eval_loader("test"), dev, amp)
    test_acc = float((lt.argmax(1) == yt).mean())
    print(f"{exp}: best val {best[0]:.3f} @ ep {best[1]}  ->  test {test_acc:.3f}  ({time.time() - t0:.0f}s)")
    if a.smoke:
        return

    ck = {"arch": arch, "state_dict": best[2], "classes": class_names(), "args": vars(a),
          "best_epoch": best[1], "val_acc": best[0]}
    (ROOT / "ckpt").mkdir(exist_ok=True)
    ckpt_path = ROOT / "ckpt" / f"{exp}.pt"
    torch.save(ck, ckpt_path)
    save_result(exp, a.model, a.k, a.seed, yt, lt.argmax(1),
                {"split": "test", "val_acc": best[0], "best_epoch": best[1], "epochs": epochs,
                 "n_train": len(train_ds), "ckpt_path": str(ckpt_path.relative_to(ROOT)),
                 "train_seconds": round(time.time() - t0)})

    if a.export:
        out = ROOT / a.export
        out.mkdir(parents=True, exist_ok=True)
        torch.save(ck, out / "model.pt")
        splits = ["val", "test"]
        for s in ("unknown_A", "unknown_B"):
            try:
                split_table(s)
                splits.append(s)
            except ValueError:
                pass
        all_logits, rows = [], []
        for s in splits:
            lg, yy, pp = predict(model, eval_loader(s), dev, amp)
            prob = torch.softmax(torch.from_numpy(lg), 1).numpy()
            all_logits.append(lg)
            rows += [{"path": p, "split": s, "label": int(y), "pred": int(pr.argmax()), "conf": f"{pr.max():.4f}"}
                     for p, y, pr in zip(pp, yy, prob)]
        np.save(out / "logits.npy", np.concatenate(all_logits).astype(np.float32))
        with open(out / "preds.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["path", "split", "label", "pred", "conf"])
            w.writeheader()
            w.writerows(rows)
        print(f"exported {len(rows)} rows ({', '.join(splits)}) -> {a.export}")


if __name__ == "__main__":
    main()
