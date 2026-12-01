# tw-streetfood-fewshot

COMP/ELEC 576 final project: **recognizing visually confusable Taiwanese street foods from only a few photos.**

We compare how well three kinds of models learn 10 street-food classes when each class has only 5 / 10 / 20 / 50 / all training images. We also test whether the models can say "I don't know" for foods they were never trained on, and whether they look at the food or at the background.

| Question | What we measure | Owner |
| --- | --- | --- |
| **RQ1** (main) | Accuracy vs. images per class for a CNN from scratch, a fine-tuned ResNet-50 and a CLIP linear probe, plus CLIP zero-shot with names only vs. names + appearance descriptions | Hung-Chun (CNN), Liang-Yu (CLIP) |
| **RQ2** | Open-set rejection of unseen foods with MSP, Energy, CLIP max similarity and MCM | Ya-Chuan |
| **RQ3** | Confusion between look-alike pairs, Grad-CAM, background masking (shortcut check) | Chun-Pei |
| Stretch | Robustness to motion blur | Chun-Pei |

Team: Hung-Chun Chiu (hc122) · Chun-Pei Chen (cc323) · Liang-Yu Chen (lc200) · Ya-Chuan Hsu (yh167)

**Who does what, and in which order:** [PLAN.md](PLAN.md).

---

## 1. Getting started (do this first)

```bash
git clone https://github.com/james61124/tw-streetfood-fewshot
cd tw-streetfood-fewshot

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # NVIDIA GPU: first install torch from https://pytorch.org for your CUDA version
```

Then download the trained model. It is too big for git (94 MB), so it lives in the GitHub Release:

1. Open the repo's **Releases** page and download `model.pt` from release **v0**.
2. Put it at `outputs/resnet50_full/model.pt`.

Finally, run the acceptance test:

```bash
python examples/smoke_test.py
```

It checks the configs, splits, shared code, model and CLIP, and takes about a minute. The first run also downloads the CLIP weights (~350 MB). When it prints `ALL OK`, your setup is ready. If any line fails, tell Hung-Chun before you start.

The images (`data/clean/`, 130 MB) are already in the repo, so there is nothing else to download.

---

## 2. What is in the repo

```
classes.yaml            The 10 known classes, look-alike pairs, unknown classes and search keywords
config.yaml             Shared paths and parameters (image size, split sizes, k values, seeds)
requirements.txt
PLAN.md                 Work split, concrete tasks per person, timeline
LABELING.md             Rules for judging whether an image is usable (in Chinese)

src/
  common/               Shared interface. Everyone imports from here (see section 4)
    data.py               load_split, split_table, class_names, transforms
    models.py             get_device, build_resnet, load_resnet, load_clip
    clip_utils.py         encode_images (cached), encode_texts
    results.py            save_result, collect_results
    config.py             reads config.yaml / classes.yaml
  scrape.py             1. download images from Bing          -> data/raw/
  dedup.py              2. filter + remove duplicates         -> data/clean/
  review.py             3. HTML page for manual screening     -> labels/
  make_splits.py        4. train/val/test + few-shot subsets  -> splits/
  train.py              RQ1 CNN training (baseline / resnet50)

examples/
  smoke_test.py         Acceptance test for the handoff

data/
  raw/                  Original downloads (NOT in git, only on Hung-Chun's machine)
  clean/<class>/        Final images, named <class>_<pHash>.jpg
  clean/clean_meta.csv  One row per clean image: source URL, domain, query, pHash, screening result
  clean/dedup_report.csv  Every dropped image and why

labels/screen_James.csv Manual screening result (ok / no) for every image, keyed by pHash
splits/
  manifest.csv          Every image with its split: train / val / test / spare / unknown_A / unknown_B
  fewshot_k{K}_s{S}.csv Few-shot training subsets, K in 5,10,20,50,all and S in 0,1,2
  summary.txt           Image counts per class and split

outputs/resnet50_full/  Handoff model: model.pt (from the Release), logits.npy, preds.csv
results/                One JSON per experiment (see section 5)
prompts/                CLIP prompts (Liang-Yu)
figures/                Figures for the report and poster
```

Not in git: `data/raw/`, `.venv/`, `ckpt/` (training checkpoints), `cache/` (CLIP features), `review/` (generated review pages), `*.log`.

---

## 3. The dataset

| Class | Key | Look-alike | train | val | test |
| --- | --- | --- | --- | --- | --- |
| 雞排 fried chicken cutlet | `jipai` | yansuji | 173 | 20 | 50 |
| 鹽酥雞 popcorn chicken | `yansuji` | jipai | 94 | 20 | 50 |
| 地瓜球 sweet potato balls | `diguaqiu` | zhimaqiu | 90 | 20 | 50 |
| 芝麻球 sesame balls | `zhimaqiu` | diguaqiu | 107 | 20 | 50 |
| 肉圓 ba-wan | `bawan` | wagui | 206 | 20 | 50 |
| 碗粿 wa-gui | `wagui` | bawan | 81 | 20 | 50 |
| 滷肉飯 braised pork rice | `luroufan` | jiroufan | 122 | 20 | 50 |
| 雞肉飯 turkey rice | `jiroufan` | luroufan | 133 | 20 | 50 |
| 蚵仔煎 oyster omelette | `oajian` | — | 134 | 20 | 50 |
| 臭豆腐 stinky tofu (fried only) | `choudoufu` | — | 236 | 20 | 50 |

Label index = row order above, which is the order in `classes.yaml` (`class_names()` returns it).

**How it was built:**

1. **Scrape** (`scrape.py`): Bing only, 6–11 Chinese and English queries per class. Stock-photo sites are blocked because their watermarks would be a shortcut. Baidu was tried and dropped because it returned mainland variants of the dishes.
2. **Clean** (`dedup.py`): drops video thumbnails, images with a short side < 224 px, and aspect ratio > 2.5. Near-duplicates (pHash Hamming distance ≤ 6) keep only the largest copy; a duplicate across two classes drops every copy.
3. **Screen** (`review.py`): Hung-Chun checked all 3,299 images by hand using the rules in [LABELING.md](LABELING.md) and kept 2,081.
4. **Split** (`make_splits.py`):
   - Each class gets a fixed 20 val and 50 test images. The split seed is fixed at 576, so it never changes.
   - **Images from the same website always go to the same split**, so near-identical photos from one blog cannot leak from train into test.
   - `spare` (5 images) is overflow from that grouping. It is not used anywhere.
5. **Few-shot subsets**:
   - For seeds 0/1/2, draw k = 5/10/20/50 training images per class. `all` means 81 per class, the size of the smallest train pool, so every class has the same number.
   - The subsets are nested: k=5 ⊂ k=10 ⊂ … ⊂ all.

---

## 4. Using the shared code

Every script should get its data and models through `src/common`. Do not scan folders or hard-code class lists. The function signatures are frozen; if you need a change, ask Hung-Chun.

```python
import sys; sys.path.insert(0, "src")
from common import (class_names, load_split, split_table, get_device, build_resnet,
                    load_resnet, load_clip, encode_images, encode_texts, save_result, collect_results)

class_names()                       # ['jipai', 'yansuji', ...]; label_idx i <-> class_names()[i]

# Images as a torch Dataset yielding (image_tensor, label_idx, path)
test = load_split("test")
few = load_split("train", k=10, seed=1, train_aug=True)
unk = load_split("unknown_A")       # unknown classes have label -1 (once Ya-Chuan adds them)

# Only the list of paths and labels (no image loading), e.g. for CLIP
paths, labels = split_table("val")

# CLIP: L2-normalised 512-d features. Image features are cached in cache/clip/,
# so the second call is instant
img = encode_images(paths)
txt = encode_texts(["A photo of stinky tofu, a Taiwanese street food."])
pred = (img @ txt.T).argmax(1)

# Handoff ResNet-50
model = load_resnet("outputs/resnet50_full/model.pt")   # eval mode, on get_device() (cuda > mps > cpu)

# Save every experiment's result like this
save_result("rq1_clip_probe_k10_s1", "clip_probe", 10, 1, y_true, y_pred, extra={"C": 1.0})
df = collect_results()              # all results/*.json as one table
```

### Handoff model outputs (`outputs/resnet50_full/`)

| File | Contents |
| --- | --- |
| `model.pt` | ResNet-50 fine-tuned on `k=all, seed=0`. Download it from Release v0 and load it with `load_resnet()`. |
| `preds.csv` | `path,split,label,pred,conf` for every val and test image (val rows first) |
| `logits.npy` | `(700, 10)` raw logits, same row order as `preds.csv` |

Scores: val acc 0.880, **test acc 0.918**, macro-F1 0.918. Most errors are jipai ↔ yansuji and bawan ↔ wagui. This model is **frozen**: RQ2 and RQ3 must use it, so that all sections analyse the same model.

---

## 5. Running experiments and saving results

**Training CNNs (RQ1):**

```bash
python src/train.py --model resnet50 --k 10 --seed 1     # ImageNet ResNet-50, fine-tuned
python src/train.py --model baseline --k all --seed 0    # ResNet-18 trained from scratch
```

Each run writes `ckpt/<exp>.pt` (not in git) and `results/<exp>.json`. The best epoch is chosen on val, and test is evaluated once with it.

**Result files.** Every experiment saves exactly one `results/<exp>.json` through `save_result`. It contains `exp, method, k, seed, n, acc, macro_f1, per_class_acc`, plus anything you pass in `extra`. All figures are made from these files. Commit them.

Use these experiment names:

| Line | Pattern | Example |
| --- | --- | --- |
| RQ1 CNN | `rq1_{baseline,resnet50}_k{K}_s{S}` | `rq1_resnet50_k10_s1` |
| RQ1 CLIP | `rq1_clip_probe_k{K}_s{S}`, `rq1_clip_zs_{name,desc}` | `rq1_clip_zs_desc` |
| RQ2 | `rq2_{msp,energy,clipmax,mcm}` | `rq2_energy` |
| RQ3 / blur | `rq3_<what>`, `blur_<model>_<level>` | `rq3_mask_food_only` |

---

## 6. Ground rules

1. **Never tune on test.** Choose hyperparameters, prompts and thresholds on val (and unknown_A for RQ2). Look at test once, at the end.
2. **Do not change** `splits/`, `data/clean/`, `classes.yaml` known classes or the handoff model without talking to Hung-Chun. Every section depends on them.
3. Classes are defined only in `classes.yaml`, and paths only in `config.yaml`.
4. Experiments read images only through `splits/*.csv` (via `src/common`).
5. Work on a branch (`liangyu/clip`, `yachuan/ood`, `chunpei/rq3`, …) and merge into `main` with a pull request.
6. Commit code, `results/*.json`, small CSVs and figures. Do not commit checkpoints, CLIP caches or large binaries.
7. The images were scraped from the web for course research only. Keep the repo private and do not redistribute them.

---

## 7. Extending the dataset

This is only needed for the unknown classes (Ya-Chuan). The pipeline is the same one used for the known classes:

```bash
python src/scrape.py --role unknown_A        # downloads to data/raw/<class>/ using the queries in classes.yaml
python src/dedup.py                          # rebuilds data/clean/ (screening decisions are kept)
python src/review.py yutouqiu zhupai --new   # screening page with only unscreened images
#   open review/review_*.html in a browser; keys: Y = usable, N = not usable, ←/→ = move; then "匯出 CSV"
python src/review.py --merge ~/Downloads/labels_<you>_<page>.csv
python src/dedup.py && python src/make_splits.py
```

`make_splits.py` puts unknown classes into their own `unknown_A` / `unknown_B` split. **The known-class splits do not change**: the split is seeded and processes the known classes first. Check that with `git diff splits/` (only new rows should appear).

---

## 8. Status (2026-12-01)

| Item | Status |
| --- | --- |
| Known-class dataset (10 classes, 2,081 images) | ✅ Frozen |
| Splits and few-shot subsets | ✅ Frozen |
| `src/common/` shared interface | ✅ |
| Handoff ResNet-50 (`outputs/resnet50_full/`, Release v0) | ✅ test 0.918 |
| `examples/smoke_test.py` | ✅ passes |
| RQ1 CNN (30 runs) | ⏳ Hung-Chun |
| RQ1 CLIP | ⏳ Liang-Yu |
| Unknown classes + RQ2 | ⏳ Ya-Chuan (unknown_B classes still to decide) |
| RQ3 + blur | ⏳ Chun-Pei |

Next steps for each person: [PLAN.md](PLAN.md).
