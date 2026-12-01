# Project plan: tasks, deliverables, timeline

Last updated: 2026-12-01. For setup and the shared code, see [README.md](README.md).

## 1. How the work is split

The framework is done and frozen: the dataset, splits, `src/common/` and the handoff ResNet-50. The three work lines below depend **only on the framework, not on each other**, and each one becomes one section of the final report.

| Member | NetID | Work line | Uses | Report section |
| --- | --- | --- | --- | --- |
| Hung-Chun Chiu | hc122 | Framework, dataset, RQ1 CNN (baseline + ResNet-50), integration | — | Intro, Dataset, Method overview, RQ1 CNN, Conclusion, poster |
| Liang-Yu Chen | lc200 | RQ1 CLIP: zero-shot (name / name + description), linear probe | `split_table`, `encode_images`, `encode_texts` | RQ1 CLIP |
| Ya-Chuan Hsu | yh167 | RQ2 open-set: unknown-class data, 4 rejection scores, thresholds, ROC | handoff ResNet-50, `encode_*`, scrape/dedup/review | RQ2 |
| Chun-Pei Chen | cc323 | RQ3 shortcut analysis: confusion, Grad-CAM, masking; stretch: blur | handoff ResNet-50, `preds.csv` | RQ3, Robustness |

Rules that keep the lines independent:

- RQ2 and RQ3 use the **handoff model** (`outputs/resnet50_full/`), not the RQ1 runs. They can start today, and nobody waits for Hung-Chun's 30 trainings.
- Anyone who needs CLIP (Ya-Chuan, and Chun-Pei for blur) calls `encode_images` / `encode_texts` directly with a simple prompt such as `"A photo of {en}, a Taiwanese street food."` (`en` comes from `classes.yaml`). Nobody waits for Liang-Yu's final prompts. If Liang-Yu's prompts are ready before the end, you may switch to them and say so in the report.
- Ya-Chuan scrapes the unknown classes directly, using the same pipeline as the known classes.

## 2. Timeline

The deadlines below are relative. **Fill in real dates once we confirm the final report and poster due dates.**

```
Week 1 (now)   Everyone: run smoke_test.py -> ALL OK. Each line produces its first number (see "First step" below)
Week 2         Main experiments for each line
Week 3         Remaining experiments + figures. Results frozen at the end of week 3
                 ◇ Checkpoint: every line has its results/*.json and draft figures in main
Week 4         Each person writes their report section (1–1.5 pages + figures)
                 Hung-Chun merges the sections, writes the intro/dataset/conclusion, makes the poster
                 ◇ Checkpoint: full report draft -> everyone reviews -> submit
```

If you are blocked for more than a day, tell the group chat. Do not silently wait.

## 3. Tasks per person

Each list is in order. "Done" means the files are merged into `main`.

### Hung-Chun: framework + RQ1 CNN + integration

Done:
- [x] Dataset: scrape, clean, screen 3,299 images by hand, freeze 2,081
- [x] `make_splits.py`: fixed val/test, nested few-shot subsets
- [x] `src/common/`, `train.py`, `examples/smoke_test.py`
- [x] Handoff ResNet-50 (test 0.918) and Release v0

To do:
- [ ] Speed up data loading in `train.py`. It is CPU-bound on Windows: 19 min per full run, about 9 s of GPU work per epoch.
- [ ] Run the 30 RQ1 CNN trainings: `{baseline, resnet50} × k ∈ {5,10,20,50,all} × seed ∈ {0,1,2}` → `results/rq1_{model}_k{K}_s{S}.json`
- [ ] **Main RQ1 figure**: accuracy vs. k (mean ± std over seeds) for baseline, ResNet-50 and CLIP probe, with the two CLIP zero-shot lines as horizontal references. It is built only from `results/*.json` and Liang-Yu's results.
- [ ] Per-pair accuracy vs. k for the 4 look-alike pairs
- [ ] Report: introduction, dataset section (pipeline, counts, screening, domain-grouped split, limitations such as a single annotator and web images), RQ1 CNN, conclusion. Integrate all sections.
- [ ] Poster, plus an overview figure of the pipeline

### Liang-Yu: RQ1 CLIP

Goal: show how CLIP compares with the CNNs when data is scarce, and whether adding appearance descriptions to the prompt helps.

1. **Features.** Run `encode_images` on every train/val/test path once. It is cached, so it takes about 1 minute on a GPU.
2. **Zero-shot, name only** → `src/clip_zeroshot.py`
   - Write `prompts/names.json` with several name variants per class: English (`en` in classes.yaml), pinyin (`ji pai`), Chinese (`雞排`).
   - Template: `"A photo of {name}, a Taiwanese street food."`
   - Pick the best variant **on val**. Then report it on test as `rq1_clip_zs_name`. Also save the val accuracy of every variant in `extra`.
   - Expect Chinese to work poorly: the OpenAI CLIP text encoder is mostly English.
3. **Zero-shot, name + appearance** → `prompts/descriptions.json`
   - One description per class: colour, shape, surface texture and typical serving style. Example for wa-gui: "a smooth beige rice cake steamed in a small bowl, topped with minced pork and egg yolk".
   - Iterate on val only. Report on test as `rq1_clip_zs_desc`.
   - Optionally, average the embeddings of several prompts per class (prompt ensembling).
4. **Linear probe** → `src/clip_probe.py`
   - sklearn `LogisticRegression` on frozen image features, trained on `split_table("train", k, seed)`.
   - Search `C ∈ {0.01, 0.1, 1, 10, 100}` on val, then refit with the best C and evaluate on test.
   - 5 k values × 3 seeds = 15 runs → `rq1_clip_probe_k{K}_s{S}`
5. **Analysis and figures:**
   - Per-class accuracy, name vs. name + description: a bar chart showing which classes the descriptions help, especially the look-alike pairs.
   - 2–3 example images where the description fixed a mistake, and 1–2 where it made things worse.
6. **Report section RQ1 CLIP:** method (prompts, probe setup), results and the description analysis. Give your numbers to Hung-Chun for the main RQ1 figure.

Deliverables: `src/clip_zeroshot.py`, `src/clip_probe.py`, `prompts/*.json`, 17 result JSONs, figures in `figures/rq1_clip/`.

### Ya-Chuan: RQ2 open-set rejection

Goal: when the model sees a food it was never trained on, can a score tell it apart from known foods?

1. **Unknown-class data** (see README section 7):
   - `unknown_A` (used to pick thresholds): 芋頭球 fried taro balls (looks like 地瓜球) and 豬排 pork chop (looks like 雞排). These are already in `classes.yaml`.
   - `unknown_B` (final test): decide 2 classes. The draft is 豬血糕 and 甜不辣. Prefer at least one that looks like a known class. Update `classes.yaml`.
   - About 50 usable images per class: scrape, dedup, screen with `review.py` following LABELING.md, then `make_splits.py`. Check that `git diff splits/` shows only new rows.
2. **Scores** → `src/ood.py`. For every image in `test`, `unknown_A`, `unknown_B` and `val`:
   - **MSP** = max softmax and **Energy** = logsumexp(logits), from `load_resnet("outputs/resnet50_full/model.pt")`
   - **CLIP max similarity** = max cosine between the image and the 10 class-text embeddings
   - **MCM** = max of softmax(cosine / T), with T = 1 as in the paper; optionally also try a few T on val + unknown_A
   - Use a simple text prompt for CLIP (see section 1). Switch to Liang-Yu's prompts only if they are ready before week 3.
3. **Threshold.** On known `val` + `unknown_A`, choose the threshold that accepts 95% of known images. Freeze it.
4. **Evaluate** on known `test` + `unknown_B`. For each score, report:
   - AUROC
   - FPR at 95% TPR
   - known-class accuracy at the threshold (with rejected known images counted as wrong)
   - share of unknown images wrongly accepted

   Save as `rq2_{msp,energy,clipmax,mcm}`.
5. **Figures:** ROC curves for the 4 scores, score histograms (known vs. unknown), and examples of unknown images accepted with high confidence (e.g. taro balls predicted as sweet potato balls).
6. **Report section RQ2:** setup (data, scores, threshold protocol), results table, figures and failure analysis.

Deliverables: unknown images in `data/clean/` + `classes.yaml` + `labels/` + `splits/`, `src/ood.py`, 4 result JSONs, figures in `figures/rq2/`.

### Chun-Pei: RQ3 shortcut analysis + blur

Goal: find out what the model gets wrong and whether it looks at the food or at the background, container or text.

1. **Confusion matrix** from `outputs/resnet50_full/preds.csv` (split = test). Report the confusion rate within each of the 4 look-alike pairs, plus the biggest off-pair confusions. Already visible: stinky tofu → popcorn chicken, ba-wan → oyster omelette.
2. **Grad-CAM** → `src/gradcam.py`, using `pytorch-grad-cam` with target layer `model.layer4[-1]` on the handoff model.
   - For each pair, take 5–10 correctly classified and 5–10 misclassified test images.
   - Save overlays to `figures/rq3/gradcam/`.
3. **Manual coding.** Label each heat map as **food / background / both**, with a short note if it focuses on a container, text or a hand. Save as `labels/gradcam_cc323.csv`.
   - Report the proportions for correct vs. wrong predictions.
   - You are the only annotator, so say so in the report.
4. **Background masking** → `src/masking.py`
   - Remove the background with `rembg` and fill the masked area with grey (128,128,128).
   - Evaluate the handoff model on 3 versions of the test set: original / food only / background only.
   - Spot-check 30 masks first. If more than 20% are bad, skip this step and rely on Grad-CAM.
   - Specific hypotheses to check:
     - wa-gui is recognized by its steaming bowl
     - jipai by brand-name paper bags
   - Save as `rq3_mask_{orig,food_only,bg_only}`.
5. **Stretch: motion blur** → `src/blur.py`. Apply motion-blur kernels of increasing size (e.g. 0/5/9/15/25 px) to test images. Evaluate the handoff ResNet-50 and CLIP zero-shot with a simple prompt. Save as `blur_{resnet50,clipzs}_{size}`, plus a figure of accuracy vs. blur size.
6. **Report sections RQ3 and Robustness:** confusion analysis, Grad-CAM proportions with example figures, masking results and the blur curve.

Deliverables: `src/gradcam.py`, `src/masking.py`, `src/blur.py`, `labels/gradcam_cc323.csv`, result JSONs, figures in `figures/rq3/`.

### First step for each person (this week)

| Who | First concrete output |
| --- | --- |
| Liang-Yu | Features for all images + the name-only zero-shot accuracy on val |
| Ya-Chuan | MSP and Energy on handoff `val` vs. a first scrape of 芋頭球 / 豬排 (even ~30 unscreened images is fine to start) |
| Chun-Pei | The test confusion matrix + Grad-CAM overlays for 5 images of one pair |

Post the number or figure in the group chat once you have it.

## 4. Shared specs

**RQ1 training** (`train.py`; hyperparameters are fixed, only epochs are chosen on val):

| Method | Model | Optimizer | Schedule |
| --- | --- | --- | --- |
| Baseline | ResNet-18, random init | AdamW, lr 1e-3, wd 1e-4 | 100 epochs, one-cycle cosine |
| ResNet-50 | torchvision ImageNet weights, new fc | SGD momentum 0.9, lr 1e-3 backbone / 1e-2 head, wd 1e-4 | 30 epochs, one-cycle cosine |
| CLIP probe | ViT-B/32 (OpenAI) frozen features | sklearn LogisticRegression, C chosen on val | — |
| CLIP zero-shot | ViT-B/32 text encoder | — | — |

Common to all methods:
- Input 224×224.
- Train augmentation: RandomResizedCrop(0.5–1), horizontal flip, ColorJitter.
- Batch size 32.
- Every run gets at least 300 optimizer steps, so small k means more epochs.
- Test uses the best-val epoch.

**RQ2 protocol:** pick thresholds on known val + unknown_A at 95% known acceptance, then evaluate once on known test + unknown_B.

**RQ3 model:** the handoff ResNet-50 (`k=all`, seed 0).

**Report:** about 8 pages total. Each line writes 1–1.5 pages + 1–2 figures, in English, in LaTeX (same template as the proposal). Put your section in `report/sections/<name>.tex`.

## 5. Changes from the proposal (mention them in the report)

- **Single annotator:** Hung-Chun screened all images alone, so there is no inter-annotator agreement number. Grad-CAM coding is also done by one person.
- Stinky tofu: only the fried variant is included.
- **Images:** Bing images only. Stock-photo sites and Baidu are excluded.
- **Splits:** grouped by source domain to prevent near-duplicate leakage.
- `all` in RQ1 means 81 images per class (balanced), not every available image.

## 6. Risks

| Risk | Signal | Fallback |
| --- | --- | --- |
| Too few unknown images | < 30 usable per class | Use 1 class per set, or pick a class with more images |
| CLIP does not know the dish names | Name-only zero-shot near chance | Report it honestly; it makes the description effect larger |
| Few-shot runs unstable | Seeds differ by > 15 points at k = 5 | Add seeds 3 and 4 for k ≤ 10 |
| Background removal fails | > 20% bad masks in a spot check | Drop masking and rely on Grad-CAM |
| Training too slow | RQ1 not done by end of week 2 | Fewer baseline epochs, or run on the lab GPU in parallel |

## 7. Open decisions

- [ ] Final report and poster due dates. This sets the real timeline.
- [ ] unknown_B classes (Ya-Chuan, week 1)
- [ ] Add all 4 members to the GitHub repo (Hung-Chun)
