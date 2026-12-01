# 台灣小吃專案：里程碑與規格

最後更新：2026-12-01

## 總覽

先把資料集做好，再一次跑完 RQ1 的所有訓練，RQ2、RQ3 只拿 RQ1 存下的模型和特徵做推論。整個專案的關鍵路徑是「資料集定版」：它卡住後面所有東西，所以第一週全員投入資料。

| 項目 | 內容 |
| --- | --- |
| RQ1（主軸） | 每類 5/10/20/50/全部張時，Baseline CNN、ResNet-50 fine-tune、CLIP linear probe 的準確率曲線，加兩條 CLIP zero-shot 參考線 |
| RQ2（推論） | 用 MSP、Energy、CLIP 最高相似度、MCM 判斷「無法確認」，拿外觀相近的陌生小吃測試 |
| RQ3（推論） | Confusion matrix、Grad-CAM 人工分類、選做背景遮蔽 |
| Stretch | 對測試圖加 motion blur 看準確率掉多少 |
| 範圍外 | 手機實拍資料集、多食物混雜分類、做成 app |

### 分工：一個 framework + 三條平行工作線

原則：三條線之間不互相依賴，只依賴 Hung-Chun 交出的介面（檔案格式 + `src/common/`）。每條線剛好對應報告的一個章節。

| 組員 | NetID | 工作線 | 需要（輸入） | 交出（輸出）＝ 報告章節 |
| --- | --- | --- | --- | --- |
| Hung-Chun Chiu | hc122 | Framework、已知類別資料集、RQ1 CNN 線（Baseline + ResNet-50 少樣本） | 無 | 介面、資料集、ResNet checkpoint + logits；Dataset 章節、RQ1 CNN 曲線、整合報告與海報 |
| Liang-Yu Chen | lc200 | RQ1 CLIP 線：特徵、zero-shot（菜名 / 菜名＋外觀）、linear probe | `splits/`、`clip_utils` | CLIP results json、`prompts/`；RQ1 CLIP 曲線與「外觀描述效果」分析 |
| Ya-Chuan Hsu | yh167 | RQ2 open-set：陌生類別 A/B 爬圖清理、四種分數、門檻、ROC | `splits/`、ResNet logits、`clip_utils`、`scrape.py`/`dedup.py` | RQ2 整節 |
| Chun-Pei Chen | cc323 | RQ3：confusion matrix、Grad-CAM、人工分類、背景遮蔽；stretch：blur | `splits/`、ResNet checkpoint | RQ3 整節 + robustness 小節 |

- RQ2 的 CLIP 分數由 Ya-Chuan 自己用 `clip_utils` 算，不等 Liang-Yu。
- 陌生類別的資料由 Ya-Chuan 自己爬，Hung-Chun 只負責已知類別。
- 資料集的人工標註全部由 Hung-Chun 一人完成（已完成），組員不用參與。報告中照實寫「單一標註者」，不報一致率。

## 開工準備

第一天的目標是四個人都能從同一個 repo、同一份資料路徑跑起來。程式和整理好的圖（`data/clean/`，約 130 MB）都放 GitHub private repo；原始爬圖和模型權重不進 git，權重放共用雲端硬碟。

**環境**：Python 3.11、PyTorch + torchvision、`open_clip_torch`（或 OpenAI `clip`）、scikit-learn、`pytorch-grad-cam`、`imagehash`、`rembg`、pandas、matplotlib。算力用 Colab 或學校 cluster 的單張 GPU。

**Repo 結構**

```
tw-food/
  data/
    raw/<class>/   # 爬下來的原圖（不進 git）
    clean/<class>/ # 去重、人工檢查後（進 git）
    unknown/<A|B>/<class>/
  splits/          # manifest.csv、fewshot_k{5,10,20,50}_s{0,1,2}.csv
  src/
    scrape.py  dedup.py  make_splits.py
    train.py       # baseline / resnet50
    clip_feats.py  linear_probe.py  zeroshot.py
    ood.py  gradcam.py  masking.py  blur.py
  prompts/         # names.json、descriptions.json
  results/         # 每次實驗一個 json，彙整成 csv
  figures/
  config.yaml
```

**第一天清單**

- [x] 開 GitHub repo（james61124/tw-streetfood-fewshot，private）
- [ ] 四人都加進 repo
- [ ] 每個人在 Colab 跑通 `import torch, open_clip`，載入 ResNet-50 與 CLIP ViT-B/32
- [ ] 定案類別名單（見「資料規格」）
- [ ] 確認期末海報與報告的繳交日

## 介面與交接（v0）

資料集已經定版（2026-12-01），v0 直接用正式資料，不需要之後再換資料重跑。**v0 交接條件 = 下面 5 項全部完成。**

| # | 交付物 | 內容 | 誰會用 |
| --- | --- | --- | --- |
| 1 | `classes.yaml`、`config.yaml` | 類別、關鍵字、共用路徑與參數（已完成） | 全員 |
| 2 | `splits/manifest.csv`、`splits/fewshot_k{5,10,20,50,all}_s{0,1,2}.csv` | 固定的 train/val/test 與少樣本子集（已完成） | 全員 |
| 3 | `src/common/` | 見下方函式介面（已完成） | 全員 |
| 4 | `outputs/resnet50_full/` | `model.pt`（GitHub Release 下載）、`logits.npy`、`preds.csv`（val + test 每張圖）（已完成：test 0.918） | Ya-Chuan、Chun-Pei |
| 5 | `examples/smoke_test.py` | 一支腳本把 1–4 全部呼叫一次並通過（已完成） | 全員（驗收用） |

**`src/common/` 函式介面**（簽名先凍結，內部可以改）

```python
# data.py
load_split(split, k=None, seed=None, train_aug=False, transform=None) -> Dataset
    # split ∈ {"train", "val", "test", "spare", "unknown_A", "unknown_B"}；回傳 (image_tensor, label_idx, path)
    # k ∈ {5, 10, 20, 50, "all"} 搭配 seed ∈ {0, 1, 2} 取少樣本 train；transform 可換成 CLIP 的 preprocess
split_table(split, k=None, seed=None) -> (paths, label_idx)   # 不讀圖，只要清單時用（例如 CLIP）
class_names() -> list[str]          # 依 classes.yaml known 的順序，label_idx 對應這個列表；陌生類別 label = -1

# models.py
get_device() -> torch.device                     # cuda > mps > cpu
build_resnet(arch="resnet50", pretrained=True) -> nn.Module   # 訓練用；baseline 用 ("resnet18", pretrained=False)
load_resnet(ckpt_path: str) -> nn.Module         # ckpt 格式 {"arch", "state_dict", "classes"}
load_clip() -> (model, preprocess, tokenizer)   # ViT-B/32, OpenAI 權重

# clip_utils.py
encode_images(paths: list[str]) -> np.ndarray  # (N, 512)，L2 正規化，依路徑快取到 cache/clip/
encode_texts(prompts: list[str]) -> np.ndarray

# results.py
save_result(exp: str, method: str, k: int | None, seed: int | None,
            y_true, y_pred, extra: dict | None = None) -> dict   # 自動算 acc、macro-F1、每類準確率，寫 results/<exp>.json
collect_results() -> pd.DataFrame                # 所有 results/*.json 合成一張表
```

**`outputs/resnet50_full/preds.csv` 欄位**

```csv
path,split,label,pred,conf
clean/jipai/jipai_916e0ea778266ed2.jpg,test,0,0,0.93
```

`logits.npy` 的列順序與 `preds.csv` 相同。

**交接後各線的第一步**

- Liang-Yu：`encode_images` 算完所有特徵 → zero-shot 菜名版先跑出一個數字。
- Ya-Chuan：用 `scrape.py` 爬陌生 A/B；同時拿 v0 logits 跑 MSP 與 Energy。
- Chun-Pei：載入 v0 `model.pt` 畫第一張 confusion matrix 和 Grad-CAM。

## 資料規格

**已定版（2026-12-01）**：10 類（4 對易混淆配對 + 2 類單獨），每類 152–306 張可用圖，切成固定的 train / val / test；另有 4 類陌生小吃（Ya-Chuan 負責）。所有後續實驗只讀 `splits/` 裡的 csv，不直接掃資料夾。

**類別**

| 類別 | 英文/拼音 | 易混淆對象 |
| --- | --- | --- |
| 雞排 | fried chicken cutlet / ji-pai | 鹽酥雞 |
| 鹽酥雞 | popcorn chicken / yan-su-ji | 雞排 |
| 地瓜球 | sweet potato balls | 芝麻球 |
| 芝麻球 | sesame balls | 地瓜球 |
| 肉圓 | ba-wan | 碗粿 |
| 碗粿 | wa-gui | 肉圓 |
| 滷肉飯 | braised pork rice / lu rou fan | 雞肉飯 |
| 雞肉飯 | Chiayi turkey rice | 滷肉飯 |
| 蚵仔煎 | oyster omelette | — |
| 臭豆腐 | stinky tofu | — |
| 陌生 A | 芋頭球、豬排 | 地瓜球、雞排 |
| 陌生 B | 待定 2 類（例如豬血糕、炒米粉） | — |

**處理流程**

1. 爬圖（`scrape.py`）：只用 Bing，每類 6–11 個中英文關鍵字；排除圖庫網站；來源網址記在 `data/raw/<class>/meta.csv`。
2. 自動過濾與去重（`dedup.py`）：刪掉影片縮圖、短邊 < 224 px、長寬比 > 2.5；pHash 漢明距離 ≤ 6 視為重複，同類留最大張，跨類別重複全刪。
3. 人工初篩（`review.py`）：Hung-Chun 一人依 [LABELING.md](LABELING.md) 看過全部 3,299 張，標「可用 / 不可用」；結果以 pHash 為鍵存在 `labels/screen_James.csv`，dedup 會自動排除不可用的圖。
4. 切分（`make_splits.py`）：依來源網域分組（同一網站的圖只在同一個 split）；每類固定 val 20 張、test 50 張，其餘是 train pool；湊不剛好時多出的圖標 `spare`，不使用。
5. Few-shot 子集：從 train pool 抽 k ∈ {5, 10, 20, 50}，加上 `all`（每類取 81 張，等於最小的 train pool），種子 {0, 1, 2}；嵌套抽樣（5 張是 10 張的子集）。

**`manifest.csv` 欄位**

```csv
path,label,split,domain,query
clean/jipai/jipai_916e0ea778266ed2.jpg,jipai,train,1.bp.blogspot.com,台灣雞排
```

**目前數量**（`splits/summary.txt`）

| 類別 | train | val | test |
| --- | --- | --- | --- |
| 臭豆腐 | 236 | 20 | 50 |
| 肉圓 | 206 | 20 | 50 |
| 雞排 | 173 | 20 | 50 |
| 蚵仔煎 | 134 | 20 | 50 |
| 雞肉飯 | 133 | 20 | 50 |
| 滷肉飯 | 122 | 20 | 50 |
| 芝麻球 | 107 | 20 | 50 |
| 鹽酥雞 | 94 | 20 | 50 |
| 地瓜球 | 90 | 20 | 50 |
| 碗粿 | 81 | 20 | 50 |

陌生類別每類約 50 張，用同樣流程處理後加進 `classes.yaml` 的 unknown_A / unknown_B，重跑 `dedup.py` 與 `make_splits.py`，會出現在同一份 `manifest.csv`，`split` 為 `unknown_A` 或 `unknown_B`（已知類別的切分不會變）。

## 模型與實驗規格

RQ1 共 45 次訓練（3 個模型 × 5 種張數 × 3 個種子）加 2 次 zero-shot；每次實驗寫一個 `results/<exp>.json`，欄位固定，後面的圖都從這些檔案產生。以下超參數是起始值，只在 val 上調。

**RQ1 訓練設定**

| 方法 | 模型 | 優化器 | 其他 |
| --- | --- | --- | --- |
| Baseline CNN | ResNet-18，隨機初始化 | AdamW, lr 1e-3, wd 1e-4 | 100 epoch、cosine，強 augmentation |
| ResNet-50 fine-tune | torchvision ImageNet 權重，換 fc | SGD, lr 0.01（head）/ 0.001（backbone）, momentum 0.9 | 30 epoch、cosine |
| CLIP linear probe | CLIP ViT-B/32 特徵（凍結） | sklearn LogisticRegression | C 在 val 上搜 {0.01…100} |
| CLIP zero-shot | CLIP ViT-B/32 文字編碼器 | — | prompt 見下方 |

共同設定：輸入 224×224；train augmentation 為 RandomResizedCrop、水平翻轉、ColorJitter；batch 32；以 val 最佳 epoch 的權重做 test。k = 5 時每類只有 5 張，改用固定步數（例如 300 step）而不是 epoch。

**CLIP prompt**（存在 `prompts/`，先在 val 上定稿）

- 只有菜名：`A photo of {name}, a Taiwanese street food.`
- 菜名加外觀：`A photo of {name}, a Taiwanese street food: {顏色}, {形狀}, {表面紋理}.`
- 菜名先在 val 上比較英文、拼音、中文三種，選最好的後固定。

**RQ2 設定**

- 分數：MSP = max softmax；Energy = logsumexp(logits)；CLIP 最高 cosine 相似度；MCM = softmax(相似度 / T) 的最大值，T = 1。
- 門檻：在已知 val + 陌生 A 上取「已知接受率 95%」的分數，定下後不再動。
- 評估：在已知 test + 陌生 B 上算 AUROC、FPR@95%TPR、固定門檻下的已知準確率與陌生誤接受率。

**RQ3 設定**

- 模型：全部資料版 ResNet-50（種子 0）。
- Grad-CAM：`pytorch-grad-cam`，目標層 `layer4[-1]`；每對易混淆配對的分對、分錯各 5–10 張。
- 人工分類：Chun-Pei 一人標「食物 / 背景 / 兩者」，報告比例。
- 背景遮蔽（選做）：`rembg` 去背，遮住區域填灰色 (128,128,128)，比較原圖、只留食物、只留背景三個版本。

**結果檔欄位**

```csv
exp,method,k,seed,acc,macro_f1,per_class_acc_json,ckpt_path
rq1_resnet50_k10_s1,resnet50_ft,10,1,0.742,0.731,"{...}",ckpt/...
```

## 里程碑

先交 v0（關卡 0），之後四條線並行；第 3 週末換成正式資料重跑。週數是相對的，確定期末繳交日後再對上日期。

```
第 1 週前 3 天  Hung-Chun：framework + v0
   ◆ 關卡 0：v0 交接條件 5 項全部完成（見「介面與交接」）   ← 唯一的依賴點
第 1 週後半～第 3 週  四條線並行，全部先用 v0 開發
   Hung-Chun   正式資料集 → RQ1 CNN 線
   Liang-Yu    RQ1 CLIP 線
   Ya-Chuan    陌生類別資料 → RQ2
   Chun-Pei    RQ3 → blur
   ✔ 關卡 1：正式資料集 10 類、每類 ≥ 120 張（2026-12-01 完成，比原計畫提前，v0 直接用正式資料）
第 4 週  各自寫自己的報告章節；Hung-Chun 整合報告、海報、overview 圖
   ◇ 關卡 3：四節合併成完整報告
```

**Hung-Chun（framework + 資料 + RQ1 CNN）**

- [x] v0：`dedup.py`、`make_splits.py`、`review.py`，產生 splits
- [x] v0：`src/common/` 四個模組
- [x] v0：訓練 ResNet-50，輸出 `outputs/resnet50_full/`（test 0.918）
- [x] v0：`examples/smoke_test.py` 通過 → 通知組員
- [x] 正式資料集：爬圖、去重、人工初篩（3,299 張）、切分
- [ ] `train.py`：Baseline 與 ResNet-50 × 5 種張數 × 3 種子（30 次）
- [ ] 報告 Dataset 章節、RQ1 CNN 曲線、整合主圖、海報

**Liang-Yu（RQ1 CLIP）**

- [ ] 所有圖的 CLIP 特徵
- [ ] zero-shot：菜名（比較英文 / 拼音 / 中文）與菜名＋外觀，描述在 val 上定稿
- [ ] linear probe × 5 種張數 × 3 種子（15 次）
- [ ] 每類「加描述前後」比較與範例圖；報告 RQ1 CLIP 部分

**Ya-Chuan（RQ2）**

- [ ] 陌生 A/B 各 2 類、每類約 50 張，用同樣流程清理
- [ ] MSP、Energy（ResNet logits）、最高相似度、MCM（CLIP）
- [ ] 門檻、ROC、AUROC、FPR@95%TPR、分數分布、錯例
- [ ] 報告 RQ2 章節

**Chun-Pei（RQ3 + blur）**

- [ ] confusion matrix、每對配對誤判率
- [ ] Grad-CAM 熱力圖，人工分類「食物 / 背景 / 兩者」
- [ ] 背景遮蔽（選做）、motion blur（stretch）
- [ ] 報告 RQ3 章節與 robustness 小節

## 風險與待決事項

最大的風險是資料集拖延；如果第一週結束時不到 8 類、每類 120 張，就先用現有類別開跑 RQ1，不等。

| 風險 | 訊號 | 退路 |
| --- | --- | --- |
| 某類圖太少 | 去重後 < 120 張 | 換成圖較多、但仍有易混淆對象的類別；或把 test 降到 30 張 |
| CLIP 不認得菜名 | 只有菜名的 zero-shot 接近隨機 | 照實報告，並說明描述的效果因此被放大 |
| 少樣本訓練不穩 | k = 5 時 3 個種子差距 > 15 個百分點 | 增加到 5 個種子（只對 k ≤ 10） |
| GPU 不夠 | Colab 用量用完 | 先跑 CLIP（特徵只算一次），ResNet 排到學校 cluster |
| 去背品質差 | 人工抽查失敗 > 20% | 不做遮蔽測試，以 Grad-CAM 統計為主 |

**待決事項**

- [ ] 期末海報與報告的繳交日期是哪天？（決定里程碑的實際日期）
- [ ] 陌生 B 的 2 類是什麼？（已知 10 類已定案；目前草案：豬血糕、甜不辣）
- [ ] 用 Colab Pro 還是學校 cluster？
- [ ] 爬圖來源是否符合各網站使用條款；公開發布資料集前要再確認
