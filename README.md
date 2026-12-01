# tw-food

COMP/ELEC 576 期末專案：少量照片下的台灣小吃辨識（few-shot、open-set、shortcut 分析）。
完整規格與里程碑見 [PLAN.md](PLAN.md)。

組員：Hung-Chun Chiu (hc122) · Chun-Pei Chen (cc323) · Liang-Yu Chen (lc200) · Ya-Chuan Hsu (yh167)

## 快速開始

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 試爬一類（每個關鍵字 20 張）
python src/scrape.py jipai --per-query 20
```

## 人工審查圖片

```bash
python src/review.py --all            # 或指定類別：python src/review.py jipai yansuji
open review/review_all.html           # 直接用瀏覽器開；或 python -m http.server 後開 /review/review_all.html
```

- 快捷鍵：`Y`/`1` 可用、`N`/`2` 不可用、`U`/`3` 待查、`→`/`J` 下一張、`←`/`K` 上一張、`⌫` 清除。標完自動跳下一張。
- 標記存在瀏覽器裡，關掉再開會保留；填好「標註者」後按「匯出 CSV」，存到 `review/`。
- 匯出後合併到 `labels/`，再重跑 dedup，不能用的圖就會從 `data/clean/` 排除（原圖留在 `data/raw/`，不會刪）：
  ```bash
  python src/review.py --merge ~/Downloads/labels_James_all.csv
  python src/dedup.py --role known
  python src/review.py --all --new      # 補爬後，只審還沒標過的圖
  ```
  標註以 pHash 為鍵存在 `labels/screen_<標註者>.csv`（進 git），補爬或重跑 dedup 都不會跑掉。
- 「待查」的圖：把匯出的 CSV 交給 Claude，依 [LABELING.md](LABELING.md) 逐張判斷，回寫成 `review/ai_decisions.csv`。
- 規則見 [LABELING.md](LABELING.md)，檢查頁右側會顯示目前類別的規則。

## 共用規則

1. **類別只在 [classes.yaml](classes.yaml) 定義**。要新增或換類別、改關鍵字，改這個檔，不要寫死在程式裡。
2. **路徑只在 [config.yaml](config.yaml) 設定**。`data/clean/`（整理好的圖，約 130 MB）在 repo 裡，clone 下來就能跑；`data/raw/`（原始爬圖）不進 git。
3. **實驗只讀 `splits/*.csv`**，不直接掃資料夾，確保大家用同一份切分。
4. **每次實驗輸出一個 `results/<exp>.json`**，欄位見 PLAN.md「結果檔欄位」。圖一律從 results 產生。
5. 開 branch 做事，PR 合進 `main`。
6. **爬圖只用 Bing（預設）**。百度抓到大量大陸版本的菜色（長沙臭豆腐、海南雞飯等），標籤錯誤且風格不同，已全部刪除；圖庫網站（Alamy、Dreamstime 等）因浮水印會造成 shortcut，也會自動排除。

## 目錄

```
classes.yaml   類別、易混淆配對、爬圖關鍵字
config.yaml    共用路徑與參數
src/           腳本（scrape → dedup → make_splits → train / clip / ood / gradcam）
data/          圖片
  raw/<class>/       爬下來的原圖 + meta.csv（來源網址，不進 git）
  clean/<class>/     去重、人工檢查後（進 git）
splits/        manifest.csv 與 few-shot 子集
prompts/       CLIP 菜名與外觀描述
results/       實驗結果 json / csv
figures/       報告與海報用圖
```

## 分工

| 組員 | 工作線 | 報告章節 |
| --- | --- | --- |
| Hung-Chun Chiu | Framework、已知類別資料集、RQ1 CNN（Baseline + ResNet-50） | Dataset、RQ1 CNN、整合 |
| Liang-Yu Chen | RQ1 CLIP（zero-shot、外觀描述、linear probe） | RQ1 CLIP |
| Ya-Chuan Hsu | RQ2 open-set（含陌生類別資料） | RQ2 |
| Chun-Pei Chen | RQ3 shortcut 分析 + blur | RQ3、robustness |

三條線只依賴 framework 的介面，彼此不互等。介面定義與交接條件見 PLAN.md「介面與交接（v0）」。

## 進度

| 階段 | 狀態 |
| --- | --- |
| 類別名單 | 10 類已知類別確定；unknown B 待定 |
| 資料 | 爬圖 → dedup → 人工初篩完成，每類 152–306 張可用 |
| 切分 | `src/make_splits.py` 完成：val 20 / test 50，依來源網域分組；k=5/10/20/50/all × 3 seeds |
| 人工初篩 | Hung-Chun 一人完成（3,299 張） |
| v0 交接（5 項） | ✅ 5/5 完成。`model.pt` 從 GitHub Release 下載，放到 `outputs/resnet50_full/`；先跑 `python examples/smoke_test.py` |
| 交接用 ResNet-50 | 全部資料、seed 0：val 0.880、test 0.918（`results/rq1_resnet50_kall_s0.json`） |
