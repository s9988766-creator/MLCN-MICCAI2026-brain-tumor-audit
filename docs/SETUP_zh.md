# 換機接續指南（中文）

這份給你自己看的 — 在另一台電腦上從零接續這個專案要做什麼。
對外重現用的說明在根目錄的 [README.md](../README.md)。

---

## TL;DR

```powershell
git clone https://github.com/<你的帳號>/MLCNMICCAI2026-braintumoraudit.git
cd MLCNMICCAI2026-braintumoraudit
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# torch 要照 pytorch.org 的指令裝對應 CUDA 版本，不要直接吃 requirements.txt
pip install -r requirements.txt

# 告訴 pipeline 資料集跟輸出在哪
[Environment]::SetEnvironmentVariable('MLCN_RAW_DATASET', 'D:\mlcn\BrainTumorYolov8', 'User')
[Environment]::SetEnvironmentVariable('MLCN_PROJECT',     'D:\mlcn\work',             'User')
# 開新的 terminal 讓環境變數生效，然後確認
python src\pipeline_config.py
```

`python src\pipeline_config.py` 會把每個路徑印出來並標 `OK` / `MISSING`。
**先讓它全部 OK 再跑任何東西。**

---

## 這個 repo 有什麼、沒什麼

| | 在 repo 裡 | 大小 |
|---|---|---|
| 42 個 pipeline 腳本 | ✅ `src/` | 0.3 MB |
| 病人層級切分表 `split_by_patient.csv` | ✅ `data/` | 387 KB |
| 官方 5-fold 索引 `cvind.mat` | ✅ `data/` | 5.6 KB |
| 論文所有數字（35 個 csv/txt） | ✅ `results/tables/` | 3.2 MB |
| 論文所有圖（19 張 png） | ✅ `results/figures/` | 9.2 MB |
| 原始資料集 | ❌ | 1.8 GB |
| 5 個 fold 的 `.pt` 權重 | ❌ | 720 MB |
| CNN 特徵 `.npy`、Grad-CAM heatmap | ❌ | 160 MB |
| 論文 docx / PDF、海報、lightning talk | ❌ | — |

**沒放進 git 的東西，正本還在舊機器的 `C:\Users\s9988\Downloads\MLCN_transfer\`**
（整包 4.42 GB / 23,156 檔）。那包有一份自己的 `README.md`，寫得比這份細，
裡面有完整的資料夾對照表和「這台電腦上沒有的東西」清單。

搬機前**務必先把 `MLCN_transfer` 整包複製到外接硬碟或雲端**，它不在 GitHub 上，
舊機器一旦重灌就沒了。對照表：

| 要的東西 | 在 MLCN_transfer 的哪裡 |
|---|---|
| 原始資料集（Cheng `.mat` + Roboflow YOLOv8） | `08_raw_datasets/` |
| 5 個 fold 權重 + 特徵 + heatmap | `06_5fold_pipeline/pipeline_local/{models,features,processed}/` |
| 論文正本 `MLCN_035_source_FINAL.docx` | `01_paper/` |
| A0 海報 | `09_poster/` |
| 60 秒 lightning talk | `10_lightning/` |
| Claude 對話記錄 + 記憶檔 | `04_claude_history/` |

---

## 要不要重跑訓練？

**多半不用。** `results/tables/02_5fold_oof_predictions.csv` 有全部 3,062 筆
out-of-fold 預測（`stem, class_id, class_name, fold, pred`）。任何**預測層級**的
新分析 —— per-class 指標、病人層級多數決、confusion 結構、bootstrap CI ——
光靠這個 repo 就能做，不用 GPU、不用下載資料集。

需要重跑的只有**表徵層級**的分析（clustering、correlation、Grad-CAM），
因為那些要 2048 維特徵，而特徵要 fold 權重才能抽。那條路要：

1. 資料集（1.8 GB）
2. `01_preprocess` 重建 crops + masks（約 3 分鐘）
3. `02_train_cnn_5fold` 重訓 5 個 fold（T4 約 3–4 小時）

或者 —— 直接把舊機器的 `06_5fold_pipeline/pipeline_local/` 整包複製過去，
設 `MLCN_PROJECT` 指向它，就能跳過 1–3，直接跑 `oof_*` 那些步驟。
**這是最省事的做法**，`models/`、`features/`、`processed/` 的目錄結構
跟 `pipeline_config.py` 預期的完全一致。

---

## 恢復 Claude 的專案記憶

```powershell
# 把舊機器的記憶檔複製到新機器
copy "<MLCN_transfer>\04_claude_history\memory\*.md" "$env:USERPROFILE\.claude\projects\<新專案資料夾>\memory\"
# 對話記錄（選用，之後可以 claude --resume 接續）
copy "<MLCN_transfer>\04_claude_history\*.jsonl" "$env:USERPROFILE\.claude\projects\<新專案資料夾>\"
```

記憶檔裡有幾項要注意的：

- `brain_tumor_project.md` 的**下半部是 2026-06 的舊數字**（含已棄用的 99.03%）。
  上半部有 2026-09 的更新區塊覆蓋它。引用數字一律以 camera-ready 為準。
- `advisor_paper_requirements.md` 是老師指定要寫進論文的 4 點，期刊版仍然適用。

---

## 期刊版的下一步

Camera-ready 明文禁止新實驗，所以以下被推到 future work。期刊版沒這個限制。

### 最高投報酬率：within-class permutation

三位 reviewer **各自獨立**指出同一件事：diagnosis-aligned clustering 和
radiomic alignment 上升，是「用同樣三個診斷標籤監督網路」的**預期結果**，
不能當成 clinically meaningful learning 的獨立證據。Camera-ready 只能用
「承認 confound + 把 confirms 改成 provides converging but indirect evidence」
來處理。**期刊版如果不用實驗正面解決，會被同一個問題再打一次。**

修法：`src/12c_within_class_permutation.py` 已經寫好但**還沒在 OOF 樣本上跑過**。
它只在同一個診斷類別*內部*打亂 radiomic row order，保留 class 結構 ——
若 alignment 仍然顯著，才真正排除了 label-supervision confound。

這一步把 future work 的第 1 項（permutation null）和第 2 項（within-class
correlation）**合併成同一個修正**，而且**不需要重訓**。建議當成期刊版的主要新貢獻。

⚠️ 現成的 `12b_permutation_test_alignment.py` 不夠用，兩個理由寫在
[RESULTS.md](RESULTS_MAP.md) 的「兩個需要特別警告的檔案」那節。

### 其他待做

| # | 項目 | 需重訓？ |
|---|---|---|
| 1 | Within-class permutation null（上面那項） | ❌ |
| 2 | Patient-level aggregation of representation & attention analyses | ❌ |
| 3 | Basis-invariant prediction with nested CV | ❌ |
| 4 | Masking-based perturbation（causal feature use） | ❌ |
| 5 | Radiomics feature selection 改成 fold 內 refit，報正確數字 | ❌ |
| 6 | 第二個資料集做外部驗證（單一 Cheng 資料集 233 人是一定會被打的點） | ✅ |
| 7 | 其他 backbone / 其他 sequence / 多中心外部資料 | ✅ |

第 5 項同時回應 reviewer BQZm，而且是新結果，成本很低。

---

## 容易踩的雷

| 雷 | 說明 |
|---|---|
| **引到 99.03%** | 那是 slice-level split 的 leaky 數字。正確是 **96.46 ± 1.39%**。舊機器的 `03_code_data\(四)\brain_tumor_final 621_V3\` 整包都是那套錯的 pipeline，不要用。 |
| **`results/tables/` 裡混了兩代數字** | `oof_*` 和 `02_5fold_*` 是論文的；單純編號的（`06_*`、`08_*`、`09_*`…）是舊的 single-split（n=993）。對照表在 [RESULTS.md](RESULTS_MAP.md)。 |
| **`00_inspect_dataset.py` 不能直接 `python` 跑** | 裡面有 Colab 的 `!pip install`、`!unzip` magic。cell 1 之後才是純 Python。 |
| **torch 直接吃 requirements.txt** | 裡面釘的是 torch 2.1.0 + CUDA 12.1，那是當初跑結果的版本，不保證在新機器的 GPU 上能動。照 pytorch.org 的指令裝。 |
| **`.venv` 不要跨機器複製** | `pyvenv.cfg`、`Scripts\*.exe`、`site-packages` 的 `.pth` 都寫死絕對路徑，換機器或換使用者名稱就壞。一定要重建。 |
| **`gen_alignment_fig.py` 的數字是手寫死的** | 它是把論文表格的值重畫成圖，不是從 csv 讀的。數字若有修訂，記得也改腳本開頭的陣列。 |

---

## 還缺、且不在任何地方的東西

這些整台舊機器搜過都不存在，要從別處拿（出自 `MLCN_transfer/README.md`）：

| 缺的東西 | 去哪裡拿 |
|---|---|
| 簽名的 Springer Licence to Publish PDF | 指導教授 / 通訊作者，或 OpenReview 上傳記錄 |
| `MLCN2026_ProceedingsPaper_Copyright.docx` | 交接文件說在「更早那台電腦」的 `Downloads\MLCN_035\` |
| 上傳用的 `MLCN_035.zip` | OpenReview Submission #35 的上傳記錄 |
| `MLCN_035_source_v1.docx`（最原始備份） | 本機最舊只到 v2 |
| Colab 端的 `brain_tumor_pipeline` 中間產物 | Google Drive `MyDrive/Colab Notebooks/[YM] ML Colab/` |

Acknowledgements 的計畫編號也還沒拿到 —— 那是 camera-ready 唯一未結案的項目。
