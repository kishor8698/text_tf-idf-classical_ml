# Marathi Fake News Detection Using Traditional Machine Learning (Text-Only)

A clean, reproducible, leakage-free **text-only** research pipeline for classifying Marathi news articles as **Fake (`1`)** or **Real (`0`)** using Devanagari-safe **TF-IDF** features and five traditional Machine Learning algorithms:

1. **Support Vector Machine (SVM)** — `CalibratedClassifierCV(LinearSVC, cv=3, method="sigmoid")`
2. **Random Forest** — `RandomForestClassifier`
3. **Decision Tree** — `DecisionTreeClassifier`
4. **Logistic Regression** — `LogisticRegression`
5. **XGBoost** — `XGBClassifier (tree_method="hist")`

> **Modality constraint:** Exclusively **text-only** (`title` + `article_text`). The `image_path` column is completely ignored. Both original Excel files in `Data/` remain **read-only and untouched**.

---

## Class Label Convention

Used consistently across all datasets, splits, vectorizers, models, metrics, classification reports, and figures:

| Numeric Label | Class Name | Role in Binary Metrics & ROC-AUC |
| :---: | :--- | :--- |
| **`0`** | **Real News (`REAL`)** | Negative class |
| **`1`** | **Fake News (`FAKE`)** | **Positive class** (Precision, Recall, F1, ROC-AUC computed with `pos_label=1`) |

---

## Project Structure

```text
text/
├── Data/                                         # Original Excel files (READ-ONLY, untouched)
│   ├── Marathi_FakeNews_dataset/
│   │   └── fake_news_master_dataset.xlsx         # 3,053 rows × 7 cols
│   └── Marathi_RealNews_dataset/
│       └── real_news_master_dataset.xlsx         # 4,828 rows × 7 cols
├── src/
│   ├── __init__.py
│   ├── config.py                                 # Central paths, labels, seeds, TF-IDF & boilerplate patterns
│   ├── text_preprocessing.py                     # Marathi/Devanagari-only Unicode cleaning & label mapping
│   ├── prepare_data.py                           # Audit, label map, clean, dedup & near-duplicate clustering
│   ├── prepare_splits.py                         # Group-aware stratified 70/15/15 split & leakage audit
│   ├── train_models.py                           # Leak-free TF-IDF Pipelines + 5-fold StratifiedGroupKFold
│   ├── evaluate_models.py                        # Untouched test evaluation, plots & research_summary.xlsx
│   └── run_pipeline.py                           # End-to-end sequential runner
├── outputs/
│   ├── dataset_summary/                          # dataset_audit.{json,csv}, label_mapping_log.csv,
│   │                                             #   excluded_rows.csv, near_duplicate_clusters.csv,
│   │                                             #   data_cleaning_log.json, python_environment.json
│   ├── processed/                                # marathi_news_cleaned.{csv,xlsx}
│   ├── splits/                                   # train/val/test (.csv & .xlsx), split_summary.csv,
│   │                                             #   split_leakage_audit.json
│   ├── vectorizers/                              # tfidf_vectorizer_exp_a.joblib, tfidf_vectorizer_exp_b.joblib
│   ├── models/                                   # Exp A saved Pipelines (.joblib) + debiased/ (Exp B)
│   ├── results/                                  # CV/val/test CSVs, classification_reports.txt,
│   │                                             #   confusion_matrices.csv, top_tfidf_features.csv,
│   │                                             #   watermark_ablation_results.csv & research_summary.xlsx
│   └── figures/                                  # 300-DPI distribution, confusion matrices, ROC curves,
│                                                 #   metric comparison bars, ablation & Devanagari top terms
├── requirements.txt                              # Exact pinned package versions from existing venv
├── README.md
└── venv/                                         # Existing Python 3.14.9 virtual environment
```

---

## Python Environment & Exact Execution Commands

Uses the **existing `venv`** (Python `3.14.9`). No extra virtual environment was created.

```powershell
# 1. Activate the existing virtual environment
.\venv\Scripts\Activate.ps1

# 2. (Optional) Reinstall pinned dependencies
python -m pip install -r requirements.txt

# 3. Run the entire pipeline end-to-end in the correct order
python -X utf8 -u src\run_pipeline.py

# Or run individual scripts step by step
python -X utf8 -u src\prepare_data.py
python -X utf8 -u src\prepare_splits.py
python -X utf8 -u src\train_models.py
python -X utf8 -u src\evaluate_models.py
```

**Recorded package versions (`outputs/dataset_summary/python_environment.json`):** `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `xgboost 3.5.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `openpyxl 3.1.5`, `joblib 1.6.0`, `tqdm 4.70.2`.

---

## Dataset Audit, Cleaning & Label Mapping

| Step / Metric | Count / Value |
| :--- | :---: |
| Raw Fake News records (`fake_news_master_dataset.xlsx`) | `3,053` |
| Raw Real News records (`real_news_master_dataset.xlsx`) | `4,828` |
| Raw combined records | `7,881` |
| Excluded: ambiguous / verified-true verdicts in Fake file (`'True'`: 33, `'True (सत्य)'`: 1, `'Explainer'`: 4, `'Insight'`: 1) | `-39` |
| Excluded: `< 2` meaningful Marathi words (`MAR_FAKE_0473`, title=`'Slotssport'`, body=`NaN`) | `-1` |
| Excluded: exact duplicate cleaned Marathi texts | `-2` |
| **Final consolidated cleaned dataset (Exp A & Exp B)** | **`7,839`** |
| Final Real News (`label = 0`) | **`4,828` (61.59%)** |
| Final Fake News (`label = 1`) | **`3,011` (38.41%)** |
| Rows with missing `article_text` retained via valid Marathi `title` | `42` |
| English/ASCII letters remaining in cleaned text & TF-IDF vocab | **`0`** |
| Near-duplicate pairs detected (`TF-IDF cosine ≥ 0.90`) | `46` (`0` cross-class) |
| Multi-article near-duplicate clusters kept within single split | `39` (`7,797` unique groups) |
| Boilerplate/watermark hit rate — Real vs. Fake | `37.30%` vs. **`98.74%`** |
| Median Marathi words — Real vs. Fake (Exp A / Exp B) | `261` vs. `321` / `260` vs. `312` |

### Key Data Quality Findings

- **100% disjoint publisher domains:**
  - Fake dataset: `marathi.factcrescendo.com` (`2,222`), `www.vishvasnews.com` (`831`)
  - Real dataset: `www.lokmat.com` (`4,434`), `deshdoot.com` (`394`)
- **26 raw label variants in the Fake file:** Excel converted literal `'FALSE'` into Python boolean `False` (`82` rows), alongside English/Marathi bilingual labels (`'Misleading'`, `'Altered'`, `'Mixture'`, `'Missing Context'`, `'Partly False'`, `'False Headline'`, `'Satire'`, etc.). Every mapping decision is logged in `outputs/dataset_summary/label_mapping_log.csv`, and every excluded row is logged in `outputs/dataset_summary/excluded_rows.csv`.
- **Marathi-only text preprocessing (`src/text_preprocessing.py`):** Applies Unicode NFC normalization, removes URLs, emails, `@mentions`, HTML tags, control/zero-width characters, all English/Latin letters, ASCII & Devanagari digits, dandas (`।`, `॥`), and punctuation. Retains meaningful Marathi words (including negations like `नाही`).

---

## Anti-Leakage Splitting & TF-IDF Configuration

### Group-Aware Stratified 70% / 15% / 15% Split (`random_state=42`)

| Split | Total Articles | Unique Groups | % of Dataset | Real News (`0`) | Real % | Fake News (`1`) | Fake % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (70%)** | `5,487` | `5,457` | `70.00%` | `3,377` | `61.55%` | `2,110` | `38.45%` |
| **Validation (15%)** | `1,175` | `1,170` | `14.99%` | `724` | `61.62%` | `451` | `38.38%` |
| **Test (15%)** | `1,177` | `1,170` | `15.01%` | `727` | `61.77%` | `450` | `38.23%` |
| **Total** | **`7,839`** | **`7,797`** | **`100.00%`** | **`4,828`** | **`61.59%`** | **`3,011`** | **`38.41%`** |

Automated post-split leakage verification (`outputs/splits/split_leakage_audit.json`):
- Overlapping `article_id`: **`0` / `0` / `0`**
- Overlapping `group_id`: **`0` / `0` / `0`**
- Overlapping exact `clean_text_raw`: **`0` / `0` / `0`**
- Max cross-split TF-IDF cosine (Train vocabulary): `Train–Val = 0.8854` (`0 ≥ 0.90`), `Train–Test = 0.8525` (`0 ≥ 0.90`), `Val–Test = 0.7764` (`0 ≥ 0.90`)

### TF-IDF Feature Extraction (Documented Config)

- **Tokenizer:** Devanagari-safe word tokenizer (`token_pattern=r"[^\s]+"`, `lowercase=False`) so combining vowel signs / matras (`ा`, `ि`, `ी`, `ु`, `ू`, `े`, `ं`, `्`) stay attached to Marathi words.
- **Parameters:** `ngram_range=(1, 2)` (tuned against `(1, 1)`), `max_features=20000` (linear models) / `12000` (tree models), `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, `dtype=float32`.
- **Leak-free fitting:** Inside 5-fold `StratifiedGroupKFold` (`group_id`) on Train only, TF-IDF is fit strictly on each training fold. Standalone Train-only vectorizers are saved to `outputs/vectorizers/tfidf_vectorizer_exp_a.joblib` and `tfidf_vectorizer_exp_b.joblib`.
- **Why word-level TF-IDF instead of character 3–5 n-grams:** On full-length Marathi articles (~2,065 chars/article avg), adding `char_wb (3, 5)` created 45,000+ dense-like sparse columns (>10M non-zeros), causing multi-hour CPU bottlenecks in XGBoost CV without improving linear model accuracy.
- **Class imbalance handling:** `class_weight="balanced"` for SVM, LR, RF, DT; `scale_pos_weight = 3377 / 2110 = 1.600` for XGBoost.
- **ROC-AUC:** Computed from predicted positive-class probability `P(label = 1 | x)`.

---

## Results — Untouched Held-Out Test Set (`N = 1,177`)

### Experiment A — Primary (`Exp_A_Marathi_Only`, 0 English tokens)

| Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Macro-F1 | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.9983** | 0.9978 | **0.9978** | **0.9978** | **0.9982** | **1.0000** | 726 | 1 | 1 | 449 |
| **Random Forest** | 0.9975 | **1.0000** | 0.9933 | 0.9967 | 0.9973 | **1.0000** | 727 | 0 | 3 | 447 |
| **Support Vector Machine (SVM)** | 0.9966 | **1.0000** | 0.9911 | 0.9955 | 0.9964 | **1.0000** | 727 | 0 | 4 | 446 |
| **Logistic Regression** | 0.9958 | **1.0000** | 0.9889 | 0.9944 | 0.9955 | **1.0000** | 727 | 0 | 5 | 445 |
| **Decision Tree** | 0.9941 | 0.9911 | 0.9933 | 0.9922 | 0.9937 | 0.9939 | 723 | 4 | 3 | 447 |

### Experiment B — Ablation (`Exp_B_Marathi_Debiased`, Boilerplate & Verdict Terms Scrubbed)

| Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Macro-F1 | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine (SVM)** | **0.9958** | **1.0000** | **0.9889** | **0.9944** | **0.9955** | **0.9999** | 727 | 0 | 5 | 445 |
| **Logistic Regression** | **0.9958** | **1.0000** | **0.9889** | **0.9944** | **0.9955** | 0.9998 | 727 | 0 | 5 | 445 |
| **XGBoost** | **0.9958** | **1.0000** | **0.9889** | **0.9944** | **0.9955** | 0.9995 | 727 | 0 | 5 | 445 |
| **Random Forest** | 0.9881 | 0.9823 | 0.9867 | 0.9845 | 0.9874 | 0.9995 | 719 | 8 | 6 | 444 |
| **Decision Tree** | 0.9720 | 0.9446 | 0.9844 | 0.9641 | 0.9705 | 0.9855 | 701 | 26 | 7 | 443 |

---

## Ph.D. Research Interpretation & Critical Caution

> **Why are test accuracies `0.994–0.998` (Exp A) and `0.972–0.996` (Exp B)?**

Do **not** interpret `99.83%` as proof that Marathi fake news detection is "solved." Inspection of `outputs/figures/top_tfidf_terms.png` reveals an essential **corpus-level confounding effect** to highlight in your paper:

1. **Fact-check publisher & verdict leakage (Exp A):** Top Fake-class features are debunking boilerplate terms (`व्हायरल`, `पडताळणी`, `तथ्य`, `दावा`, `फॅक्ट`, `तथ्य पडताळणी`, `निष्कर्ष`), while top Real-class features include portal branding (`लोकमत न्यूज`, `लोकमत`).
2. **Genre & discourse shift remains even after scrubbing (Exp B):** Removing known publisher names, verification workflow phrases, and verdict words reduced Decision Tree Macro-F1 by **`-2.32%`** (`0.9937 → 0.9705`) and Random Forest by **`-0.99%`**, yet linear models and XGBoost stayed at **`0.9958`**. Why? Because the Fake dataset consists of **fact-check articles *written about* viral claims** (`व्हायरल`, `दावा`, `फोटो`, `व्हिडिओ`, `पोस्ट`, `सोशल`, `शेअर`, `असत्य`), whereas the Real dataset consists of **regional Maharashtra news reporting** (`पुणे`, `मुंबई`, `पवार`, `दाखल`, `म्हणाले`, `मागणी`, `सुरू`, `व`, `मात्र`).
3. **Comparison with the companion `visual/` OCR study:** In the companion image-OCR baseline (`C:\Users\ADMIN\Desktop\visual`), models had far shorter text without full fact-check article bodies, yielding more realistic Macro-F1 scores (`0.846–0.895`).
4. **Recommended next steps for your Ph.D. thesis:**
   - Extract *only the quoted viral claim* (not the fact-checker's debunking narrative) for the Fake class, OR add a **genre-matched Real dataset** / **cross-domain leave-one-publisher-out evaluation**.
   - Benchmark fine-tuned Marathi transformers (`MuRIL`, `IndicBERT`, `XLM-RoBERTa`) against this TF-IDF baseline on claim-only text.

---

## Key Deliverables for Your Ph.D. Research Guide

- **Executive Excel Workbook:** `outputs/results/research_summary.xlsx` (Overview, Dataset Audit, Label Mapping Log, Split Summary, Exp A & Exp B CV/Validation/Test/Confusion Matrices, Ablation Comparison, Top TF-IDF Terms)
- **Visualizations (300 DPI):** `outputs/figures/` (`dataset_distribution.png`, individual + grid confusion matrices for Exp A & B, `roc_curves.png`, `debiased_roc_curves.png`, `model_comparison_bars.png`, `debiased_model_comparison_bars.png`, `ablation_raw_vs_debiased.png`, `top_tfidf_terms.png`)
- **Classification Reports:** `outputs/results/classification_reports.txt` & `outputs/results/debiased_classification_reports.txt`
- **Saved Vectorizers & Models:** `outputs/vectorizers/` & `outputs/models/` (`.joblib`)

---

## Supplementary Diagnostics & Ablations (5 Standalone Non-Destructive Experiments)

To rigorously address peer-review and thesis-defense questions about bias, leakage, preprocessing, and genre shift, **5 additional standalone diagnostics** were added without modifying `Data/`, any core `src/*.py` script, or any existing `outputs/` artifact. Each reuses the exact same `train`/`val`/`test` splits (`random_state=42`) and saves outputs in its own isolated folder.

### Overview of All 5 Diagnostics

| # | Diagnostic | Script | Output Folder | Key Finding |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Source-Only Classification** | `src/source_only_diagnostic.py` | `outputs/source_only_diagnostic/` | All 5 models score **`100.00%`** using `source_domain` alone (0% publisher overlap — proves source confounding) |
| **2** | **Structural-Feature Classification** | `src/structural_feature_diagnostic.py` | `outputs/structural_feature_diagnostic/` | **XGBoost hits `90.23%`** (`AUC = 96.76%`) using only 22 formatting/length/punctuation features — exposes structural bias |
| **3** | **Random vs. Group-Aware Splitting** | `src/split_strategy_diagnostic.py` | `outputs/split_strategy_diagnostic/` | Plain random split leaks **`7` Train–Test near-duplicate clusters** (`7` leaked test articles) vs. **`0`** in group-aware split |
| **4** | **Standard vs. Devanagari-Safe Tokenization** | `src/tokenization_diagnostic.py` | `outputs/tokenization_diagnostic/` | Standard regex breaks **`~97%`** of Marathi words; Devanagari-safe tokenizer boosts **Exp C Macro-F1 by `+8.53%` to `+14.34%`** |
| **5** | **Claim-Only Classification Pilot (Exp C)** | `src/claim_only_pilot.py` | `outputs/claim_only_pilot/` | Removing debunking prose drops best accuracy from **`99.83%` → `93.50%` (SVM)** / **`0.9094` Macro-F1 (LogReg)** |

---

### 1. Source-Only Classification (`N = 1,177` | Input: `source_domain` ONLY)

- **Workbook:** `outputs/source_only_diagnostic/source_only_diagnostic_summary.xlsx`
- **Figures:** `source_domain_distribution.png`, `confusion_matrices_source_only.png`
- **Result:** Because Fake (`marathi.factcrescendo.com`: `2,180`; `www.vishvasnews.com`: `831`) and Real (`www.lokmat.com`: `4,434`; `deshdoot.com`: `394`) sources are **100% disjoint**, all 5 classifiers (`SVM`, `RF`, `DT`, `LR`, `XGBoost`) achieve **`100.00%`** Accuracy, Precision, Recall, F1, Macro-F1, and ROC-AUC (`TN=727, FP=0, FN=0, TP=450`). This formally justifies excluding `source` from all text experiments.

### 2. Structural-Feature Classification (`N = 1,177` | 22 Numeric Features, ZERO Words/Source)

- **Workbook:** `outputs/structural_feature_diagnostic/structural_feature_diagnostic_summary.xlsx`
- **Figures:** `confusion_matrices_structural.png`, `roc_curves_structural.png`, `top_structural_features.png`

| Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **`90.23%`** | `86.81%` | `87.78%` | `87.29%` | **`89.68%`** | **`96.76%`** |
| **Random Forest** | `89.04%` | `85.59%` | `85.78%` | `85.68%` | `88.40%` | `95.98%` |
| **Decision Tree** | `86.58%` | `82.02%` | `83.11%` | `82.56%` | `85.82%` | `87.03%` |
| **SVM** | `85.56%` | `81.67%` | `80.22%` | `80.94%` | `84.66%` | `92.16%` |
| **Logistic Regression** | `84.54%` | `76.48%` | `86.00%` | `80.96%` | `83.97%` | `92.27%` |

Top predictive non-text features include `body_avg_word_len` (Real mean `6.25` vs. Fake `5.70`), `body_quote_count` (median `0` vs. `4`), `body_qmark_count` (median `0` vs. `1`), `digit_count` (median `8` vs. `18`), `body_word_count` (median `251` vs. `320`), `ascii_letter_count` (median `0` vs. `7`), `title_excl_count` (Real mean `0.138` vs. Fake `0.004`), and `title_colon_count` (Real mean `0.218` vs. Fake `0.079`).

### 3. Random vs. Group-Aware Stratified Split (`N = 1,177`)

- **Workbook:** `outputs/split_strategy_diagnostic/split_strategy_diagnostic_summary.xlsx`
- **Figure:** `group_vs_random_comparison.png`
- **Leakage detected (cos ≥ `0.90` clusters):** Group-aware split = **`0` / `0` / `0`** overlaps; Plain random split = `6` Train–Val, **`7` Train–Test (`7` leaked test articles)**, `1` Val–Test.

| Model | Group-Aware Acc | Random Acc | Δ Acc (Rnd − Grp) | Group-Aware Macro-F1 | Random Macro-F1 | Δ Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM** | `99.66%` | `99.91%` | `+0.25%` | `99.64%` | `99.91%` | `+0.27%` |
| **Random Forest** | `99.75%` | `99.91%` | `+0.16%` | `99.73%` | `99.91%` | `+0.18%` |
| **Logistic Regression** | `99.58%` | `99.74%` | `+0.16%` | `99.55%` | `99.73%` | `+0.18%` |
| **XGBoost** | `99.83%` | `99.66%` | `-0.17%` | `99.82%` | `99.64%` | `-0.18%` |
| **Decision Tree** | `99.41%` | `98.47%` | `-0.94%` | `99.37%` | `98.39%` | `-0.98%` |

### 4. Standard Regex (`\b\w\w+\b`) vs. Devanagari-Safe (`[^\s]+`) Tokenization

- **Workbook:** `outputs/tokenization_diagnostic/tokenization_diagnostic_summary.xlsx`
- **Figure:** `tokenization_comparison.png`
- **Vocabulary corruption:** Standard regex broke/altered **`97.11%`** of words (`86.79%` corrupted vocab) in Exp A Train and **`96.90%`** (`88.11%` corrupted vocab) in Exp C Train (e.g., `पोलिसांनी` → `<DROPPED>`, `व्हिडिओ` → `<DROPPED>`, `व्हायरल` → `यरल`, `पडताळणी` → `पडत | ळण`).

**Exp C (Claim-Only Pilot, `N = 954`) — Measurable Benefit:**

| Model | Deva-Safe Acc | Std Regex Acc | Δ Acc | Deva-Safe Macro-F1 | Std Regex Macro-F1 | Δ Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `93.40%` | `85.74%` | **`+7.66%`** | **`90.94%`** | `80.86%` | **`+10.08%`** |
| **SVM** | **`93.50%`** | `86.27%` | **`+7.23%`** | `90.81%` | `79.09%` | **`+11.72%`** |
| **Random Forest** | `91.40%` | `84.17%` | **`+7.23%`** | `88.36%` | `78.34%` | **`+10.02%`** |
| **XGBoost** | `84.07%` | `76.42%` | **`+7.65%`** | `80.63%` | `72.10%` | **`+8.53%`** |
| **Decision Tree** | `82.49%` | `65.93%` | **`+16.56%`** | `77.28%` | `62.94%` | **`+14.34%`** |

*(On full-length Exp A articles, Decision Tree still improved by **`+1.70%` Accuracy / `+1.79%` Macro-F1 / `+2.14%` ROC-AUC**; SVM `+0.27%` Macro-F1; Logistic Regression `+0.09%` Macro-F1.)*

### 5. Claim-Only Classification Pilot — Experiment C (`N = 954` | `727` Real Leads, `227` Fake Claims)

- **Workbook:** `outputs/claim_only_pilot/claim_only_pilot_summary.xlsx` (includes 100 random samples for manual audit)
- **Manual Audit File:** `outputs/claim_only_pilot/manual_audit_samples.csv` (`50` Fake + `50` Real)
- **Figures:** `confusion_matrices_exp_c.png`, `roc_curves_exp_c.png`, `exp_a_vs_b_vs_c_macro_f1.png`, `top_tfidf_terms_exp_c.png`
- **Design:** Extracted the first clean **verbatim quoted viral claim** (`≥ 5` Marathi words, zero debunking discourse) from **`1,437 / 3,011` (`47.73%`)** Fake articles (`47.84%` Fact Crescendo, `47.41%` Vishvas News) paired against **length-matched** Real news leads (overall median: Fake **`17`** words vs. Real **`18`** words; Test median: Fake **`18`** vs. Real **`17`**; `0` English/ASCII tokens).

| Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Macro-F1 | Weighted-F1 | ROC-AUC | Δ Macro-F1 (C − A) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `93.40%` | `85.65%` | `86.78%` | **`86.21%`** | **`90.94%`** | `93.41%` | `97.46%` | `-8.61%` |
| **SVM** | **`93.50%`** | **`89.10%`** | `82.82%` | `85.84%` | `90.81%` | **`93.42%`** | **`97.48%`** | `-8.83%` |
| **Random Forest** | `91.40%` | `80.33%` | `84.58%` | `82.40%` | `88.36%` | `91.48%` | `96.12%` | `-11.37%` |
| **XGBoost** | `84.07%` | `61.54%` | **`88.11%`** | `72.46%` | `80.63%` | `84.91%` | `93.50%` | `-19.19%` |
| **Decision Tree** | `82.49%` | `61.11%` | `72.69%` | `66.40%` | `77.28%` | `82.99%` | `79.12%` | `-22.09%` |

*(Key insight: Removing debunking discourse caused XGBoost to fall from #1 in Exp A to #4 in Exp C, while regularized linear models generalized best on short viral claims. Top Fake terms shifted to viral/appeal/topic cues plus embedded Hindi Devanagari tokens like `है`, `के`, `की`, `में`; Real leads retained regional datelines like `पुणे`, `मुंबई`, `पिंपरी`, `नागपूर`.)*

### Commands to Re-Run the 5 Standalone Diagnostics

```powershell
venv\Scripts\python.exe -X utf8 -u src\source_only_diagnostic.py
venv\Scripts\python.exe -X utf8 -u src\structural_feature_diagnostic.py
venv\Scripts\python.exe -X utf8 -u src\split_strategy_diagnostic.py
venv\Scripts\python.exe -X utf8 -u src\tokenization_diagnostic.py
venv\Scripts\python.exe -X utf8 -u src\claim_only_pilot.py
```

---

## Comprehensive Validation Suite (`outputs/reviewer_validation/`)

Run via `src/reviewer_validation_suite.py` (all outputs saved inside `outputs/reviewer_validation/`; master workbook: `reviewer_validation_summary.xlsx`; overview chart: `figures/reviewer_validation_overview.png`).

### 1. Matched-Cohort Evaluation (Identical `6,265` Eligible IDs; `N_test = 954`)

| Model | Exp A Acc / Macro-F1 | Exp B Acc / Macro-F1 | Exp C Acc / Macro-F1 | Δ Macro-F1 (C − A) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `99.90%` / `99.86%` | `99.90%` / `99.86%` | **`93.40%` / `91.02%`** | `-8.84%` |
| **SVM** | `100.00%` / `100.00%` | `99.90%` / `99.86%` | **`93.40%` / `90.59%`** | `-9.41%` |
| **Random Forest** | `100.00%` / `100.00%` | `99.90%` / `99.86%` | `91.19%` / `88.07%` | `-11.93%` |
| **XGBoost** | `100.00%` / `100.00%` | `99.79%` / `99.71%` | `78.09%` / `75.26%` | `-24.74%` |
| **Decision Tree** | `99.69%` / `99.57%` | `97.80%` / `96.98%` | `66.46%` / `64.61%` | `-34.96%` |

### 2. Claim Extraction Validation Audit
- **Balanced by publisher:** Fact Crescendo `47.84%` (`1,043/2,180`) | Vishvas News `47.41%` (`394/831`).
- **Uneven by raw verdict subtype:** `Altered` `95.4%`, `Missing Context` `92.6%`, `Misleading` `74.4%`, `Partly False` `58.7%`, `False` `40.7%`, `False (bool)` `18.5%`, `Mixture` `6.1%`.
- **Automated quality checks (`1,437` extracted Fake claims):** `92` (`6.40%`) retain a residual debunking term; `290` (`20.18%`) contain embedded Hindi Devanagari function tokens (`है`, `के`, `की`, `में`).
- **Manual review workbook (blank human columns, never fabricated):** `outputs/reviewer_validation/claim_extraction_audit/claim_extraction_manual_audit.xlsx` (`100` extracted + `100` excluded Fake articles).

### 3. Class Imbalance Assessment (`Exp C`, `N_test = 954`: `76.21%` Real / `23.79%` Fake)
- **Majority Dummy Baseline (Always Real):** Accuracy = `76.21%`, Fake Recall = `0.00%`, **Macro-F1 = `43.25%`**.
- **Unweighted vs. Class-Weighted Macro-F1:** Logistic Regression `83.84%` → **`91.02%`**, SVM `90.42%` → **`90.59%`**, Random Forest `81.91%` → **`88.07%`**, XGBoost **`79.50%`** → `75.26%`, Decision Tree **`71.95%`** → `64.61%`.

### 4. Reconciled 3-Way Tokenization Validation (`Exp C`, Identical `raw_identical_doc` Input)
Reconciled onto strictly identical raw inputs across all 3 tokenizers (original pre-cleaned `pilot_text` snapshot preserved as `tokenization_3way_exp_c_OLD_pilot_text_input.csv`).

| Model | Std Regex Macro-F1 | Raw Whitespace Macro-F1 | Devanagari-Safe Macro-F1 | Δ (Deva − Std) | Δ (Deva − RawWS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `83.77%` | `91.09%` | **`91.02%`** | `+7.25%` | `-0.07%` |
| **SVM** | `81.66%` | **`92.07%`** | `90.59%` | `+8.93%` | `-1.48%` |
| **Random Forest** | `79.73%` | `86.58%` | **`88.07%`** | `+8.34%` | `+1.49%` |
| **XGBoost** | `73.89%` | `73.95%` | **`75.26%`** | `+1.37%` | `+1.31%` |
| **Decision Tree** | `61.41%` | `53.52%` | **`64.61%`** | `+3.20%` | `+11.09%` |

### 5. Residual Structural-Bias Analysis (`Exp C`, 13 Numeric Features, Zero Words)
XGBoost **`85.43%` Acc / `81.99%` Macro-F1 (`93.20%` AUC)**, Random Forest `85.53%` / `81.20%`, Logistic Regression `83.12%` / `79.72%`, SVM `85.74%` / `79.02%`, Decision Tree `83.12%` / `78.27%`. *(Exceeds claim-only text Macro-F1 for XGBoost by `+6.73 pp` and Decision Tree by `+13.66 pp`.)*

### 6. Five-Seed Stability, 95% Bootstrap CIs & Model-Pair McNemar's Tests (`Exp C`)

| Model | 5-Seed Acc (Mean ± Std) | 5-Seed Macro-F1 (Mean ± Std) | 5-Seed AUC (Mean ± Std) | Seed-42 Macro-F1 `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `91.17% ± 1.32%` | **`87.67% ± 1.84%`** | `96.10% ± 0.66%` | `91.02%` `[88.96%, 92.99%]` |
| **SVM** | **`91.36% ± 1.24%`** | `87.26% ± 1.91%` | **`96.21% ± 0.62%`** | `90.59%` `[88.33%, 92.70%]` |
| **Random Forest** | `88.56% ± 1.30%` | `84.01% ± 1.81%` | `94.02% ± 0.90%` | `88.07%` `[85.58%, 90.38%]` |
| **XGBoost** | `78.27% ± 1.02%` | `74.69% ± 0.98%` | `91.07% ± 1.21%` | `75.26%` `[72.23%, 78.03%]` |
| **Decision Tree** | `66.51% ± 0.78%` | `64.24% ± 0.79%` | `77.73% ± 1.09%` | `64.61%` `[61.46%, 67.64%]` |

Paired McNemar's tests (`N_test = 954`): **LogReg vs. SVM = statistical tie (`p = 0.8597`, `16` vs. `16` discordant)**; both significantly outperform **Random Forest (`p = 0.0060` / `0.0161`)**, **XGBoost (`p < 0.0001`)**, and **Decision Tree (`p < 0.0001`)**.

---

## Quantitative Tokenization Analysis & Paired Statistical Significance (`outputs/tokenization_and_stats/`)

Run via `src/tokenization_and_stats.py` and `src/reconcile_tokenization_results.py` (master workbook: `tokenization_and_stats_summary.xlsx`; figures: `figures/quantitative_tokenization_metrics.png`, `figures/paired_macro_f1_diff_forest.png`).

### Quantitative Tokenization Metrics (Identical Raw Docs, `N = 6,265`)

| Parameter | Standard Regex | Whitespace | Devanagari-Safe |
| :--- | :---: | :---: | :---: |
| **Total generated tokens** | `119,675` | `154,442` | `149,739` |
| **Unique vocabulary size** (`min_df=1`) | `6,470` | `40,789` | `32,748` *(−`19.71%` vs. WS)* |
| **Average tokens per document** | `19.10` | `24.65` | `23.90` |
| **Fragmented Marathi word rate** *(50-word reference set)* | `100.00%` (`50/50`) | `0.00%` (`0/50`) | `2.00%` (`1/50`)* |
| **Fragmented Marathi word rate** *(ref. word corpus occurrences)* | `100.00%` | `0.00%` | `0.12%`* |
| **Preservation of combining characters** | **`0.00%`** | `100.00%` | **`99.77%`*** |

*\*Exact audit (`combining_char_loss_breakdown.csv` & `reconciliation_and_tokenization_notes.json`):*
- **Single omitted reference word (`1/50 = 2.00%`):** `पडताळणी` is intentionally removed by boilerplate scrubbing (`strip_watermarks=True`). Without boilerplate scrubbing (`strip_watermarks=False`), **`0 / 50` (`0.00%`)** reference words are fragmented or dropped.
- **`0.23%` combining-character loss (`866 / 369,463` total Devanagari combining chars):** **`823` (`0.2228%`)** from intentional boilerplate/watermark scrubbing and **`43` (`0.0116%`)** from URL/`@handle`/HTML/isolated-mark cleanup.
- **Scope of `100%` Standard regex fragmentation:** Applies specifically to the curated 50-word reference set (words with combining marks) and its corpus occurrences. Across **all `150,039` Marathi word occurrences** in the `N = 6,265` corpus, Standard regex broke/dropped **`145,407` (`96.91%`)** (`56,279` = `37.51%` completely dropped) and kept **`4,632` (`3.09%`)** bare-consonant/vowel words without combining marks intact (e.g., `आज`, `एक`, `करत`, `जर`, `तर`).
- Full 25-word side-by-side outputs: `outputs/tokenization_and_stats/representative_25_marathi_words.csv`; full 50-word audit: `reference_50_marathi_words_audit.csv`.

### Paired Statistical Significance Table (`20` Tests, Global Holm-Bonferroni, Group-Aware Bootstrap `95%` CI, `N_boot = 2,000`)

| Model | Comparison | Macro-F1 difference | 95% CI | Adjusted p-value | Significant? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Support Vector Machine (SVM) | Full text vs. boilerplate-scrubbed text | `-0.0014` | `[-0.0045, +0.0000]` | `1.0000` | No |
| Logistic Regression | Full text vs. boilerplate-scrubbed text | `+0.0000` | `[+0.0000, +0.0000]` | `1.0000` | No |
| Random Forest | Full text vs. boilerplate-scrubbed text | `-0.0014` | `[-0.0045, +0.0000]` | `1.0000` | No |
| XGBoost | Full text vs. boilerplate-scrubbed text | `-0.0029` | `[-0.0074, +0.0000]` | `1.0000` | No |
| Decision Tree | Full text vs. boilerplate-scrubbed text | `-0.0259` | `[-0.0398, -0.0128]` | `0.0030` | **Yes** |
| Support Vector Machine (SVM) | Boilerplate-scrubbed vs. claim-focused text | `-0.0927` | `[-0.1156, -0.0716]` | `<0.0001` | **Yes** |
| Logistic Regression | Boilerplate-scrubbed vs. claim-focused text | `-0.0884` | `[-0.1108, -0.0677]` | `<0.0001` | **Yes** |
| Random Forest | Boilerplate-scrubbed vs. claim-focused text | `-0.1178` | `[-0.1434, -0.0953]` | `<0.0001` | **Yes** |
| XGBoost | Boilerplate-scrubbed vs. claim-focused text | `-0.2446` | `[-0.2740, -0.2165]` | `<0.0001` | **Yes** |
| Decision Tree | Boilerplate-scrubbed vs. claim-focused text | `-0.3237` | `[-0.3564, -0.2914]` | `<0.0001` | **Yes** |
| Support Vector Machine (SVM) | Standard regex vs. Devanagari-safe | `+0.0893` | `[+0.0570, +0.1248]` | `<0.0001` | **Yes** |
| Logistic Regression | Standard regex vs. Devanagari-safe | `+0.0725` | `[+0.0428, +0.1018]` | `<0.0001` | **Yes** |
| Random Forest | Standard regex vs. Devanagari-safe | `+0.0834` | `[+0.0515, +0.1179]` | `<0.0001` | **Yes** |
| XGBoost | Standard regex vs. Devanagari-safe | `+0.0136` | `[-0.0218, +0.0458]` | `1.0000` | No |
| Decision Tree | Standard regex vs. Devanagari-safe | `+0.0320` | `[-0.0080, +0.0680]` | `1.0000` | No |
| Support Vector Machine (SVM) | Whitespace vs. Devanagari-safe | `-0.0149` | `[-0.0358, +0.0064]` | `1.0000` | No |
| Logistic Regression | Whitespace vs. Devanagari-safe | `-0.0008` | `[-0.0206, +0.0197]` | `1.0000` | No |
| Random Forest | Whitespace vs. Devanagari-safe | `+0.0149` | `[-0.0096, +0.0403]` | `1.0000` | No |
| XGBoost | Whitespace vs. Devanagari-safe | `+0.0131` | `[-0.0162, +0.0413]` | `1.0000` | No |
| Decision Tree | Whitespace vs. Devanagari-safe | `+0.1109` | `[+0.0849, +0.1365]` | `<0.0001` | **Yes** |

*(10 of 20 paired comparisons are statistically significant after global Holm-Bonferroni correction. Full McNemar statistics, discordant counts `b`/`c`, raw *p*-values, and within-comparison Holm-5 *p*-values are stored in `outputs/tokenization_and_stats/statistical_significance_detailed.csv`; reconciliation audit is in `table7_vs_table9_reconciliation.csv` — `0.00 pp` mismatch on SVM/LR/RF/DT and `0.01 pp` rounding on XGBoost.)*

### Commands to Re-Run Validation, Quantitative Tokenization & Reconciliation

```powershell
venv\Scripts\python.exe -X utf8 -u src\reviewer_validation_suite.py
venv\Scripts\python.exe -X utf8 -u src\tokenization_and_stats.py
venv\Scripts\python.exe -X utf8 -u src\reconcile_tokenization_results.py
```
