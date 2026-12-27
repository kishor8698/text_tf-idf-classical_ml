# Marathi Fake News Detection (Text-Only) Using TF-IDF and Traditional Machine Learning

A clean, reproducible, leak-free research pipeline for **text-only** Marathi Fake News Detection built from two master Excel datasets. The pipeline filters strictly to **Marathi / Devanagari-only text** (removing all English/Latin text, URLs, digits, and punctuation), extracts Devanagari-safe **Word TF-IDF** features inside leak-free `StratifiedGroupKFold` pipelines, and trains and evaluates five traditional machine learning classifiers:

1. **Support Vector Machine (SVM)** — `CalibratedClassifierCV(LinearSVC)`
2. **Random Forest** — `RandomForestClassifier`
3. **Decision Tree** — `DecisionTreeClassifier`
4. **Logistic Regression** — `LogisticRegression`
5. **XGBoost** — `XGBClassifier` (`tree_method="hist"`, `max_bin=64`)

This is a **strictly text-only study**: only `title` and `article_text` are used, and `image_path` is completely ignored. Original Excel files inside `Data/` are never modified.

---

## Class Label Convention

Used consistently across every CSV/Excel artifact, vectorizer, model, metric, classification report, and plot:

| Numeric Label | Class Name | Role in Binary Metrics & ROC-AUC |
| :---: | :--- | :--- |
| **`0`** | **Real News (`REAL`)** | Negative class |
| **`1`** | **Fake News (`FAKE`)** | **Positive class** (`pos_label=1` for Precision, Recall, F1, and ROC-AUC from `P(label=1 \| x)`) |

---

## Raw Dataset Audit & Label Mapping Decisions

Both original Excel datasets were inspected prior to processing (full logs in `outputs/dataset_summary/`):

| Dataset | File | Raw Rows | Columns | Missing `article_text` | Source Domains |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Fake News** | `Data/Marathi_FakeNews_dataset/fake_news_master_dataset.xlsx` | `3,053` | 7 | `32` | `marathi.factcrescendo.com` (`2,222`), `www.vishvasnews.com` (`831`) |
| **Real News** | `Data/Marathi_RealNews_dataset/real_news_master_dataset.xlsx` | `4,828` | 7 | `11` | `www.lokmat.com` (`4,434`), `deshdoot.com` (`394`) |
| **Combined** | — | **`7,881`** | 7 | `43` | 100% disjoint source domains |

### Data Cleaning & Filtering Summary
- **Label Inspection (`label_mapping_log.csv`):**
  - Real dataset: all `4,828` rows labeled `'Real'` → mapped to **`0`**.
  - Fake dataset contained **26 distinct raw label values** (including Excel-parsed boolean `False` × `82`, bilingual Marathi/English variants such as `'FALSE HEADLINE/चुकीचे शीर्षक'`, `'Mixture/अर्धसत्य'`, `'False (असत्य)'`, `'Missing-Context'`, `'PARTLY FALSE'`, etc.).
  - **Excluded `39` ambiguous / verified-true rows** inside the Fake file (`'True'` × `33`, `'True (सत्य)'` × `1`, `'Explainer'` × `4`, `'Insight'` × `1`) to prevent direct label noise. Every excluded row is documented in `outputs/dataset_summary/excluded_rows.csv`.
- **Marathi-Only Filtering:**
  - Unicode NFC normalization; strips URLs, emails, `@handles`, HTML tags, ASCII (`0–9`) & Devanagari (`०–९`) digits, dandas (`।`, `॥`), punctuation, control chars, and **all English/Latin letters (`A–Z`, `a–z`)**.
  - Preserves meaningful Marathi words (including negation words such as `नाही`) and keeps Devanagari vowel signs/matras attached via `token_pattern=r"[^\s]+"`.
  - Excluded **`1` non-Marathi row** (`MAR_FAKE_0473`, `'Slotssport'`, `0` Devanagari words).
  - Retained **`42` rows with missing `article_text`** where valid Marathi `title` text (`8–13` words) was available.
- **Exact Deduplication:** Removed **`2` exact cleaned Marathi text duplicates** (keeping the longest record deterministically).
- **Automated Verification:** **`0` ASCII/English letters** remain in any cleaned text row or any fitted TF-IDF vocabulary.
- **Final Consolidated Dataset:** **`7,839` clean Marathi-only articles** (`4,828` Real [`61.59%`] | `3,011` Fake [`38.41%`]); median length: `261` Marathi words (Real) vs `321` words (Fake).

---

## Anti-Leakage Methodology & Splits

1. **Near-Duplicate Clustering (`group_id`):** Unsupervised TF-IDF cosine similarity (`≥ 0.90`) identified **`46` near-duplicate pairs** forming **`39` multi-article clusters** (`0` cross-class pairs). All articles in the same cluster are forced into the **same split**.
2. **Group-Aware Stratified 70% / 15% / 15% Split (`random_state=42`):**

| Split | Total Articles | Unique Groups | % of Dataset | Real News (`0`) | Real % | Fake News (`1`) | Fake % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (70%)** | `5,487` | `5,457` | `70.00%` | `3,377` | `61.55%` | `2,110` | `38.45%` |
| **Validation (15%)** | `1,175` | `1,170` | `14.99%` | `724` | `61.62%` | `451` | `38.38%` |
| **Test (15%)** | `1,177` | `1,170` | `15.01%` | `727` | `61.77%` | `450` | `38.23%` |
| **Total** | **`7,839`** | **`7,797`** | **`100.00%`** | **`4,828`** | **`61.59%`** | **`3,011`** | **`38.41%`** |

3. **Automated Post-Split Leakage Audit (`outputs/splits/split_leakage_audit.json`):**
   - `article_id` overlap: **`0` / `0` / `0`**
   - `group_id` overlap: **`0` / `0` / `0`**
   - Exact cleaned text overlap: **`0` / `0` / `0`**
   - Max cross-split TF-IDF cosine (Train vocabulary): Train–Val = `0.8854`, Train–Test = `0.8525`, Val–Test = `0.7764` (**`0` pairs ≥ `0.90`**).
4. **TF-IDF Fit Strictly Inside CV Folds:** 5-fold `StratifiedGroupKFold` on `group_id` inside the Training split only. The Test split (`outputs/splits/test.csv`) is **untouched until final evaluation**.
5. **Two-Experiment Source-Bias Ablation:**
   - **Experiment A (`Exp_A_Marathi_Only`):** Clean Marathi-only `title + article_text`.
   - **Experiment B (`Exp_B_Marathi_Debiased`):** Same text with audited fact-check publisher names (`फॅक्ट क्रेसेंडो`, `विश्वास न्यूज`), verification/verdict terms (`पडताळणी`, `निष्कर्ष`, `खोटा`/`खोटी`/`खोटे`/`खोट्या`, `अफवा`, `चुकीचे`, `भ्रामक`, `निराधार`, `दिशाभूल`), and portal branding (`लोकमत`, `देशदूत`, `सकाळ`, `लोकसत्ता`, `पुढारी`) scrubbed. Raw boilerplate hit rate: **Fake = `98.74%` vs Real = `37.30%`**.

---

## TF-IDF Feature Extraction Configuration

Devanagari-safe word-level TF-IDF (`src/config.py`):
- `token_pattern = r"[^\s]+"` (preserves Marathi vowel signs/matras)
- `lowercase = False` (Devanagari is caseless; ASCII already removed)
- `sublinear_tf = True`, `min_df = 2`, `max_df = 0.95`, `dtype = float32`
- `ngram_range = (1, 1)` or `(1, 2)` tuned for linear models (`max_features = 20,000`); `(1, 2)` for tree models (`max_features = 12,000`)
- Standalone fitted vectorizers saved at `outputs/vectorizers/tfidf_vectorizer_exp_a.joblib` and `tfidf_vectorizer_exp_b.joblib` (fit strictly on Training data only).

> **Note on Character N-Grams:** An initial trial with a `45,000`-feature Word + Character (`char_wb` 3–5) `FeatureUnion` caused CPU histogram training in XGBoost to take `11,303.65s` (>3 hours) on full-length Marathi articles (~`2,065` chars/article, `11.3M` total chars in Train). Switching to unified Word TF-IDF matching the reference `visual/` pipeline achieved apples-to-apples comparisons across all 5 models in minutes.

---

## Final Results — Untouched Test Set (`N = 1,177`)

### Experiment A — Primary (`Exp_A_Marathi_Only`, `0` English tokens)

| Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Macro-F1 | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.9983** | 0.9978 | **0.9978** | **0.9978** | **0.9982** | **1.0000** | 726 | 1 | 1 | 449 |
| **Random Forest** | 0.9975 | **1.0000** | 0.9933 | 0.9967 | 0.9973 | **1.0000** | 727 | 0 | 3 | 447 |
| **Support Vector Machine (SVM)** | 0.9966 | **1.0000** | 0.9911 | 0.9955 | 0.9964 | **1.0000** | 727 | 0 | 4 | 446 |
| **Logistic Regression** | 0.9958 | **1.0000** | 0.9889 | 0.9944 | 0.9955 | **1.0000** | 727 | 0 | 5 | 445 |
| **Decision Tree** | 0.9941 | 0.9911 | 0.9933 | 0.9922 | 0.9937 | 0.9939 | 723 | 4 | 3 | 447 |

### Experiment B — Boilerplate & Verdict Scrubbed (`Exp_B_Marathi_Debiased`, `N = 1,177`)

| Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Macro-F1 | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine (SVM)** | **0.9958** | **1.0000** | **0.9889** | **0.9944** | **0.9955** | **0.9999** | 727 | 0 | 5 | 445 |
| **Logistic Regression** | **0.9958** | **1.0000** | **0.9889** | **0.9944** | **0.9955** | 0.9998 | 727 | 0 | 5 | 445 |
| **XGBoost** | **0.9958** | **1.0000** | **0.9889** | **0.9944** | **0.9955** | 0.9995 | 727 | 0 | 5 | 445 |
| **Random Forest** | 0.9881 | 0.9823 | 0.9867 | 0.9845 | 0.9874 | 0.9995 | 719 | 8 | 6 | 444 |
| **Decision Tree** | 0.9771 | 0.9753 | 0.9644 | 0.9698 | 0.9757 | 0.9729 | 716 | 11 | 16 | 434 |

### Ablation Delta (Exp B − Exp A on Untouched Test Set)
- **Decision Tree:** `Macro-F1` dropped **`-0.0180`** (`0.9937 → 0.9757`), `ROC-AUC` dropped **`-0.0210`**.
- **Random Forest:** `Macro-F1` dropped **`-0.0099`** (`0.9973 → 0.9874`).
- **XGBoost:** `Macro-F1` dropped **`-0.0027`** (`0.9982 → 0.9955`).
- **SVM / Logistic Regression:** dropped **`-0.0009` / `0.0000`**.

---

---

## Project Structure

```text
text/
├── Data/                                   # Original master Excel files (READ-ONLY)
│   ├── Marathi_FakeNews_dataset/fake_news_master_dataset.xlsx
│   └── Marathi_RealNews_dataset/real_news_master_dataset.xlsx
├── src/
│   ├── config.py                           # Centralized paths, labels, seeds & TF-IDF config
│   ├── text_preprocessing.py               # Marathi-only Unicode cleaning & transparent label mapper
│   ├── prepare_data.py                     # Raw audit, cleaning, dedup & near-duplicate clustering
│   ├── prepare_splits.py                   # Group-aware stratified 70/15/15 split + leakage audit
│   ├── train_models.py                     # Leak-free TF-IDF + 5-fold StratifiedGroupKFold training
│   ├── evaluate_models.py                  # Untouched test eval, 300-DPI plots & research_summary.xlsx
│   └── run_pipeline.py                     # End-to-end runner
├── outputs/
│   ├── dataset_summary/                    # Audit JSON/CSV, label mapping log, excluded rows, env versions
│   ├── processed/                          # Consolidated marathi_news_cleaned (.csv & .xlsx)
│   ├── splits/                             # train/val/test (.csv & .xlsx), split_summary.csv, leakage JSON
│   ├── vectorizers/                        # Standalone Train-fit TF-IDF vectorizers (Exp A & Exp B)
│   ├── models/                             # Saved Exp A Pipelines + debiased/ (Exp B Pipelines)
│   ├── results/                            # Validation/Test CSVs, CV JSONs, reports & research_summary.xlsx
│   └── figures/                            # 300-DPI confusion matrices, ROC, comparison & top-terms plots
├── requirements.txt                        # Exact pinned Python 3.14 package versions
├── README.md
└── venv/                                   # Existing Python 3.14 virtual environment
```

---

## Environment Setup & Execution Commands

### Activate Existing Virtual Environment (PowerShell)
```powershell
venv\Scripts\Activate.ps1
```

### Install Dependencies (already installed in `venv`)
```powershell
venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run End-to-End Pipeline
```powershell
venv\Scripts\python.exe -X utf8 -u src\run_pipeline.py
```

### Or Run Individual Steps in Order
```powershell
venv\Scripts\python.exe -X utf8 -u src\prepare_data.py
venv\Scripts\python.exe -X utf8 -u src\prepare_splits.py
venv\Scripts\python.exe -X utf8 -u src\train_models.py
venv\Scripts\python.exe -X utf8 -u src\evaluate_models.py
```

Primary deliverable to present to your Ph.D. guide: **`outputs\results\research_summary.xlsx`** and figures inside **`outputs\figures\`**.
