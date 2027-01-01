"""Guide-Requested Quantitative Tokenization Analysis & Statistical Significance Suite.

Non-destructive standalone script — does NOT modify Data/, any existing src/*.py,
or any existing folder under outputs/. All outputs are saved strictly inside:
    outputs/guide_statistical_and_tokenization/

Deliverable 1 — Quantitative Tokenization Analysis (on IDENTICAL raw input documents):
    Compares:
      - Standard regex  : re.findall(r"(?u)\\b\\w\\w+\\b", text)
      - Whitespace      : re.findall(r"[^\\s]+", text)
      - Devanagari-safe : clean_marathi_text(text, strip_watermarks=True).split()
    Computes:
      - Total generated tokens
      - Unique vocabulary size
      - Average tokens per document
      - Fragmented Marathi word rate (on manually curated 50-word Marathi reference set
        AND occurrence-weighted across corpus occurrences of those reference words)
      - Preservation of Devanagari combining characters (U+0900..0903, U+093A..094F,
        U+0951..0957, U+0962..0963)
      - 25 representative Marathi words showing actual outputs from all 3 tokenizers

Deliverable 2 — Statistical Significance Testing (4 comparisons × 5 models = 20 tests):
    On the EXACT IDENTICAL matched-cohort Test Set (N = 954; 727 Real, 227 Fake;
    Train = 4,388; group_id clusters preserved, random_state = 42):
      1. Full text vs. boilerplate-scrubbed text   (Effect of explicit boilerplate removal)
      2. Boilerplate-scrubbed vs. claim-focused    (Effect of claim extraction)
      3. Standard regex vs. Devanagari-safe        (Effect of script-aware preprocessing)
      4. Whitespace vs. Devanagari-safe            (Added benefit of proposed customization)
    Computes for every (Model, Comparison):
      - McNemar's test statistic & raw p-value (exact binomial if b+c < 25 else continuity-corrected chi2)
      - Macro-F1 difference (Target − Baseline)
      - Group-aware paired bootstrap 95% CI for the Macro-F1 difference (2,000 cluster resamples)
      - Holm-Bonferroni adjusted p-value (family = all 20 comparisons; also stores within-comparison Holm)
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from scipy.stats import binomtest, chi2
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CLEANED_CSV,
    FAKE_EXCEL_PATH,
    LABEL_FAKE,
    LABEL_REAL,
    OUTPUTS_DIR,
    RANDOM_STATE,
    REAL_EXCEL_PATH,
)
from src.text_preprocessing import clean_marathi_text, sanitize_for_excel

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)

OUT_DIR = OUTPUTS_DIR / "guide_statistical_and_tokenization"
FIG_DIR = OUT_DIR / "figures"

N_BOOT = 2000

STD_PATTERN = r"(?u)\b\w\w+\b"
WS_PATTERN = r"[^\s]+"
STD_RX = re.compile(STD_PATTERN)
WS_RX = re.compile(WS_PATTERN)

# Devanagari combining characters (anusvara/chandrabindu/visarga, nukta, matras, virama, Vedic/vocalic marks)
COMBINING_DEVA_RE = re.compile(r"[\u0900-\u0903\u093A-\u094F\u0951-\u0957\u0962-\u0963]")

# Claim extraction regexes (identical to src/claim_only_pilot.py)
QUOTE_RE = re.compile(r"“([^”]{15,1200})”|\"([^\"]{15,1200})\"|‘([^’]{15,1200})’")
BAD_QUOTE_RE = re.compile(
    r"(फॅक्ट\s*क्रेसेंडो|क्रेसेंडो|विश्वास\s*न्यू[जझ़]?|विश्वास\s*न्यु[जझ़]?|"
    r"फॅक्ट\s*चेक|पडताळणी|निष्कर्ष|रिव्हर्स\s*इमेज|कीवर्ड\s*सर्च|"
    r"अर्काइव्ह|आर्काइव्ह|तपासणी|तपासादरम्यान|फॅक्टचेक|fact\s*check|archive|"
    r"व्हायरल\s*दावा|दावा\s*खोटा|सत्य\s*पडताळणी)",
    re.I,
)
REAL_DATELINE_RE = re.compile(r"^\s*लोकमत\s*न्यूज\s*नेटवर्क[^:\n]{0,40}:\s*", re.I)

# Manually curated & verified reference set of 50 common valid Marathi words
# (news, politics, social media, and verification vocabulary)
REFERENCE_MARATHI_WORDS: List[str] = [
    "पोलिसांनी", "व्हायरल", "मुख्यमंत्री", "महाराष्ट्रातील", "पडताळणी",
    "अत्याचारातील", "कारवाई", "व्हिडिओ", "निवडणुकीत", "सरकारने",
    "नागरिकांना", "भारतीय", "पुण्यातील", "मुंबईतील", "आरोपींना",
    "तपासणी", "निर्णय", "संदेश", "प्रकरणात", "घटनेच्या",
    "विधानसभा", "राष्ट्रवादी", "काँग्रेस", "भाजपने", "अधिकाऱ्यांनी",
    "विद्यार्थ्यांसाठी", "शाळेत", "आरोग्य", "कोरोना", "रुग्णालयात",
    "पावसामुळे", "जिल्ह्यातील", "तालुक्यातील", "शेतकऱ्यांना", "योजनेचा",
    "आंदोलनाचा", "नेत्यांनी", "म्हटले", "सांगितले", "असल्याचे",
    "झाल्याचे", "मिळाल्याची", "करण्यात", "पाठवण्यात", "दाखवणारा",
    "पाहायला", "सुरुवात", "परिस्थिती", "प्रशासनाने", "बातमी",
]

# First 25 representative words shown in the side-by-side table (>= 20 required)
REPRESENTATIVE_25_WORDS = REFERENCE_MARATHI_WORDS[:25]

MODEL_SPECS = [
    ("svm", "Support Vector Machine (SVM)"),
    ("logistic_regression", "Logistic Regression"),
    ("random_forest", "Random Forest"),
    ("xgboost", "XGBoost"),
    ("decision_tree", "Decision Tree"),
]


def tokenize_std(text: str) -> List[str]:
    return STD_RX.findall(text) if isinstance(text, str) else []


def tokenize_ws(text: str) -> List[str]:
    return WS_RX.findall(text) if isinstance(text, str) else []


def tokenize_deva(text: str) -> List[str]:
    cleaned = clean_marathi_text(text, strip_watermarks=True)
    return cleaned.split() if cleaned else []


def extract_raw_quote(article_text: str) -> str:
    if not isinstance(article_text, str):
        return ""
    for m in QUOTE_RE.finditer(article_text[:2200]):
        raw_q = next((g for g in m.groups() if g is not None), "")
        if not raw_q or BAD_QUOTE_RE.search(raw_q):
            continue
        cleaned_q = clean_marathi_text(raw_q, strip_watermarks=True)
        if len(cleaned_q.split()) >= 5:
            return raw_q.strip()
    return ""


def truncate_raw_by_words(raw_text: str, target_words: int) -> str:
    words = raw_text.split()
    return " ".join(words[:target_words]) if len(words) > target_words else " ".join(words)


def build_tfidf(token_pattern: str, max_features: int = 12000) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=False,
        token_pattern=token_pattern,
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        dtype=np.float32,
    )


def build_clf(slug: str, scale_pos_weight: float, is_full_text: bool) -> Any:
    if slug == "svm":
        return CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000),
            cv=3,
            method="sigmoid",
        )
    if slug == "logistic_regression":
        return LogisticRegression(
            C=5.0 if is_full_text else 2.0,
            class_weight="balanced",
            max_iter=2000,
            solver="liblinear",
            random_state=RANDOM_STATE,
        )
    if slug == "random_forest":
        return RandomForestClassifier(
            n_estimators=250, max_depth=None, min_samples_leaf=1,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
        )
    if slug == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=15, min_samples_leaf=1, class_weight="balanced", random_state=RANDOM_STATE,
        )
    if slug == "xgboost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=120,
            max_depth=6 if is_full_text else 4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.35 if is_full_text else 0.5,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            max_bin=64,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(slug)


def holm_bonferroni(pvals: List[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserving input order)."""
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def mcnemar_paired(y_true: np.ndarray, pred_base: np.ndarray, pred_new: np.ndarray) -> Dict[str, Any]:
    """Paired McNemar's test (exact binomial if discordant < 25, else chi2 w/ continuity corr)."""
    ok_base = pred_base == y_true
    ok_new = pred_new == y_true
    b = int(np.sum(ok_new & (~ok_base)))   # New correct, Base wrong
    c = int(np.sum((~ok_new) & ok_base))   # Base correct, New wrong
    n_disc = b + c
    if n_disc == 0:
        return {"b_new_only": b, "c_base_only": c, "discordant": 0, "mcnemar_stat": 0.0, "raw_p": 1.0, "test_method": "no_discordant"}
    if n_disc < 25:
        p = float(binomtest(min(b, c), n=n_disc, p=0.5).pvalue)
        return {"b_new_only": b, "c_base_only": c, "discordant": n_disc, "mcnemar_stat": float(min(b, c)), "raw_p": p, "test_method": "exact_binomial"}
    stat = ((abs(b - c) - 1.0) ** 2) / n_disc
    p = float(1.0 - chi2.cdf(stat, df=1))
    return {"b_new_only": b, "c_base_only": c, "discordant": n_disc, "mcnemar_stat": round(float(stat), 4), "raw_p": p, "test_method": "chi2_cc"}


def group_aware_paired_bootstrap_ci(
    y_true: np.ndarray,
    group_ids: np.ndarray,
    pred_base: np.ndarray,
    pred_new: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = RANDOM_STATE,
) -> Tuple[float, float, float]:
    """Group-aware paired bootstrap 95% CI for Macro-F1(new) - Macro-F1(base)."""
    unique_groups, inv = np.unique(group_ids, return_inverse=True)
    n_groups = len(unique_groups)
    # Map each group index to its row indices once for speed
    grp_rows: List[np.ndarray] = [[] for _ in range(n_groups)]  # type: ignore[assignment]
    for row_i, g_i in enumerate(inv):
        grp_rows[g_i].append(row_i)
    grp_rows_arr = [np.array(idxs, dtype=np.int32) for idxs in grp_rows]

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        sampled_g = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([grp_rows_arr[g] for g in sampled_g])
        yt = y_true[idx]
        f_new = f1_score(yt, pred_new[idx], average="macro", zero_division=0)
        f_base = f1_score(yt, pred_base[idx], average="macro", zero_division=0)
        diffs[bi] = f_new - f_base

    obs_diff = float(f1_score(y_true, pred_new, average="macro", zero_division=0) - f1_score(y_true, pred_base, average="macro", zero_division=0))
    lo = float(np.percentile(diffs, 2.5))
    hi = float(np.percentile(diffs, 97.5))
    return obs_diff, lo, hi


def style_excel(path: Path) -> None:
    wb = openpyxl.load_workbook(path)
    fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    font = Font(color="FFFFFF", bold=True, size=10)
    for ws in wb.worksheets:
        for cell in ws[1]:
            cell.fill = fill
            cell.font = font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[1].height = 24
        ws.freeze_panes = "A2"
        for col in ws.columns:
            letter = col[0].column_letter
            max_len = 10
            for cell in col[:100]:
                val = "" if cell.value is None else str(cell.value)
                max_len = max(max_len, min(55, len(val) + 3))
            ws.column_dimensions[letter].width = max_len
    wb.save(path)


def plot_stats_forest(stats_df: pd.DataFrame, out_path: Path) -> None:
    """Horizontal forest plot of Macro-F1 difference + group-aware 95% CI across all 20 tests."""
    fig, ax = plt.subplots(figsize=(10.5, 8.8), dpi=300)
    labels = [f"{r['Model']} | {r['Comparison_Short']}" for _, r in stats_df.iterrows()][::-1]
    diffs = stats_df["Diff_Num"].values[::-1]
    lows = stats_df["CI_Low"].values[::-1]
    highs = stats_df["CI_High"].values[::-1]
    sigs = stats_df["Significant?"].values[::-1]

    y = np.arange(len(labels))
    xerr_low = diffs - lows
    xerr_high = highs - diffs
    colors = ["#0d9488" if s == "Yes" else "#64748b" for s in sigs]

    ax.axvline(0.0, color="#dc2626", linestyle="--", lw=1.2)
    for yi, d, el, eh, c in zip(y, diffs, xerr_low, xerr_high, colors):
        ax.errorbar(d, yi, xerr=[[el], [eh]], fmt="o", color=c, ecolor=c, elinewidth=1.8, capsize=3.5, markersize=5.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.set_xlabel("Macro-F1 Difference (Target − Baseline) with Group-Aware 95% Bootstrap CI", fontsize=10, fontweight="bold")
    ax.set_title("Paired Statistical Comparisons — Macro-F1 Differences (20 Tests, Holm-Adjusted)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_tokenization_metrics(tok_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6), dpi=300)
    names = ["Standard Regex", "Whitespace", "Devanagari-Safe"]
    colors = ["#dc2626", "#d97706", "#0d9488"]

    panels = [
        (axes[0], "Unique_Vocabulary_Size", "Unique Vocabulary Size", "{:,.0f}"),
        (axes[1], "Fragmented_Ref_Word_Rate_Pct", "Fragmented Marathi Word Rate (%)", "{:.1f}%"),
        (axes[2], "Combining_Char_Preservation_Pct", "Combining Char Preservation (%)", "{:.2f}%"),
    ]
    for ax, col, title, fmt in panels:
        vals = tok_df[col].values
        bars = ax.bar(names, vals, color=colors, width=0.58)
        ymax = max(vals) * 1.18 if max(vals) > 0 else 1.0
        ax.set_ylim(0, min(115, ymax) if "Pct" in col else ymax)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.tick_params(axis="x", rotation=12, labelsize=9)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Quantitative Tokenization Analysis on Identical Documents (Matched Cohort, N=6,265)", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading existing matched-cohort datasets (read-only)...")
    pilot_df = pd.read_csv(OUTPUTS_DIR / "claim_only_pilot" / "claim_only_dataset.csv", dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    pilot_df["label"] = pilot_df["label"].astype(int)
    pilot_df["pilot_word_count"] = pilot_df["pilot_word_count"].astype(int)

    cleaned_df = pd.read_csv(CLEANED_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    mc_df = pilot_df.merge(
        cleaned_df[["article_id", "clean_text_raw", "clean_text_debiased"]],
        on="article_id",
        how="inner",
    )
    assert len(mc_df) == len(pilot_df), "Matched cohort merge mismatch!"

    fake_raw = pd.read_excel(FAKE_EXCEL_PATH, engine="openpyxl")[["article_id", "title", "article_text"]]
    real_raw = pd.read_excel(REAL_EXCEL_PATH, engine="openpyxl")[["article_id", "title", "article_text"]]
    fake_raw["article_id"] = fake_raw["article_id"].astype(str).str.strip()
    real_raw["article_id"] = real_raw["article_id"].astype(str).str.strip()
    raw_map = pd.concat([fake_raw, real_raw], ignore_index=True).drop_duplicates("article_id").set_index("article_id")

    # Build IDENTICAL raw input documents for the matched cohort (claim / length-matched lead)
    raw_docs: List[str] = []
    for aid, lbl, pwc in zip(mc_df["article_id"], mc_df["label"], mc_df["pilot_word_count"]):
        r_body = "" if pd.isna(raw_map.loc[aid, "article_text"]) else str(raw_map.loc[aid, "article_text"])
        r_title = "" if pd.isna(raw_map.loc[aid, "title"]) else str(raw_map.loc[aid, "title"])
        if lbl == LABEL_FAKE:
            raw_docs.append(extract_raw_quote(r_body))
        else:
            b = REAL_DATELINE_RE.sub("", r_body).strip()
            src = b if len(b.split()) >= 5 else r_title
            raw_docs.append(truncate_raw_by_words(src, int(pwc)))
    mc_df["raw_identical_doc"] = raw_docs

    # ==================================================================
    # DELIVERABLE 1: QUANTITATIVE TOKENIZATION ANALYSIS
    # ==================================================================
    logger.info("[1/2] Quantitative Tokenization Analysis on %d identical raw documents...", len(mc_df))
    ref_set = set(REFERENCE_MARATHI_WORDS)
    input_comb_total = sum(len(COMBINING_DEVA_RE.findall(d)) for d in raw_docs)

    tok_rows = []
    tok_functions = [
        ("Standard regex", tokenize_std),
        ("Whitespace", tokenize_ws),
        ("Devanagari-safe", tokenize_deva),
    ]

    for tok_name, fn in tok_functions:
        total_toks = 0
        vocab: set[str] = set()
        preserved_comb = 0
        for d in raw_docs:
            toks = fn(d)
            total_toks += len(toks)
            vocab.update(toks)
            for t in toks:
                preserved_comb += len(COMBINING_DEVA_RE.findall(t))

        # Reference-set fragmentation (50 manually curated valid Marathi words)
        ref_frag_cnt = sum(1 for w in REFERENCE_MARATHI_WORDS if fn(w) != [w])

        # Occurrence-weighted fragmentation over corpus words matching reference set (after stripping edge punct)
        occ_total = 0
        occ_frag = 0
        for d in raw_docs:
            for raw_w in d.split():
                norm_w = clean_marathi_text(raw_w, strip_watermarks=False)
                if norm_w in ref_set:
                    occ_total += 1
                    if fn(norm_w) != [norm_w]:
                        occ_frag += 1

        tok_rows.append({
            "Tokenizer": tok_name,
            "Input_Documents": int(len(raw_docs)),
            "Total_Generated_Tokens": int(total_toks),
            "Unique_Vocabulary_Size": int(len(vocab)),
            "Average_Tokens_Per_Document": round(total_toks / len(raw_docs), 2),
            "Ref_Set_Size": len(REFERENCE_MARATHI_WORDS),
            "Ref_Set_Fragmented_Count": int(ref_frag_cnt),
            "Fragmented_Ref_Word_Rate_Pct": round(100.0 * ref_frag_cnt / len(REFERENCE_MARATHI_WORDS), 2),
            "Corpus_Ref_Occurrences": int(occ_total),
            "Corpus_Ref_Fragmented_Rate_Pct": round(100.0 * occ_frag / max(1, occ_total), 2),
            "Input_Combining_Chars": int(input_comb_total),
            "Preserved_Combining_Chars": int(preserved_comb),
            "Combining_Char_Preservation_Pct": round(100.0 * preserved_comb / max(1, input_comb_total), 2),
        })

    tok_metrics_df = pd.DataFrame(tok_rows)
    tok_metrics_df.to_csv(OUT_DIR / "tokenization_quantitative_table.csv", index=False, encoding="utf-8-sig")

    # 25 representative Marathi words side-by-side table
    word_rows = []
    for w in REPRESENTATIVE_25_WORDS:
        o_std = tokenize_std(w)
        o_ws = tokenize_ws(w)
        o_deva = tokenize_deva(w)
        word_rows.append({
            "Marathi_Word": w,
            "Combining_Chars": int(len(COMBINING_DEVA_RE.findall(w))),
            "Standard_Regex_Output": " | ".join(o_std) if o_std else "<DROPPED>",
            "Standard_Regex_Intact": "Yes" if o_std == [w] else "No",
            "Whitespace_Output": " | ".join(o_ws) if o_ws else "<DROPPED>",
            "Whitespace_Intact": "Yes" if o_ws == [w] else "No",
            "Devanagari_Safe_Output": " | ".join(o_deva) if o_deva else "<DROPPED>",
            "Devanagari_Safe_Intact": "Yes" if o_deva == [w] else "No",
        })
    words_25_df = pd.DataFrame(word_rows)
    words_25_df.to_csv(OUT_DIR / "representative_25_marathi_words.csv", index=False, encoding="utf-8-sig")

    # Full 50-word reference set verification CSV
    ref_rows = []
    for w in REFERENCE_MARATHI_WORDS:
        o_std, o_ws, o_deva = tokenize_std(w), tokenize_ws(w), tokenize_deva(w)
        ref_rows.append({
            "Reference_Word": w,
            "Combining_Chars": int(len(COMBINING_DEVA_RE.findall(w))),
            "Std_Regex": " | ".join(o_std) if o_std else "<DROPPED>",
            "Std_Fragmented": int(o_std != [w]),
            "Whitespace": " | ".join(o_ws) if o_ws else "<DROPPED>",
            "WS_Fragmented": int(o_ws != [w]),
            "Devanagari_Safe": " | ".join(o_deva) if o_deva else "<DROPPED>",
            "Deva_Fragmented": int(o_deva != [w]),
        })
    ref_50_df = pd.DataFrame(ref_rows)
    ref_50_df.to_csv(OUT_DIR / "reference_50_marathi_words_audit.csv", index=False, encoding="utf-8-sig")

    # ==================================================================
    # DELIVERABLE 2: STATISTICAL SIGNIFICANCE TESTING (4 × 5 = 20 TESTS)
    # ==================================================================
    logger.info("[2/2] Running all 4 comparisons × 5 models on IDENTICAL N=954 test IDs (%d group-aware bootstraps)...", N_BOOT)
    tr_mc = mc_df[mc_df["split"] == "train"].reset_index(drop=True)
    te_mc = mc_df[mc_df["split"] == "test"].reset_index(drop=True)
    y_tr = tr_mc["label"].values
    y_te = te_mc["label"].values
    g_te = te_mc["group_id"].values
    spw = float((y_tr == LABEL_REAL).sum() / max(1, (y_tr == LABEL_FAKE).sum()))

    conditions = {
        "FULL_DEVA":   (tr_mc["clean_text_raw"].values, tr_mc["clean_text_raw"].values, te_mc["clean_text_raw"].values, r"[^\s]+", True),
        "DEBIAS_DEVA": (tr_mc["clean_text_debiased"].values, tr_mc["clean_text_debiased"].values, te_mc["clean_text_debiased"].values, r"[^\s]+", True),
        "CLAIM_STD":   (tr_mc["raw_identical_doc"].values, tr_mc["raw_identical_doc"].values, te_mc["raw_identical_doc"].values, STD_PATTERN, False),
        "CLAIM_WS":    (tr_mc["raw_identical_doc"].values, tr_mc["raw_identical_doc"].values, te_mc["raw_identical_doc"].values, WS_PATTERN, False),
        "CLAIM_DEVA":  (tr_mc["pilot_text"].values, tr_mc["pilot_text"].values, te_mc["pilot_text"].values, r"[^\s]+", False),
    }

    preds: Dict[Tuple[str, str], np.ndarray] = {}
    macro_f1s: Dict[Tuple[str, str], float] = {}
    accs: Dict[Tuple[str, str], float] = {}

    for cond_key, (_, tr_txt, te_txt, pattern, is_full) in conditions.items():
        vec = build_tfidf(token_pattern=pattern, max_features=12000)
        X_tr = vec.fit_transform(tr_txt).tocsr()
        X_te = vec.transform(te_txt).tocsr()
        for slug, _ in MODEL_SPECS:
            clf = build_clf(slug, spw, is_full_text=is_full).fit(X_tr, y_tr)
            yp = clf.predict(X_te)
            preds[(slug, cond_key)] = yp
            macro_f1s[(slug, cond_key)] = float(f1_score(y_te, yp, average="macro", zero_division=0))
            accs[(slug, cond_key)] = float(accuracy_score(y_te, yp))
        logger.info("  Fitted & predicted all 5 models for condition '%s'", cond_key)

    # Exact 4 comparisons specified by the Ph.D. guide (Target − Baseline)
    comparisons = [
        ("Full text vs. boilerplate-scrubbed text",   "Full→Debias",   "FULL_DEVA",   "DEBIAS_DEVA", "Effect of explicit boilerplate removal"),
        ("Boilerplate-scrubbed vs. claim-focused text", "Debias→Claim", "DEBIAS_DEVA", "CLAIM_DEVA",  "Effect of claim extraction"),
        ("Standard regex vs. Devanagari-safe",        "Std→DevaSafe",  "CLAIM_STD",   "CLAIM_DEVA",  "Effect of script-aware preprocessing"),
        ("Whitespace vs. Devanagari-safe",            "WS→DevaSafe",   "CLAIM_WS",    "CLAIM_DEVA",  "Added benefit of proposed customization"),
    ]

    detail_rows: List[Dict[str, Any]] = []
    for comp_name, comp_short, c_base, c_new, purpose in comparisons:
        for slug, display_name in MODEL_SPECS:
            pb = preds[(slug, c_base)]
            pn = preds[(slug, c_new)]
            mc_res = mcnemar_paired(y_te, pb, pn)
            obs_diff, ci_lo, ci_hi = group_aware_paired_bootstrap_ci(y_te, g_te, pb, pn, n_boot=N_BOOT, seed=RANDOM_STATE)
            detail_rows.append({
                "Model": display_name,
                "Model_Slug": slug,
                "Comparison": comp_name,
                "Comparison_Short": comp_short,
                "Purpose": purpose,
                "Baseline_Cond": c_base,
                "Target_Cond": c_new,
                "Base_Acc": round(accs[(slug, c_base)], 4),
                "Target_Acc": round(accs[(slug, c_new)], 4),
                "Base_MacroF1": round(macro_f1s[(slug, c_base)], 4),
                "Target_MacroF1": round(macro_f1s[(slug, c_new)], 4),
                "Diff_Num": round(obs_diff, 4),
                "CI_Low": round(ci_lo, 4),
                "CI_High": round(ci_hi, 4),
                "Macro-F1 difference": f"{obs_diff:+.4f}",
                "95% CI": f"[{ci_lo:+.4f}, {ci_hi:+.4f}]",
                "b_Target_Only_Correct": mc_res["b_new_only"],
                "c_Base_Only_Correct": mc_res["c_base_only"],
                "Discordant_Total": mc_res["discordant"],
                "McNemar_Statistic": mc_res["mcnemar_stat"],
                "McNemar_Method": mc_res["test_method"],
                "Raw_p_value": mc_res["raw_p"],
            })

    stats_df = pd.DataFrame(detail_rows)

    # Global Holm-Bonferroni adjustment across ALL 20 tests
    stats_df["Holm_Adj_p_Global20"] = holm_bonferroni(stats_df["Raw_p_value"].tolist())

    # Secondary within-comparison Holm (across the 5 models per comparison)
    within_holm = [0.0] * len(stats_df)
    for comp_name, _, _, _, _ in comparisons:
        idxs = stats_df.index[stats_df["Comparison"] == comp_name].tolist()
        adj = holm_bonferroni(stats_df.loc[idxs, "Raw_p_value"].tolist())
        for i_row, a_val in zip(idxs, adj):
            within_holm[i_row] = a_val
    stats_df["Holm_Adj_p_Within5"] = within_holm

    stats_df["Adjusted p-value"] = stats_df["Holm_Adj_p_Global20"].map(lambda p: "<0.0001" if p < 0.0001 else f"{p:.4f}")
    stats_df["Raw_p_fmt"] = stats_df["Raw_p_value"].map(lambda p: "<0.0001" if p < 0.0001 else f"{p:.4f}")
    stats_df["Significant?"] = stats_df["Holm_Adj_p_Global20"].map(lambda p: "Yes" if p < 0.05 else "No")

    # Save detailed table + EXACT guide-requested 6-column table
    stats_df.to_csv(OUT_DIR / "statistical_significance_detailed.csv", index=False, encoding="utf-8-sig")
    guide_cols = ["Model", "Comparison", "Macro-F1 difference", "95% CI", "Adjusted p-value", "Significant?"]
    guide_table_df = stats_df[guide_cols].copy()
    guide_table_df.to_csv(OUT_DIR / "guide_required_statistics_table.csv", index=False, encoding="utf-8-sig")

    # Meta JSON
    meta = {
        "input_documents_for_tokenization": int(len(raw_docs)),
        "matched_cohort_train": int(len(tr_mc)),
        "matched_cohort_test": int(len(te_mc)),
        "unique_test_groups": int(len(np.unique(g_te))),
        "bootstrap_resamples": N_BOOT,
        "random_state": RANDOM_STATE,
        "holm_family_size": int(len(stats_df)),
        "sign_convention": "Macro-F1 difference = Target_Cond - Baseline_Cond",
        "tokenization_definitions": {
            "Standard regex": STD_PATTERN,
            "Whitespace": WS_PATTERN,
            "Devanagari-safe": "clean_marathi_text(text, strip_watermarks=True).split()",
        },
        "reference_word_count": len(REFERENCE_MARATHI_WORDS),
        "note": "All 3 tokenizers ran on identical raw documents. Note: Standard regex ran on raw_identical_doc directly to maintain strict input identity.",
    }
    (OUT_DIR / "methodology_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Figures
    plot_tokenization_metrics(tok_metrics_df, FIG_DIR / "quantitative_tokenization_metrics.png")
    plot_stats_forest(stats_df, FIG_DIR / "paired_macro_f1_diff_forest.png")

    # Master Excel workbook
    xlsx_path = OUT_DIR / "guide_tokenization_and_stats_summary.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
        tok_metrics_df.to_excel(w, sheet_name="1_Tokenization_Metrics", index=False)
        words_25_df.to_excel(w, sheet_name="1_25_Marathi_Words", index=False)
        ref_50_df.to_excel(w, sheet_name="1_50_Ref_Words_Audit", index=False)
        guide_table_df.to_excel(w, sheet_name="2_Guide_Stats_Table", index=False)
        stats_df.to_excel(w, sheet_name="2_Detailed_Stats_All20", index=False)
    style_excel(xlsx_path)

    print("\n=== QUANTITATIVE TOKENIZATION TABLE (IDENTICAL N=6,265 RAW DOCS) ===")
    print(tok_metrics_df[["Tokenizer", "Total_Generated_Tokens", "Unique_Vocabulary_Size", "Average_Tokens_Per_Document", "Fragmented_Ref_Word_Rate_Pct", "Corpus_Ref_Fragmented_Rate_Pct", "Combining_Char_Preservation_Pct"]].to_string(index=False))

    print("\n=== 25 REPRESENTATIVE MARATHI WORDS ===")
    print(words_25_df.to_string(index=False))

    print("\n=== GUIDE-REQUESTED STATISTICAL TABLE (20 PAIRED TESTS, GLOBAL HOLM) ===")
    print(guide_table_df.to_string(index=False))

    logger.info("Finished in %.1fs! Saved workbook: %s", time.time() - t_all, xlsx_path)


if __name__ == "__main__":
    main()
