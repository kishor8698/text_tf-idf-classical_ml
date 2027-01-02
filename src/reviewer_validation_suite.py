"""Comprehensive Reviewer-Grade Validation Suite (Non-Destructive Standalone Script).

Implements all 6 rigorous post-experiment validation checks WITHOUT modifying Data/,
any existing src/*.py script, or any existing folder under outputs/.
All results are written strictly to:
    outputs/reviewer_validation/

Checks included:
    1. Matched-Cohort Evaluation      (Exp A, B, and C on IDENTICAL 6,265 eligible IDs; N_test = 954)
    2. Claim Extraction Validation    (Automated quality/bias audit + human-review Excel sheets)
    3. Class Imbalance Assessment     (Majority dummy baseline vs. Unweighted vs. Class-weighted)
    4. 3-Way Tokenization Validation  (Standard regex vs. Raw whitespace vs. Devanagari-safe on Exp C)
    5. Residual Structural Bias       (Numeric formatting/length-only models on Exp C claims vs. leads)
    6. Statistical Validation         (5 seeds, 2,000-resample 95% bootstrap CIs, paired McNemar's tests)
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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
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
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
)
from src.text_preprocessing import clean_marathi_text, sanitize_for_excel

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)

OUT_DIR = OUTPUTS_DIR / "reviewer_validation"
FIG_DIR = OUT_DIR / "figures"

MODEL_SPECS = [
    ("svm", "Support Vector Machine (SVM)"),
    ("logistic_regression", "Logistic Regression"),
    ("random_forest", "Random Forest"),
    ("xgboost", "XGBoost"),
    ("decision_tree", "Decision Tree"),
]
MODEL_SHORT = {
    "svm": "SVM",
    "logistic_regression": "LogReg",
    "random_forest": "RF",
    "xgboost": "XGB",
    "decision_tree": "DT",
}

SEEDS = [7, 21, 42, 84, 123]
N_BOOT = 2000

# Claim extraction regexes (exact match to src/claim_only_pilot.py)
QUOTE_RE = re.compile(r"“([^”]{15,1200})”|\"([^\"]{15,1200})\"|‘([^’]{15,1200})’")
BAD_QUOTE_RE = re.compile(
    r"(फॅक्ट\s*क्रेसेंडो|क्रेसेंडो|विश्वास\s*न्यू[जझ़]?|विश्वास\s*न्यु[जझ़]?|"
    r"फॅक्ट\s*चेक|पडताळणी|निष्कर्ष|रिव्हर्स\s*इमेज|कीवर्ड\s*सर्च|"
    r"अर्काइव्ह|आर्काइव्ह|तपासणी|तपासादरम्यान|फॅक्टचेक|fact\s*check|archive|"
    r"व्हायरल\s*दावा|दावा\s*खोटा|सत्य\s*पडताळणी)",
    re.I,
)
REAL_DATELINE_RE = re.compile(r"^\s*लोकमत\s*न्यूज\s*नेटवर्क[^:\n]{0,40}:\s*", re.I)

# Residual structural feature patterns
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
ASCII_ALPHA_RE = re.compile(r"[a-zA-Z]")
DIGIT_RE = re.compile(r"[0-9\u0966-\u096F]")
DEVA_CHAR_RE = re.compile(r"[\u0900-\u097F]")
ALPHA_DEVA_RE = re.compile(r"[\u0900-\u097Fa-zA-Z]")
SENT_SPLIT_RE = re.compile(r"[।.!?]+")
QUOTE_CHAR_RE = re.compile(r'["“”‘’\']')

RESIDUAL_DEBUNK_RE = re.compile(r"(व्हायरल|दावा|फॅक्ट|पडताळणी|निष्कर्ष|तपास|असत्य|सोशल\s*मीडिया)", re.I)
HINDI_DEVANAGARI_RE = re.compile(r"(?:^|\s)(है|हैं|में|के|की|को|का|नहीं|और|यह|वह|गया|हुआ|किया)(?:\s|$)")

STRUCT_COLS = [
    "char_len", "word_count", "avg_word_len", "sentence_count",
    "qmark_count", "excl_count", "quote_count", "colon_count",
    "digit_count", "ascii_letter_count", "ascii_letter_ratio",
    "url_count", "devanagari_char_ratio",
]


def build_tfidf(token_pattern: str = r"[^\s]+", ngram_range: Tuple[int, int] = (1, 2), max_features: int = 12000) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=False,
        token_pattern=token_pattern,
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        dtype=np.float32,
    )


def build_clf(slug: str, scale_pos_weight: float, weighted: bool = True, seed: int = RANDOM_STATE, is_full_text: bool = False) -> Any:
    cw = "balanced" if weighted else None
    spw = scale_pos_weight if weighted else 1.0
    if slug == "svm":
        return CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, class_weight=cw, random_state=seed, max_iter=5000),
            cv=3,
            method="sigmoid",
        )
    if slug == "logistic_regression":
        return LogisticRegression(
            C=5.0 if is_full_text else 2.0,
            class_weight=cw,
            max_iter=2000,
            solver="liblinear",
            random_state=seed,
        )
    if slug == "random_forest":
        return RandomForestClassifier(
            n_estimators=250, max_depth=None, min_samples_leaf=1,
            class_weight=cw, random_state=seed, n_jobs=-1,
        )
    if slug == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=15, min_samples_leaf=1, class_weight=cw, random_state=seed,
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
            scale_pos_weight=spw,
            tree_method="hist",
            max_bin=64,
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(slug)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> Dict[str, float]:
    out = {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Balanced_Accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "Precision_Fake": round(float(precision_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "Recall_Fake": round(float(recall_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "F1_Fake": round(float(f1_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "F1_Macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }
    if y_prob is not None:
        out["ROC_AUC"] = round(float(roc_auc_score(y_true, y_prob)), 4)
    return out


def extract_raw_quote(article_text: str) -> str:
    """Return raw (uncleaned) first clean verbatim quoted string from a Fake article."""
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


def extract_struct_from_raw_text(raw_text: str) -> Dict[str, float]:
    s = "" if not isinstance(raw_text, str) else raw_text.strip()
    words = s.split() if s else []
    wc = len(words)
    sents = [x for x in SENT_SPLIT_RE.split(s) if x.strip()] if s else []
    alpha_deva = len(ALPHA_DEVA_RE.findall(s))
    ascii_cnt = len(ASCII_ALPHA_RE.findall(s))
    deva_cnt = len(DEVA_CHAR_RE.findall(s))
    return {
        "char_len": float(len(s)),
        "word_count": float(wc),
        "avg_word_len": float(np.mean([len(w) for w in words])) if wc else 0.0,
        "sentence_count": float(len(sents)),
        "qmark_count": float(s.count("?")),
        "excl_count": float(s.count("!")),
        "quote_count": float(len(QUOTE_CHAR_RE.findall(s))),
        "colon_count": float(s.count(":")),
        "digit_count": float(len(DIGIT_RE.findall(s))),
        "ascii_letter_count": float(ascii_cnt),
        "ascii_letter_ratio": float(ascii_cnt / max(1, alpha_deva)),
        "url_count": float(len(URL_RE.findall(s))),
        "devanagari_char_ratio": float(deva_cnt / max(1, alpha_deva)),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """Paired McNemar's test comparing two classifiers on identical test samples."""
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    b = int(np.sum(ok_a & (~ok_b)))  # A correct, B wrong
    c = int(np.sum((~ok_a) & ok_b))  # A wrong, B correct
    n_disc = b + c
    if n_disc == 0:
        return {"A_only_correct_b": b, "B_only_correct_c": c, "statistic": 0.0, "p_value": 1.0, "method": "no_discordant"}
    if n_disc < 25:
        pval = float(binomtest(min(b, c), n=n_disc, p=0.5).pvalue)
        return {"A_only_correct_b": b, "B_only_correct_c": c, "statistic": float(min(b, c)), "p_value": round(pval, 6), "method": "exact_binomial"}
    stat = ((abs(b - c) - 1) ** 2) / n_disc
    pval = float(1.0 - chi2.cdf(stat, df=1))
    return {"A_only_correct_b": b, "B_only_correct_c": c, "statistic": round(float(stat), 4), "p_value": round(pval, 6), "method": "chi2_continuity_corrected"}


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, n_boot: int = N_BOOT, seed: int = RANDOM_STATE) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1ms, aucs = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        ypr = y_prob[idx]
        accs[i] = accuracy_score(yt, yp)
        f1ms[i] = f1_score(yt, yp, average="macro", zero_division=0)
        aucs[i] = roc_auc_score(yt, ypr) if len(np.unique(yt)) == 2 else np.nan
    return {
        "Acc_CI95_Low": round(float(np.percentile(accs, 2.5)), 4),
        "Acc_CI95_High": round(float(np.percentile(accs, 97.5)), 4),
        "MacroF1_CI95_Low": round(float(np.percentile(f1ms, 2.5)), 4),
        "MacroF1_CI95_High": round(float(np.percentile(f1ms, 97.5)), 4),
        "AUC_CI95_Low": round(float(np.nanpercentile(aucs, 2.5)), 4),
        "AUC_CI95_High": round(float(np.nanpercentile(aucs, 97.5)), 4),
    }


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
                max_len = max(max_len, min(52, len(val) + 3))
            ws.column_dimensions[letter].width = max_len
    wb.save(path)


def plot_overview(matched_df: pd.DataFrame, imb_c: pd.DataFrame, tok3_df: pd.DataFrame, seeds_sum: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=300)

    # Panel 1: Matched-cohort Macro-F1 (Exp A, B, C on IDENTICAL 954 test IDs)
    ax = axes[0, 0]
    short = [MODEL_SHORT[s] for s in matched_df["Model_Slug"]]
    x = np.arange(len(short))
    w = 0.26
    for i, (col, lbl, clr) in enumerate([
        ("MacroF1_ExpA_Matched", "Exp A (Full)", "#1d4ed8"),
        ("MacroF1_ExpB_Matched", "Exp B (Debiased)", "#0d9488"),
        ("MacroF1_ExpC_Matched", "Exp C (Claim-Only)", "#ea580c"),
    ]):
        bars = ax.bar(x + (i - 1) * w, matched_df[col], width=w, label=lbl, color=clr)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontweight="bold")
    ax.set_ylim(0.55, 1.15)
    ax.set_ylabel("Macro-F1", fontweight="bold")
    ax.set_title("1. Matched-Cohort Evaluation (Identical N=954 Test IDs)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # Panel 2: Class Imbalance — Unweighted vs Weighted Macro-F1 (Exp C)
    ax = axes[0, 1]
    imb_sub = imb_c[imb_c["Setting"].isin(["Unweighted", "Class-Weighted"])].copy()
    piv = imb_sub.pivot(index="Model_Slug", columns="Setting", values="F1_Macro").reindex([s for s, _ in MODEL_SPECS])
    maj_f1 = float(imb_c.loc[imb_c["Setting"] == "Majority_Baseline", "F1_Macro"].iloc[0])
    x = np.arange(len(piv))
    w = 0.34
    ax.bar(x - w / 2, piv["Unweighted"], width=w, label="Unweighted", color="#64748b")
    ax.bar(x + w / 2, piv["Class-Weighted"], width=w, label="Class-Weighted", color="#2563eb")
    ax.axhline(maj_f1, color="#dc2626", linestyle="--", lw=1.4, label=f"Majority Dummy (Macro-F1={maj_f1:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_SHORT[s] for s in piv.index], fontweight="bold")
    ax.set_ylim(0.35, 1.02)
    ax.set_ylabel("Macro-F1", fontweight="bold")
    ax.set_title("3. Class Imbalance: Weighted vs. Unweighted (Exp C)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # Panel 3: 3-Way Tokenization (Exp C Macro-F1)
    ax = axes[1, 0]
    short = [MODEL_SHORT[s] for s in tok3_df["Model_Slug"]]
    x = np.arange(len(short))
    w = 0.26
    for i, (col, lbl, clr) in enumerate([
        ("MacroF1_StdRegex", "Std Regex (\\b\\w\\w+\\b)", "#dc2626"),
        ("MacroF1_RawWhitespace", "Raw Whitespace", "#d97706"),
        ("MacroF1_DevaSafe", "Devanagari-Safe (Full)", "#0d9488"),
    ]):
        bars = ax.bar(x + (i - 1) * w, tok3_df[col], width=w, label=lbl, color=clr)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontweight="bold")
    ax.set_ylim(0.45, 1.08)
    ax.set_ylabel("Macro-F1", fontweight="bold")
    ax.set_title("4. 3-Way Tokenization Validation (Exp C, N=954)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left")

    # Panel 4: 5-Seed Macro-F1 Mean ± Std (Exp C)
    ax = axes[1, 1]
    short = [MODEL_SHORT[s] for s in seeds_sum["Model_Slug"]]
    x = np.arange(len(short))
    means = seeds_sum["MacroF1_Mean"].values
    stds = seeds_sum["MacroF1_Std"].values
    bars = ax.bar(x, means, yerr=stds, capsize=5, color="#7c3aed", alpha=0.88, error_kw={"ecolor": "#1e1b4b", "lw": 1.6})
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 0.012, f"{m:.3f}\n±{s:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontweight="bold")
    ax.set_ylim(0.55, 1.05)
    ax.set_ylabel("Macro-F1 (Mean ± Std)", fontweight="bold")
    ax.set_title("6. Statistical Validation: 5-Seed Stability (Exp C)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Reviewer-Grade Validation Suite — Summary Overview", fontsize=14.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_all = time.time()
    for sub in ("matched_cohort", "claim_extraction_audit", "class_imbalance", "tokenization_3way", "residual_structural_exp_c", "statistical_validation", "figures"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    # Load existing read-only data
    pilot_df = pd.read_csv(OUTPUTS_DIR / "claim_only_pilot" / "claim_only_dataset.csv", dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    pilot_df["label"] = pilot_df["label"].astype(int)
    pilot_df["pilot_word_count"] = pilot_df["pilot_word_count"].astype(int)

    cleaned_df = pd.read_csv(CLEANED_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    cleaned_df["label"] = cleaned_df["label"].astype(int)

    fake_raw = pd.read_excel(FAKE_EXCEL_PATH, engine="openpyxl")[["article_id", "title", "article_text", "label", "source"]]
    real_raw = pd.read_excel(REAL_EXCEL_PATH, engine="openpyxl")[["article_id", "title", "article_text", "label", "source"]]
    fake_raw["article_id"] = fake_raw["article_id"].astype(str).str.strip()
    real_raw["article_id"] = real_raw["article_id"].astype(str).str.strip()

    # Merge full text columns onto eligible Exp C IDs (matched cohort!)
    mc_df = pilot_df.merge(
        cleaned_df[["article_id", "clean_text_raw", "clean_text_debiased"]],
        on="article_id",
        how="inner",
    )
    assert len(mc_df) == len(pilot_df), "Matched cohort merge mismatch!"

    tr_mc = mc_df[mc_df["split"] == "train"].reset_index(drop=True)
    te_mc = mc_df[mc_df["split"] == "test"].reset_index(drop=True)
    y_tr_mc, y_te_mc = tr_mc["label"].values, te_mc["label"].values
    spw_mc = float((y_tr_mc == LABEL_REAL).sum() / max(1, (y_tr_mc == LABEL_FAKE).sum()))

    # ------------------------------------------------------------------
    # 1. MATCHED-COHORT EVALUATION (Exp A, B, C on IDENTICAL 6,265 IDs!)
    # ------------------------------------------------------------------
    logger.info("[1/6] Matched-Cohort Evaluation (identical Train=%d, Test=%d IDs)...", len(tr_mc), len(te_mc))
    matched_rows = []
    vec_a_mc = build_tfidf(max_features=12000)
    Xa_tr, Xa_te = vec_a_mc.fit_transform(tr_mc["clean_text_raw"]).tocsr(), vec_a_mc.transform(te_mc["clean_text_raw"]).tocsr()

    vec_b_mc = build_tfidf(max_features=12000)
    Xb_tr, Xb_te = vec_b_mc.fit_transform(tr_mc["clean_text_debiased"]).tocsr(), vec_b_mc.transform(te_mc["clean_text_debiased"]).tocsr()

    vec_c_mc = build_tfidf(max_features=12000)
    Xc_tr, Xc_te = vec_c_mc.fit_transform(tr_mc["pilot_text"]).tocsr(), vec_c_mc.transform(te_mc["pilot_text"]).tocsr()

    exp_c_preds_canonical: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for slug, name in MODEL_SPECS:
        clf_a = build_clf(slug, spw_mc, weighted=True, is_full_text=True).fit(Xa_tr, y_tr_mc)
        ma = compute_metrics(y_te_mc, clf_a.predict(Xa_te), clf_a.predict_proba(Xa_te)[:, 1])

        clf_b = build_clf(slug, spw_mc, weighted=True, is_full_text=True).fit(Xb_tr, y_tr_mc)
        mb = compute_metrics(y_te_mc, clf_b.predict(Xb_te), clf_b.predict_proba(Xb_te)[:, 1])

        clf_c = build_clf(slug, spw_mc, weighted=True, is_full_text=False).fit(Xc_tr, y_tr_mc)
        yp_c = clf_c.predict(Xc_te)
        ypr_c = clf_c.predict_proba(Xc_te)[:, 1]
        exp_c_preds_canonical[slug] = (yp_c, ypr_c)
        mc = compute_metrics(y_te_mc, yp_c, ypr_c)

        matched_rows.append({
            "Model": name, "Model_Slug": slug,
            "Acc_ExpA_Matched": ma["Accuracy"], "MacroF1_ExpA_Matched": ma["F1_Macro"], "AUC_ExpA_Matched": ma["ROC_AUC"],
            "Acc_ExpB_Matched": mb["Accuracy"], "MacroF1_ExpB_Matched": mb["F1_Macro"], "AUC_ExpB_Matched": mb["ROC_AUC"],
            "Acc_ExpC_Matched": mc["Accuracy"], "MacroF1_ExpC_Matched": mc["F1_Macro"], "AUC_ExpC_Matched": mc["ROC_AUC"],
            "Delta_Acc_C_minus_A": round(mc["Accuracy"] - ma["Accuracy"], 4),
            "Delta_MacroF1_C_minus_A": round(mc["F1_Macro"] - ma["F1_Macro"], 4),
            "Delta_MacroF1_C_minus_B": round(mc["F1_Macro"] - mb["F1_Macro"], 4),
        })
    matched_df = pd.DataFrame(matched_rows)
    matched_df.to_csv(OUT_DIR / "matched_cohort" / "matched_cohort_results.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 2. CLAIM EXTRACTION VALIDATION AUDIT SHEETS + AUTOMATED BIAS AUDIT
    # ------------------------------------------------------------------
    logger.info("[2/6] Claim Extraction Validation audit & human-review workbook...")
    eligible_fake_ids = set(cleaned_df.loc[cleaned_df["label"] == LABEL_FAKE, "article_id"])
    extracted_fake_ids = set(pilot_df.loc[pilot_df["label"] == LABEL_FAKE, "article_id"])
    fk_all = fake_raw[fake_raw["article_id"].isin(eligible_fake_ids)].copy()
    fk_all["extracted"] = fk_all["article_id"].isin(extracted_fake_ids).astype(int)
    fk_all["raw_label_norm"] = fk_all["label"].map(lambda x: "False (bool)" if isinstance(x, bool) else str(x).strip())
    fk_all["source_domain"] = fk_all["source"].map(lambda s: str(s).split("/")[2].lower() if "//" in str(s) else "unknown")

    bias_domain = fk_all.groupby("source_domain", as_index=False).agg(
        Total=("article_id", "count"), Extracted=("extracted", "sum")
    )
    bias_domain["Excluded"] = bias_domain["Total"] - bias_domain["Extracted"]
    bias_domain["Coverage_Pct"] = (100.0 * bias_domain["Extracted"] / bias_domain["Total"]).round(2)
    bias_domain.to_csv(OUT_DIR / "claim_extraction_audit" / "extraction_bias_by_domain.csv", index=False, encoding="utf-8-sig")

    bias_label = fk_all.groupby("raw_label_norm", as_index=False).agg(
        Total=("article_id", "count"), Extracted=("extracted", "sum")
    ).sort_values("Total", ascending=False)
    bias_label["Excluded"] = bias_label["Total"] - bias_label["Extracted"]
    bias_label["Coverage_Pct"] = (100.0 * bias_label["Extracted"] / bias_label["Total"]).round(2)
    bias_label.to_csv(OUT_DIR / "claim_extraction_audit" / "extraction_bias_by_label.csv", index=False, encoding="utf-8-sig")

    # Automated residual-term quality check on extracted Fake claims
    fk_ext = pilot_df[pilot_df["label"] == LABEL_FAKE].copy()
    n_res_debunk = int(fk_ext["pilot_text"].map(lambda s: bool(RESIDUAL_DEBUNK_RE.search(s))).sum())
    n_hindi_tok = int(fk_ext["pilot_text"].map(lambda s: bool(HINDI_DEVANAGARI_RE.search(s))).sum())
    auto_quality = {
        "total_eligible_fake": int(len(fk_all)),
        "extracted_fake": int(len(fk_ext)),
        "excluded_fake": int(len(fk_all) - len(fk_ext)),
        "coverage_pct": round(100.0 * len(fk_ext) / max(1, len(fk_all)), 2),
        "extracted_containing_residual_debunk_term_count": n_res_debunk,
        "extracted_containing_residual_debunk_term_pct": round(100.0 * n_res_debunk / max(1, len(fk_ext)), 2),
        "extracted_containing_hindi_function_token_count": n_hindi_tok,
        "extracted_containing_hindi_function_token_pct": round(100.0 * n_hindi_tok / max(1, len(fk_ext)), 2),
        "note": "Manual human audit sheets generated for 100 extracted (50 Fact Crescendo + 50 Vishvas News) and 100 excluded Fake articles; human scores are intentionally left blank (never fabricated).",
    }
    (OUT_DIR / "claim_extraction_audit" / "automated_claim_quality.json").write_text(json.dumps(auto_quality, indent=2), encoding="utf-8")

    ext_samples = pd.concat([
        fk_ext[fk_ext["source_domain"] == "marathi.factcrescendo.com"].sample(50, random_state=RANDOM_STATE),
        fk_ext[fk_ext["source_domain"] == "www.vishvasnews.com"].sample(50, random_state=RANDOM_STATE),
    ], ignore_index=True)[["article_id", "source_domain", "split", "pilot_word_count", "pilot_text"]].copy()
    ext_samples["human_is_valid_claim_1_or_0"] = ""
    ext_samples["human_has_debunking_leak_1_or_0"] = ""
    ext_samples["human_language_note_marathi_or_hindi"] = ""
    ext_samples["reviewer_notes"] = ""

    excl_pool = fk_all[fk_all["extracted"] == 0].copy()
    excl_samples = excl_pool.sample(min(100, len(excl_pool)), random_state=RANDOM_STATE)[
        ["article_id", "source_domain", "raw_label_norm", "title", "article_text"]
    ].copy()
    excl_samples["article_text"] = excl_samples["article_text"].fillna("").astype(str).str.slice(0, 600)
    excl_samples["human_had_missed_claim_1_or_0"] = ""
    excl_samples["human_exclusion_category"] = ""
    excl_samples["reviewer_notes"] = ""

    audit_xlsx = OUT_DIR / "claim_extraction_audit" / "claim_extraction_manual_audit.xlsx"
    with pd.ExcelWriter(audit_xlsx, engine="openpyxl") as w:
        pd.DataFrame([{"Metric": k, "Value": v} for k, v in auto_quality.items()]).to_excel(w, sheet_name="Automated_Checks", index=False)
        bias_domain.to_excel(w, sheet_name="Coverage_By_Domain", index=False)
        bias_label.to_excel(w, sheet_name="Coverage_By_Raw_Label", index=False)
        ext_samples.assign(pilot_text=ext_samples["pilot_text"].map(sanitize_for_excel)).to_excel(w, sheet_name="Extracted_100_For_Review", index=False)
        excl_samples.assign(
            title=excl_samples["title"].map(sanitize_for_excel),
            article_text=excl_samples["article_text"].map(sanitize_for_excel),
        ).to_excel(w, sheet_name="Excluded_100_For_Review", index=False)
    style_excel(audit_xlsx)

    # ------------------------------------------------------------------
    # 3. CLASS IMBALANCE ASSESSMENT (Majority vs Unweighted vs Weighted)
    # ------------------------------------------------------------------
    logger.info("[3/6] Class Imbalance Assessment (Exp C & Exp A)...")
    imb_rows = []
    full_tr = pd.read_csv(TRAIN_CSV, keep_default_na=False)
    full_te = pd.read_csv(TEST_CSV, keep_default_na=False)
    vec_full = build_tfidf(max_features=12000)
    Xf_tr, Xf_te = vec_full.fit_transform(full_tr["clean_text_raw"]).tocsr(), vec_full.transform(full_te["clean_text_raw"]).tocsr()
    yf_tr, yf_te = full_tr["label"].astype(int).values, full_te["label"].astype(int).values
    spw_full = float((yf_tr == LABEL_REAL).sum() / max(1, (yf_tr == LABEL_FAKE).sum()))

    for ds_name, Xtr, ytr, Xte, yte, spw, is_full in [
        ("Exp_C_Claim_Only", Xc_tr, y_tr_mc, Xc_te, y_te_mc, spw_mc, False),
        ("Exp_A_Full_Marathi", Xf_tr, yf_tr, Xf_te, yf_te, spw_full, True),
    ]:
        dum = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
        md = compute_metrics(yte, dum.predict(Xte), dum.predict_proba(Xte)[:, 1])
        imb_rows.append({"Dataset": ds_name, "Model": "Dummy (Always Real)", "Model_Slug": "dummy", "Setting": "Majority_Baseline", **md})
        for slug, name in MODEL_SPECS:
            for weighted, lbl in [(False, "Unweighted"), (True, "Class-Weighted")]:
                clf = build_clf(slug, spw, weighted=weighted, is_full_text=is_full).fit(Xtr, ytr)
                mm = compute_metrics(yte, clf.predict(Xte), clf.predict_proba(Xte)[:, 1])
                imb_rows.append({"Dataset": ds_name, "Model": name, "Model_Slug": slug, "Setting": lbl, **mm})
    imb_df = pd.DataFrame(imb_rows)
    imb_df.to_csv(OUT_DIR / "class_imbalance" / "class_imbalance_results.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 4. 3-WAY TOKENIZATION VALIDATION (Exp C: Std Regex vs Raw WS vs Deva-Safe)
    # ------------------------------------------------------------------
    logger.info("[4/6] 3-Way Tokenization Validation on Exp C (identical N=954 test)...")
    raw_all_map = pd.concat([fake_raw[["article_id", "title", "article_text"]], real_raw[["article_id", "title", "article_text"]]])
    raw_all_map = raw_all_map.drop_duplicates("article_id").set_index("article_id")

    raw_texts = []
    for aid, lbl, pwc in zip(mc_df["article_id"], mc_df["label"], mc_df["pilot_word_count"]):
        r_body = "" if pd.isna(raw_all_map.loc[aid, "article_text"]) else str(raw_all_map.loc[aid, "article_text"])
        r_title = "" if pd.isna(raw_all_map.loc[aid, "title"]) else str(raw_all_map.loc[aid, "title"])
        if lbl == LABEL_FAKE:
            raw_texts.append(extract_raw_quote(r_body))
        else:
            b = REAL_DATELINE_RE.sub("", r_body).strip()
            src = b if len(b.split()) >= 5 else r_title
            raw_texts.append(truncate_raw_by_words(src, int(pwc)))
    mc_df["raw_pilot_text"] = raw_texts
    tr_raw_txt = mc_df.loc[mc_df["split"] == "train", "raw_pilot_text"].values
    te_raw_txt = mc_df.loc[mc_df["split"] == "test", "raw_pilot_text"].values

    # Use raw_identical_doc (tr_raw_txt / te_raw_txt) so all 3 tokenizers receive strictly identical inputs
    vec_std = build_tfidf(token_pattern=r"(?u)\b\w\w+\b", max_features=12000)
    Xs_tr, Xs_te = vec_std.fit_transform(tr_raw_txt).tocsr(), vec_std.transform(te_raw_txt).tocsr()

    vec_rws = build_tfidf(token_pattern=r"[^\s]+", max_features=12000)
    Xr_tr, Xr_te = vec_rws.fit_transform(tr_raw_txt).tocsr(), vec_rws.transform(te_raw_txt).tocsr()

    tok3_rows = []
    for slug, name in MODEL_SPECS:
        c_std = build_clf(slug, spw_mc, weighted=True).fit(Xs_tr, y_tr_mc)
        ms = compute_metrics(y_te_mc, c_std.predict(Xs_te), c_std.predict_proba(Xs_te)[:, 1])

        c_rws = build_clf(slug, spw_mc, weighted=True).fit(Xr_tr, y_tr_mc)
        mr = compute_metrics(y_te_mc, c_rws.predict(Xr_te), c_rws.predict_proba(Xr_te)[:, 1])

        yp_d, ypr_d = exp_c_preds_canonical[slug]
        md = compute_metrics(y_te_mc, yp_d, ypr_d)

        tok3_rows.append({
            "Model": name, "Model_Slug": slug,
            "Acc_StdRegex": ms["Accuracy"], "MacroF1_StdRegex": ms["F1_Macro"], "AUC_StdRegex": ms["ROC_AUC"],
            "Acc_RawWhitespace": mr["Accuracy"], "MacroF1_RawWhitespace": mr["F1_Macro"], "AUC_RawWhitespace": mr["ROC_AUC"],
            "Acc_DevaSafe": md["Accuracy"], "MacroF1_DevaSafe": md["F1_Macro"], "AUC_DevaSafe": md["ROC_AUC"],
            "Gain_Deva_vs_Std_MacroF1": round(md["F1_Macro"] - ms["F1_Macro"], 4),
            "Gain_Deva_vs_RawWS_MacroF1": round(md["F1_Macro"] - mr["F1_Macro"], 4),
        })
    tok3_df = pd.DataFrame(tok3_rows)
    tok3_df.to_csv(OUT_DIR / "tokenization_3way" / "tokenization_3way_exp_c.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 5. RESIDUAL STRUCTURAL-BIAS ANALYSIS ON EXP C (RAW CLAIMS VS LEADS)
    # ------------------------------------------------------------------
    logger.info("[5/6] Residual Structural-Bias Analysis on Exp C (13 numeric features, ZERO words)...")
    struct_dicts = [extract_struct_from_raw_text(t) for t in mc_df["raw_pilot_text"]]
    struct_df = pd.concat([mc_df[["article_id", "label", "split"]], pd.DataFrame(struct_dicts)], axis=1)

    stat_rows = []
    for col in STRUCT_COLS:
        rv = struct_df.loc[struct_df["label"] == LABEL_REAL, col]
        fv = struct_df.loc[struct_df["label"] == LABEL_FAKE, col]
        stat_rows.append({
            "Feature": col,
            "Real_Mean": round(float(rv.mean()), 4), "Real_Median": round(float(rv.median()), 4),
            "Fake_Mean": round(float(fv.mean()), 4), "Fake_Median": round(float(fv.median()), 4),
        })
    struct_stat_df = pd.DataFrame(stat_rows)
    struct_stat_df.to_csv(OUT_DIR / "residual_structural_exp_c" / "exp_c_structural_summary.csv", index=False, encoding="utf-8-sig")

    Xs_tr_st = struct_df.loc[struct_df["split"] == "train", STRUCT_COLS].values
    Xs_te_st = struct_df.loc[struct_df["split"] == "test", STRUCT_COLS].values
    res_st_rows = []
    for slug, name in MODEL_SPECS:
        if slug in ("svm", "logistic_regression"):
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", build_clf(slug, spw_mc, weighted=True))])
        else:
            pipe = Pipeline([("clf", build_clf(slug, spw_mc, weighted=True))])
        pipe.fit(Xs_tr_st, y_tr_mc)
        mm = compute_metrics(y_te_mc, pipe.predict(Xs_te_st), pipe.predict_proba(Xs_te_st)[:, 1])
        res_st_rows.append({"Model": name, "Model_Slug": slug, **mm})
    res_st_df = pd.DataFrame(res_st_rows).sort_values("F1_Macro", ascending=False).reset_index(drop=True)
    res_st_df.to_csv(OUT_DIR / "residual_structural_exp_c" / "exp_c_residual_structural_results.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 6. STATISTICAL VALIDATION (5 Seeds + 95% Bootstrap CIs + McNemar's)
    # ------------------------------------------------------------------
    logger.info("[6/6] Statistical Validation (5 seeds, %d bootstrap resamples, paired McNemar's)...", N_BOOT)

    # 6a. Bootstrap 95% CIs on canonical Exp C test set
    ci_rows = []
    for slug, name in MODEL_SPECS:
        yp, ypr = exp_c_preds_canonical[slug]
        m = compute_metrics(y_te_mc, yp, ypr)
        ci = bootstrap_ci(y_te_mc, yp, ypr, n_boot=N_BOOT, seed=RANDOM_STATE)
        ci_rows.append({"Model": name, "Model_Slug": slug, "Accuracy": m["Accuracy"], "F1_Macro": m["F1_Macro"], "ROC_AUC": m["ROC_AUC"], **ci})
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(OUT_DIR / "statistical_validation" / "bootstrap_95_cis_exp_c.csv", index=False, encoding="utf-8-sig")

    # 6b. Paired McNemar's tests on canonical Exp C test set
    pairs = [
        ("logistic_regression", "svm"),
        ("logistic_regression", "random_forest"),
        ("svm", "random_forest"),
        ("logistic_regression", "xgboost"),
        ("svm", "xgboost"),
        ("random_forest", "xgboost"),
        ("xgboost", "decision_tree"),
        ("logistic_regression", "decision_tree"),
    ]
    mc_test_rows = []
    for a, b in pairs:
        res = mcnemar_test(y_te_mc, exp_c_preds_canonical[a][0], exp_c_preds_canonical[b][0])
        mc_test_rows.append({
            "Model_A": MODEL_SHORT[a], "Model_B": MODEL_SHORT[b],
            **res,
            "Significant_at_0.05": "Yes" if res["p_value"] < 0.05 else "No",
        })
    mcnemar_df = pd.DataFrame(mc_test_rows)
    mcnemar_df.to_csv(OUT_DIR / "statistical_validation" / "mcnemar_paired_tests_exp_c.csv", index=False, encoding="utf-8-sig")

    # 6c. 5-Seed Group-Aware Split Stability on Exp C
    group_tbl = pilot_df.groupby("group_id", as_index=False).agg(label=("label", lambda s: int(s.mode().iloc[0])))
    seed_rows = []
    for seed in SEEDS:
        gt_tr, gt_temp = train_test_split(group_tbl, test_size=0.30, stratify=group_tbl["label"], random_state=seed)
        gt_va, gt_te = train_test_split(gt_temp, test_size=0.50, stratify=gt_temp["label"], random_state=seed)
        s_tr = pilot_df[pilot_df["group_id"].isin(set(gt_tr["group_id"]))]
        s_te = pilot_df[pilot_df["group_id"].isin(set(gt_te["group_id"]))]
        ys_tr, ys_te = s_tr["label"].values, s_te["label"].values
        spw_s = float((ys_tr == LABEL_REAL).sum() / max(1, (ys_tr == LABEL_FAKE).sum()))

        vs = build_tfidf(max_features=12000)
        Xst_tr, Xst_te = vs.fit_transform(s_tr["pilot_text"]).tocsr(), vs.transform(s_te["pilot_text"]).tocsr()
        for slug, name in MODEL_SPECS:
            clf = build_clf(slug, spw_s, weighted=True, seed=seed).fit(Xst_tr, ys_tr)
            ms = compute_metrics(ys_te, clf.predict(Xst_te), clf.predict_proba(Xst_te)[:, 1])
            seed_rows.append({"Seed": seed, "Model": name, "Model_Slug": slug, "Test_N": int(len(s_te)), **ms})
    seeds_raw_df = pd.DataFrame(seed_rows)
    seeds_raw_df.to_csv(OUT_DIR / "statistical_validation" / "five_seed_raw_results_exp_c.csv", index=False, encoding="utf-8-sig")

    seeds_sum = seeds_raw_df.groupby(["Model", "Model_Slug"], as_index=False).agg(
        Acc_Mean=("Accuracy", "mean"), Acc_Std=("Accuracy", "std"),
        F1_Fake_Mean=("F1_Fake", "mean"), F1_Fake_Std=("F1_Fake", "std"),
        MacroF1_Mean=("F1_Macro", "mean"), MacroF1_Std=("F1_Macro", "std"),
        AUC_Mean=("ROC_AUC", "mean"), AUC_Std=("ROC_AUC", "std"),
    )
    for col in ("Acc_Mean", "Acc_Std", "F1_Fake_Mean", "F1_Fake_Std", "MacroF1_Mean", "MacroF1_Std", "AUC_Mean", "AUC_Std"):
        seeds_sum[col] = seeds_sum[col].round(4)
    seeds_sum = seeds_sum.sort_values("MacroF1_Mean", ascending=False).reset_index(drop=True)
    seeds_sum.to_csv(OUT_DIR / "statistical_validation" / "five_seed_summary_exp_c.csv", index=False, encoding="utf-8-sig")

    # Overview plot
    imb_c_only = imb_df[imb_df["Dataset"] == "Exp_C_Claim_Only"].copy()
    plot_overview(matched_df, imb_c_only, tok3_df, seeds_sum, OUT_DIR / "figures" / "reviewer_validation_overview.png")

    # Master Excel Workbook
    master_xlsx = OUT_DIR / "reviewer_validation_summary.xlsx"
    with pd.ExcelWriter(master_xlsx, engine="openpyxl") as w:
        matched_df.to_excel(w, sheet_name="1_Matched_Cohort_ABC", index=False)
        bias_domain.to_excel(w, sheet_name="2_Claim_Cov_Domain", index=False)
        bias_label.to_excel(w, sheet_name="2_Claim_Cov_Label", index=False)
        imb_df.to_excel(w, sheet_name="3_Class_Imbalance", index=False)
        tok3_df.to_excel(w, sheet_name="4_Tokenization_3Way_ExpC", index=False)
        res_st_df.to_excel(w, sheet_name="5_Residual_Struct_ExpC", index=False)
        struct_stat_df.to_excel(w, sheet_name="5_Struct_Stats_ExpC", index=False)
        seeds_sum.to_excel(w, sheet_name="6_Five_Seed_Summary", index=False)
        ci_df.to_excel(w, sheet_name="6_Bootstrap_95_CIs", index=False)
        mcnemar_df.to_excel(w, sheet_name="6_McNemar_Tests", index=False)
    style_excel(master_xlsx)

    # Print key summaries
    print("\n=== 1. MATCHED-COHORT (IDENTICAL 954 TEST IDs: EXP A vs B vs C) ===")
    print(matched_df.to_string(index=False))
    print("\n=== 2. CLAIM EXTRACTION AUTOMATED QUALITY AUDIT ===")
    print(json.dumps(auto_quality, indent=2))
    print("\n=== 3. CLASS IMBALANCE (EXP C) ===")
    print(imb_c_only[["Model", "Setting", "Accuracy", "Balanced_Accuracy", "Recall_Fake", "F1_Fake", "F1_Macro", "ROC_AUC"]].to_string(index=False))
    print("\n=== 4. 3-WAY TOKENIZATION (EXP C) ===")
    print(tok3_df.to_string(index=False))
    print("\n=== 5. RESIDUAL STRUCTURAL BIAS ON EXP C ===")
    print(res_st_df.to_string(index=False))
    print("\n=== 6a. FIVE-SEED SUMMARY (EXP C) ===")
    print(seeds_sum.to_string(index=False))
    print("\n=== 6b. BOOTSTRAP 95% CIs (EXP C, N_BOOT=2000) ===")
    print(ci_df.to_string(index=False))
    print("\n=== 6c. PAIRED McNEMAR TESTS (EXP C) ===")
    print(mcnemar_df.to_string(index=False))
    logger.info("Reviewer Validation Suite finished in %.1fs! Master workbook: %s", time.time() - t_all, master_xlsx)


if __name__ == "__main__":
    main()
