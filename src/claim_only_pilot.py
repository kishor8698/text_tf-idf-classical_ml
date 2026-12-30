"""Experiment C — Standalone Claim-Only Classification Pilot (Non-Destructive).

Purpose:
    Directly answers the Ph.D. reviewer question:
        "Does the model still perform well when fact-checking discourse is removed?"

    This script does NOT modify Data/, any existing src/*.py script, or any existing
    folder under outputs/. All pilot outputs are written strictly to:
        outputs/claim_only_pilot/

Methodology (Strictly Leak-Free & Length-Matched):
    1. Inherits the EXACT existing group-aware stratified splits (train/val/test)
       from outputs/splits/{train,val,test}.csv so zero article_id or group_id
       leakage can occur.
    2. Fake News (label=1): Reads raw article_text (read-only) from
       fake_news_master_dataset.xlsx and extracts the FIRST verbatim quoted
       Marathi claim (inside “...”, "...", or ‘...’ within the first 2,000 chars)
       that contains >= 5 meaningful Devanagari words AND does NOT contain
       explicit fact-checker self-reference/verdict phrases (e.g., फॅक्ट क्रेसेंडो,
       विश्वास न्यूज, पडताळणी, निष्कर्ष, तपास, रिव्हर्स इमेज, अर्काइव्ह/आर्काइव्ह).
    3. Real News (label=0): Takes the Marathi-only lead excerpt (with portal
       branding stripped, matching Exp B) truncated to a word count sampled from
       the empirical word-count distribution of the TRAINING-split extracted Fake
       claims (fixed random_state=42), preventing models from cheating on length.
       Also strips city-dateline prefix (e.g. "लोकमत न्यूज नेटवर्कअमरावती:") via
       existing boilerplate scrubbing.
    4. Trains & tunes all 5 traditional ML models (SVM, Random Forest, Decision Tree,
       Logistic Regression, XGBoost) using Devanagari-safe Word TF-IDF and 5-fold
       StratifiedGroupKFold on Train only.
    5. Evaluates on the untouched Test subset and produces a 3-way comparison table:
       Exp A (Full Marathi-Only) -> Exp B (Boilerplate Scrubbed) -> Exp C (Claim-Only Pilot).
    6. Exports 50 random Fake + 50 random Real extracted texts for manual verification
       (`manual_audit_samples.csv`).
"""

from __future__ import annotations

import itertools
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import seaborn as sns
from openpyxl.styles import Alignment, Font, PatternFill
from scipy.sparse import csr_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CV_FOLDS,
    FAKE_EXCEL_PATH,
    LABEL_FAKE,
    LABEL_REAL,
    OUTPUTS_DIR,
    RANDOM_STATE,
    REAL_EXCEL_PATH,
    RESULTS_DIR,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
)
from src.text_preprocessing import clean_marathi_text, sanitize_for_excel

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)

# Isolated pilot output directory (leaves all existing outputs/* untouched)
PILOT_DIR = OUTPUTS_DIR / "claim_only_pilot"
PILOT_MODELS_DIR = PILOT_DIR / "models"
PILOT_FIGURES_DIR = PILOT_DIR / "figures"

MIN_CLAIM_WORDS = 5
MAX_SCAN_CHARS = 2200

# Verbatim quotation matcher (Devanagari/smart double, straight double, smart single)
QUOTE_RE = re.compile(r"“([^”]{15,1200})”|\"([^\"]{15,1200})\"|‘([^’]{15,1200})’")

# Reject candidate quotes that contain explicit fact-checking meta-discourse
BAD_QUOTE_RE = re.compile(
    r"(फॅक्ट\s*क्रेसेंडो|क्रेसेंडो|विश्वास\s*न्यू[जझ़]?|विश्वास\s*न्यु[जझ़]?|"
    r"फॅक्ट\s*चेक|पडताळणी|निष्कर्ष|रिव्हर्स\s*इमेज|कीवर्ड\s*सर्च|"
    r"अर्काइव्ह|आर्काइव्ह|तपासणी|तपासादरम्यान|फॅक्टचेक|fact\s*check|archive|"
    r"व्हायरल\s*दावा|दावा\s*खोटा|सत्य\s*पडताळणी)",
    re.I,
)

# Also drop obvious publisher-bylines / dateline headers from start of Real bodies
REAL_DATELINE_RE = re.compile(r"^\s*लोकमत\s*न्यूज\s*नेटवर्क[^:\n]{0,40}:\s*", re.I)

MODEL_SPECS = [
    ("svm", "Support Vector Machine (SVM)"),
    ("random_forest", "Random Forest"),
    ("decision_tree", "Decision Tree"),
    ("logistic_regression", "Logistic Regression"),
    ("xgboost", "XGBoost"),
]

MODEL_SHORT = {
    "svm": "SVM",
    "random_forest": "Random Forest",
    "decision_tree": "Decision Tree",
    "logistic_regression": "Logistic Reg.",
    "xgboost": "XGBoost",
}


def ensure_pilot_dirs() -> None:
    for d in (PILOT_DIR, PILOT_MODELS_DIR, PILOT_FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def pick_devanagari_font() -> str:
    preferred = ["Nirmala UI", "Mangal", "Noto Sans Devanagari", "Aparajita", "Kohinoor Devanagari"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in preferred:
        if name in available:
            return name
    return "DejaVu Sans"


def extract_verbatim_fake_claim(article_text: str) -> Tuple[Optional[str], str]:
    """Extract the first clean verbatim quoted Marathi viral claim from a Fake article."""
    if not article_text or not isinstance(article_text, str):
        return None, "empty_body"
    scan = article_text[:MAX_SCAN_CHARS]
    candidates = []
    for m in QUOTE_RE.finditer(scan):
        raw_q = next((g for g in m.groups() if g is not None), "")
        if not raw_q:
            continue
        if BAD_QUOTE_RE.search(raw_q):
            continue
        cleaned_q = clean_marathi_text(raw_q, strip_watermarks=True)
        words = cleaned_q.split()
        if len(words) >= MIN_CLAIM_WORDS:
            candidates.append((cleaned_q, len(words)))
    if not candidates:
        return None, "no_clean_verbatim_quote"
    # Take the first clean verbatim quote (typically the viral claim/caption itself)
    return candidates[0][0], "verbatim_quote"


def prepare_real_lead_text(article_text: str, title: str) -> str:
    """Build clean Marathi-only Real text without publisher dateline boilerplate."""
    body = "" if not isinstance(article_text, str) else article_text.strip()
    if body:
        body = REAL_DATELINE_RE.sub("", body).strip()
        cleaned = clean_marathi_text(body, strip_watermarks=True)
        if len(cleaned.split()) >= MIN_CLAIM_WORDS:
            return cleaned
    return clean_marathi_text(str(title or ""), strip_watermarks=True)


def truncate_to_target_words(text: str, target_words: int) -> str:
    """Take the leading `target_words` Marathi words so Real matches Fake claim length."""
    words = text.split()
    if len(words) <= target_words:
        return " ".join(words)
    return " ".join(words[:target_words])


def build_tfidf(ngram_range: Tuple[int, int] = (1, 2), max_features: int = 12000) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=False,
        token_pattern=r"[^\s]+",
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        dtype=np.float32,
    )


def verify_marathi_only_vocab(vec: TfidfVectorizer) -> int:
    vocab = vec.vocabulary_
    ascii_bad = [tok for tok in vocab.keys() if any(ch.isascii() and ch.isalpha() for ch in tok)]
    assert len(ascii_bad) == 0, f"ASCII tokens leaked into claim-only TF-IDF: {ascii_bad[:10]}"
    return int(len(vocab))


def make_estimator(slug: str, params: Dict[str, Any], scale_pos_weight: float) -> Any:
    if slug == "svm":
        return CalibratedClassifierCV(
            estimator=LinearSVC(
                C=params["C"],
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=5000,
            ),
            cv=3,
            method="sigmoid",
        )
    if slug == "logistic_regression":
        return LogisticRegression(
            C=params["C"],
            class_weight="balanced",
            max_iter=2000,
            solver="liblinear",
            random_state=RANDOM_STATE,
        )
    if slug == "random_forest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if slug == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    if slug == "xgboost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=0.8,
            colsample_bytree=0.5,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            max_bin=64,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(slug)


def get_search_space(slug: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    if slug == "svm":
        return ["w11_12k", "w12_12k"], [{"C": c} for c in (0.25, 0.5, 1.0, 2.0)]
    if slug == "logistic_regression":
        return ["w11_12k", "w12_12k"], [{"C": c} for c in (0.5, 1.0, 2.0, 5.0)]
    if slug == "random_forest":
        return (
            ["w12_12k"],
            [
                {"n_estimators": n, "max_depth": d, "min_samples_leaf": 1}
                for n, d in itertools.product((200, 300), (25, None))
            ],
        )
    if slug == "decision_tree":
        return (
            ["w12_12k"],
            [
                {"max_depth": d, "min_samples_leaf": l}
                for d, l in itertools.product((15, 30, None), (1, 3))
            ],
        )
    if slug == "xgboost":
        return (
            ["w12_12k"],
            [
                {"n_estimators": n, "max_depth": d, "learning_rate": 0.1}
                for n, d in itertools.product((120, 200), (4, 6))
            ],
        )
    raise ValueError(slug)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision_Fake": round(float(precision_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "Recall_Fake": round(float(recall_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "F1_Fake": round(float(f1_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "F1_Macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "F1_Weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def extract_top_terms(lr_pipe: Pipeline, svm_pipe: Pipeline, top_k: int = 25) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    def add_terms(model_name: str, vec: TfidfVectorizer, coefs: np.ndarray) -> None:
        feats = np.array(vec.get_feature_names_out())
        for idx in np.argsort(coefs)[-top_k:][::-1]:
            rows.append(
                {
                    "Model": model_name,
                    "Predicted_Class": "Fake Claim (1)",
                    "Term": str(feats[idx]),
                    "Weight": round(float(coefs[idx]), 4),
                }
            )
        for idx in np.argsort(coefs)[:top_k]:
            rows.append(
                {
                    "Model": model_name,
                    "Predicted_Class": "Real Lead (0)",
                    "Term": str(feats[idx]),
                    "Weight": round(float(coefs[idx]), 4),
                }
            )

    add_terms("Logistic Regression", lr_pipe.named_steps["tfidf"], lr_pipe.named_steps["clf"].coef_[0])
    svm_cal = svm_pipe.named_steps["clf"]
    svm_coefs = np.mean([cc.estimator.coef_[0] for cc in svm_cal.calibrated_classifiers_], axis=0)
    add_terms("Support Vector Machine (SVM)", svm_pipe.named_steps["tfidf"], svm_coefs)
    return pd.DataFrame(rows)


def plot_all_cms(cm_df: pd.DataFrame, metrics_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.6), dpi=300)
    axes_flat = axes.ravel()
    mlookup = metrics_df.set_index("Model").to_dict(orient="index")

    for idx, (_, row) in enumerate(cm_df.iterrows()):
        ax = axes_flat[idx]
        name = row["Model"]
        cm = np.array(
            [
                [row["True_Real_Pred_Real_TN"], row["True_Real_Pred_Fake_FP"]],
                [row["True_Fake_Pred_Real_FN"], row["True_Fake_Pred_Fake_TP"]],
            ]
        )
        rsum = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, rsum, out=np.zeros_like(cm, dtype=float), where=rsum != 0) * 100.0
        annot = np.array([[f"{cm[i, j]}\n({pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Oranges",
            cbar=False,
            square=True,
            linewidths=1.0,
            linecolor="white",
            annot_kws={"size": 10, "weight": "bold"},
            xticklabels=["Real Lead (0)", "Fake Claim (1)"],
            yticklabels=["Real Lead (0)", "Fake Claim (1)"],
            ax=ax,
        )
        m = mlookup[name]
        ax.set_title(
            f"{name}\nAcc={m['Accuracy']:.3f} | F1={m['F1_Fake']:.3f} | AUC={m['ROC_AUC']:.3f}",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    ax_note = axes_flat[5]
    ax_note.axis("off")
    best = metrics_df.iloc[0]
    ax_note.text(
        0.08,
        0.5,
        (
            "Experiment C: Claim-Only Pilot\n"
            "• Fake: Verbatim quoted claim\n"
            "• Real: Length-matched news lead\n"
            "• Same train/val/test group splits\n\n"
            "Best Model (by Macro-F1)\n"
            f"• {best['Model']}\n"
            f"• Accuracy : {best['Accuracy']:.4f}\n"
            f"• Precision: {best['Precision_Fake']:.4f}\n"
            f"• Recall   : {best['Recall_Fake']:.4f}\n"
            f"• F1 (Fake): {best['F1_Fake']:.4f}\n"
            f"• Macro-F1 : {best['F1_Macro']:.4f}\n"
            f"• ROC-AUC  : {best['ROC_AUC']:.4f}\n"
            f"• Test N   : {best['Test_Samples']}"
        ),
        va="center",
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#fff7ed", edgecolor="#fed7aa"),
    )
    fig.suptitle("Confusion Matrices — Untouched Test Set (Exp C: Claim-Only Pilot)", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]], out_path: Path) -> None:
    colors = {
        "svm": "#2563eb",
        "logistic_regression": "#0d9488",
        "xgboost": "#ea580c",
        "random_forest": "#7c3aed",
        "decision_tree": "#dc2626",
    }
    fig, ax = plt.subplots(figsize=(7.5, 6.0), dpi=300)
    for slug, name in MODEL_SPECS:
        fpr, tpr, auc = roc_data[slug]
        ax.plot(fpr, tpr, lw=2.2, color=colors[slug], label=f"{name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", lw=1.2, label="Random Baseline (AUC = 0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (Real Lead misclassified as Fake Claim)", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Fake Claim Recall)", fontsize=10, fontweight="bold")
    ax.set_title("ROC Curves — Untouched Test Set (Exp C: Claim-Only Pilot)", fontsize=12.5, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_three_way_comparison(comp_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)
    short = [MODEL_SHORT[s] for s in comp_df["Model_Slug"]]
    x = np.arange(len(short))
    w = 0.25

    for ax, cols, ylabel, title in [
        (axes[0], ["F1_Macro_ExpA", "F1_Macro_ExpB", "F1_Macro_ExpC"], "Macro F1-Score", "Macro F1-Score: Exp A → Exp B → Exp C"),
        (axes[1], ["ROC_AUC_ExpA", "ROC_AUC_ExpB", "ROC_AUC_ExpC"], "ROC-AUC (Fake = 1)", "ROC-AUC: Exp A → Exp B → Exp C"),
    ]:
        labels = ["Exp A: Full Marathi", "Exp B: Boilerplate Scrubbed", "Exp C: Claim-Only Pilot"]
        colors = ["#1d4ed8", "#0d9488", "#ea580c"]
        for i, (col, lbl, clr) in enumerate(zip(cols, labels, colors)):
            bars = ax.bar(x + (i - 1) * w, comp_df[col], width=w, label=lbl, color=clr)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=6.7, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=15, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 1.18)
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, loc="lower left", frameon=True)

    fig.suptitle("Ablation Progression: Removing Fact-Checking Discourse (Untouched Test Set)", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_top_terms_exp_c(terms_df: pd.DataFrame, out_path: Path) -> None:
    font_name = pick_devanagari_font()
    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), dpi=300)
    for ax, model_name, title in [
        (axes[0], "Logistic Regression", "Exp C: Top Claim/Lead Terms (Logistic Regression)"),
        (axes[1], "Support Vector Machine (SVM)", "Exp C: Top Claim/Lead Terms (SVM)"),
    ]:
        sub_m = terms_df[terms_df["Model"] == model_name]
        fake_top = sub_m[sub_m["Predicted_Class"] == "Fake Claim (1)"].head(12)
        real_top = sub_m[sub_m["Predicted_Class"] == "Real Lead (0)"].head(12)
        sub = pd.concat([real_top.iloc[::-1], fake_top.iloc[::-1]], ignore_index=True)
        colors = ["#2563eb" if w < 0 else "#ea580c" for w in sub["Weight"]]
        ax.barh(range(len(sub)), sub["Weight"], color=colors)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(sub["Term"], fontsize=9.2)
        ax.axvline(0, color="#334155", linewidth=0.9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Weight (<0 = Real News Lead | >0 = Fake Viral Claim)", fontsize=9)
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Interpretability — Exp C: Claim-Only Pilot (Verbatim Claims vs. Length-Matched Real Leads)", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams["font.family"] = "DejaVu Sans"


def style_excel(path: Path) -> None:
    wb = openpyxl.load_workbook(path)
    fill = PatternFill(start_color="9A3412", end_color="9A3412", fill_type="solid")
    font = Font(color="FFFFFF", bold=True, size=10.5)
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


def main() -> None:
    t_all = time.time()
    ensure_pilot_dirs()
    rng = np.random.default_rng(RANDOM_STATE)

    logger.info("Loading existing splits (read-only) & raw Excel files (read-only)...")
    train_s = pd.read_csv(TRAIN_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    val_s = pd.read_csv(VAL_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    test_s = pd.read_csv(TEST_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    for d in (train_s, val_s, test_s):
        d["label"] = d["label"].astype(int)

    splits_meta = pd.concat(
        [
            train_s[["article_id", "group_id", "label", "source_domain", "split"]],
            val_s[["article_id", "group_id", "label", "source_domain", "split"]],
            test_s[["article_id", "group_id", "label", "source_domain", "split"]],
        ],
        ignore_index=True,
    )

    fake_raw = pd.read_excel(FAKE_EXCEL_PATH, engine="openpyxl")[["article_id", "title", "article_text"]]
    real_raw = pd.read_excel(REAL_EXCEL_PATH, engine="openpyxl")[["article_id", "title", "article_text"]]
    fake_raw["article_id"] = fake_raw["article_id"].astype(str).str.strip()
    real_raw["article_id"] = real_raw["article_id"].astype(str).str.strip()
    raw_all = pd.concat([fake_raw, real_raw], ignore_index=True)

    merged = splits_meta.merge(raw_all, on="article_id", how="inner")
    assert len(merged) == len(splits_meta), "Mismatch merging splits with raw Excel files!"

    # Step 1: Extract verbatim quoted claims from Fake articles
    fake_rows = merged[merged["label"] == LABEL_FAKE].copy()
    extracted_texts = []
    reasons = []
    for txt in fake_rows["article_text"].fillna("").astype(str):
        clm, rsn = extract_verbatim_fake_claim(txt)
        extracted_texts.append("" if clm is None else clm)
        reasons.append(rsn)
    fake_rows["pilot_text"] = extracted_texts
    fake_rows["extract_status"] = reasons
    fake_kept = fake_rows[fake_rows["extract_status"] == "verbatim_quote"].copy().reset_index(drop=True)
    fake_kept["pilot_word_count"] = fake_kept["pilot_text"].map(lambda s: len(s.split()))

    # Empirical word-count pool from TRAINING-split extracted Fake claims ONLY (no test leakage!)
    train_fake_lengths = fake_kept.loc[fake_kept["split"] == "train", "pilot_word_count"].values
    if len(train_fake_lengths) == 0:
        raise RuntimeError("No verbatim Fake claims extracted in train split!")

    # Step 2: Prepare length-matched Real news lead excerpts (sampled from Train Fake length pool)
    real_rows = merged[merged["label"] == LABEL_REAL].copy().reset_index(drop=True)
    real_leads = []
    real_wc = []
    for txt, ttl in zip(real_rows["article_text"], real_rows["title"]):
        lead = prepare_real_lead_text(txt, ttl)
        target_len = int(rng.choice(train_fake_lengths))
        excerpt = truncate_to_target_words(lead, target_len)
        real_leads.append(excerpt)
        real_wc.append(len(excerpt.split()))
    real_rows["pilot_text"] = real_leads
    real_rows["extract_status"] = "length_matched_real_lead"
    real_rows["pilot_word_count"] = real_wc
    real_kept = real_rows[real_rows["pilot_word_count"] >= MIN_CLAIM_WORDS].copy().reset_index(drop=True)

    # Combine pilot dataset
    keep_cols = ["article_id", "group_id", "label", "source_domain", "split", "extract_status", "pilot_text", "pilot_word_count"]
    pilot_df = pd.concat([fake_kept[keep_cols], real_kept[keep_cols]], ignore_index=True)

    # Guarantee zero ASCII/English letters
    ascii_bad = int(pilot_df["pilot_text"].map(lambda s: any(ch.isascii() and ch.isalpha() for ch in s)).sum())
    assert ascii_bad == 0, f"Found {ascii_bad} rows with ASCII letters in pilot_text!"

    # Save pilot dataset + manual review sample (50 Fake + 50 Real)
    pilot_df.to_csv(PILOT_DIR / "claim_only_dataset.csv", index=False, encoding="utf-8-sig")
    safe_pilot = pilot_df.copy()
    safe_pilot["pilot_text"] = safe_pilot["pilot_text"].map(sanitize_for_excel)
    safe_pilot.to_excel(PILOT_DIR / "claim_only_dataset.xlsx", index=False, engine="openpyxl")

    audit_fake = fake_kept[keep_cols].sample(min(50, len(fake_kept)), random_state=RANDOM_STATE)
    audit_real = real_kept[keep_cols].sample(min(50, len(real_kept)), random_state=RANDOM_STATE)
    audit_sample_df = pd.concat([audit_fake, audit_real], ignore_index=True)
    audit_sample_df.to_csv(PILOT_DIR / "manual_audit_samples.csv", index=False, encoding="utf-8-sig")

    # Extraction audit stats
    split_counts = {}
    for sp in ("train", "validation", "test"):
        sub = pilot_df[pilot_df["split"] == sp]
        split_counts[sp] = {
            "total": int(len(sub)),
            "real_0": int((sub["label"] == LABEL_REAL).sum()),
            "fake_1": int((sub["label"] == LABEL_FAKE).sum()),
            "real_median_words": float(sub.loc[sub["label"] == LABEL_REAL, "pilot_word_count"].median()),
            "fake_median_words": float(sub.loc[sub["label"] == LABEL_FAKE, "pilot_word_count"].median()),
        }

    domain_coverage = {}
    for dom in sorted(fake_rows["source_domain"].unique()):
        tot = int((fake_rows["source_domain"] == dom).sum())
        kept = int((fake_kept["source_domain"] == dom).sum())
        domain_coverage[dom] = {"total": tot, "extracted_claims": kept, "coverage_pct": round(100.0 * kept / max(1, tot), 2)}

    ext_audit = {
        "experiment": "Exp_C_Claim_Only_Pilot",
        "min_claim_words": MIN_CLAIM_WORDS,
        "fake_total": int(len(fake_rows)),
        "fake_extracted_verbatim_claims": int(len(fake_kept)),
        "fake_coverage_pct": round(100.0 * len(fake_kept) / max(1, len(fake_rows)), 2),
        "fake_domain_coverage": domain_coverage,
        "real_total": int(len(real_rows)),
        "real_retained_length_matched": int(len(real_kept)),
        "fake_median_words_overall": float(fake_kept["pilot_word_count"].median()),
        "real_median_words_overall": float(real_kept["pilot_word_count"].median()),
        "ascii_letters_remaining": ascii_bad,
        "splits": split_counts,
        "note": "Real lead word counts sampled strictly from TRAINING-split extracted Fake claim lengths (random_state=42).",
    }
    (PILOT_DIR / "extraction_audit.json").write_text(json.dumps(ext_audit, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        "Extraction done: Fake verbatim claims=%d/%d (%.1f%%, median=%0.f words) | Real leads=%d (median=%0.f words)",
        len(fake_kept), len(fake_rows), ext_audit["fake_coverage_pct"],
        ext_audit["fake_median_words_overall"], len(real_kept), ext_audit["real_median_words_overall"],
    )
    logger.info("Split breakdown: %s", split_counts)

    # Step 3: Train & tune all 5 ML models on pilot Train split ONLY
    tr_df = pilot_df[pilot_df["split"] == "train"].copy().reset_index(drop=True)
    va_df = pilot_df[pilot_df["split"] == "validation"].copy().reset_index(drop=True)
    te_df = pilot_df[pilot_df["split"] == "test"].copy().reset_index(drop=True)

    X_train, y_train, g_train = tr_df["pilot_text"].values, tr_df["label"].values, tr_df["group_id"].values
    X_val, y_val = va_df["pilot_text"].values, va_df["label"].values
    X_test, y_test = te_df["pilot_text"].values, te_df["label"].values

    n_real_tr = int((y_train == LABEL_REAL).sum())
    n_fake_tr = int((y_train == LABEL_FAKE).sum())
    scale_pos_weight = float(n_real_tr / max(1, n_fake_tr))

    variant_specs = {"w11_12k": (1, 1), "w12_12k": (1, 2)}
    full_cache: Dict[str, Tuple[TfidfVectorizer, csr_matrix]] = {}
    val_cache: Dict[str, csr_matrix] = {}
    test_cache: Dict[str, csr_matrix] = {}
    for vname, ng in variant_specs.items():
        vec = build_tfidf(ngram_range=ng, max_features=12000)
        X_tr_m = vec.fit_transform(X_train).tocsr()
        verify_marathi_only_vocab(vec)
        full_cache[vname] = (vec, X_tr_m)
        val_cache[vname] = vec.transform(X_val).tocsr()
        test_cache[vname] = vec.transform(X_test).tocsr()

    joblib.dump(full_cache["w12_12k"][0], PILOT_DIR / "tfidf_vectorizer_exp_c.joblib")

    sgkf = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_indices = list(sgkf.split(X_train, y_train, groups=g_train))
    fold_cache: Dict[str, List[Tuple[csr_matrix, np.ndarray, csr_matrix, np.ndarray]]] = {k: [] for k in variant_specs}
    for tr_idx, va_idx in fold_indices:
        for vname, ng in variant_specs.items():
            vec = build_tfidf(ngram_range=ng, max_features=12000)
            fold_cache[vname].append(
                (
                    vec.fit_transform(X_train[tr_idx]).tocsr(),
                    y_train[tr_idx],
                    vec.transform(X_train[va_idx]).tocsr(),
                    y_train[va_idx],
                )
            )

    val_rows = []
    test_rows = []
    cm_rows = []
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    fitted_pipes: Dict[str, Pipeline] = {}
    report_blocks = [
        "EXPERIMENT: Exp_C_Claim_Only_Pilot",
        f"Test set size: {len(te_df)} (Real Lead [0] = {int((y_test == LABEL_REAL).sum())}, Fake Claim [1] = {int((y_test == LABEL_FAKE).sum())})",
        "Positive class: 1 = Fake Claim | Negative class: 0 = Real News Lead",
        "Length-matched using Training-split Fake claim length distribution.",
        "=" * 78,
    ]

    for slug, display_name in MODEL_SPECS:
        t0 = time.time()
        variants, grid = get_search_space(slug)
        best_mean, best_std, best_var, best_params = -1.0, 0.0, "", {}
        for vname in variants:
            for params in grid:
                scores = []
                for X_tr_f, y_tr_f, X_va_f, y_va_f in fold_cache[vname]:
                    clf = make_estimator(slug, params, scale_pos_weight)
                    clf.fit(X_tr_f, y_tr_f)
                    scores.append(float(f1_score(y_va_f, clf.predict(X_va_f), average="macro", zero_division=0)))
                m_s = float(np.mean(scores))
                if m_s > best_mean:
                    best_mean, best_std, best_var, best_params = m_s, float(np.std(scores)), vname, params

        # Refit winning pipeline on FULL Train split only
        best_vec, X_tr_best = full_cache[best_var]
        best_clf = make_estimator(slug, best_params, scale_pos_weight)
        best_clf.fit(X_tr_best, y_train)
        best_pipe = Pipeline([("tfidf", best_vec), ("clf", best_clf)])
        fitted_pipes[slug] = best_pipe
        joblib.dump(best_pipe, PILOT_MODELS_DIR / f"{slug}.joblib")
        elapsed = round(time.time() - t0, 2)

        # Validation score
        vm = compute_metrics(y_val, best_clf.predict(val_cache[best_var]), best_clf.predict_proba(val_cache[best_var])[:, 1])
        val_rows.append(
            {
                "Model": display_name,
                "Model_Slug": slug,
                "CV_Mean_F1_Macro": round(best_mean, 4),
                "CV_Std_F1_Macro": round(best_std, 4),
                "Val_Accuracy": vm["Accuracy"],
                "Val_F1_Fake": vm["F1_Fake"],
                "Val_F1_Macro": vm["F1_Macro"],
                "Val_ROC_AUC": vm["ROC_AUC"],
                "Train_Time_Sec": elapsed,
                "Best_Params": json.dumps({"tfidf_variant": best_var, **best_params}),
            }
        )

        # Untouched Test evaluation (run strictly AFTER selection)
        y_pred = best_clf.predict(test_cache[best_var])
        y_prob = best_clf.predict_proba(test_cache[best_var])[:, 1]
        tm = compute_metrics(y_test, y_pred, y_prob)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[LABEL_REAL, LABEL_FAKE]).ravel()
        fpr, tpr, _ = roc_curve(y_test, y_prob, pos_label=LABEL_FAKE)
        roc_data[slug] = (fpr, tpr, tm["ROC_AUC"])

        test_rows.append(
            {
                "Experiment": "Exp_C_Claim_Only_Pilot",
                "Model": display_name,
                "Model_Slug": slug,
                "Test_Samples": int(len(y_test)),
                **tm,
                "TN_Real_as_Real": int(tn),
                "FP_Real_as_Fake": int(fp),
                "FN_Fake_as_Real": int(fn),
                "TP_Fake_as_Fake": int(tp),
            }
        )
        cm_rows.append(
            {
                "Model": display_name,
                "True_Real_Pred_Real_TN": int(tn),
                "True_Real_Pred_Fake_FP": int(fp),
                "True_Fake_Pred_Real_FN": int(fn),
                "True_Fake_Pred_Fake_TP": int(tp),
            }
        )
        report_blocks.append(f"\nModel: {display_name}\n" + "-" * 78)
        report_blocks.append(
            classification_report(
                y_test, y_pred, labels=[LABEL_REAL, LABEL_FAKE],
                target_names=["Real Lead (0)", "Fake Claim (1)"], digits=4, zero_division=0,
            )
        )
        report_blocks.append(f"ROC-AUC (Fake Claim = 1): {tm['ROC_AUC']:.4f} | TN={tn}, FP={fp}, FN={fn}, TP={tp}")

        logger.info(
            "  [%s] CV=%.4f±%.4f | Val Macro-F1=%.4f | TEST Acc=%.4f, Prec=%.4f, Rec=%.4f, F1=%.4f, Macro-F1=%.4f, AUC=%.4f | %.1fs",
            display_name, best_mean, best_std, vm["F1_Macro"],
            tm["Accuracy"], tm["Precision_Fake"], tm["Recall_Fake"], tm["F1_Fake"], tm["F1_Macro"], tm["ROC_AUC"], elapsed,
        )

    val_df_out = pd.DataFrame(val_rows).sort_values("Val_F1_Macro", ascending=False).reset_index(drop=True)
    test_df_out = pd.DataFrame(test_rows).sort_values("F1_Macro", ascending=False).reset_index(drop=True)
    cm_df_out = pd.DataFrame(cm_rows)

    val_df_out.to_csv(PILOT_DIR / "validation_results.csv", index=False, encoding="utf-8-sig")
    test_df_out.to_csv(PILOT_DIR / "test_results.csv", index=False, encoding="utf-8-sig")
    cm_df_out.to_csv(PILOT_DIR / "confusion_matrices.csv", index=False, encoding="utf-8-sig")
    (PILOT_DIR / "classification_reports.txt").write_text("\n".join(report_blocks), encoding="utf-8")

    terms_df = extract_top_terms(fitted_pipes["logistic_regression"], fitted_pipes["svm"], top_k=25)
    terms_df.to_csv(PILOT_DIR / "top_tfidf_features.csv", index=False, encoding="utf-8-sig")

    # Build 3-way Exp A vs Exp B vs Exp C comparison (reads existing CSVs strictly read-only)
    exp_a = pd.read_csv(RESULTS_DIR / "test_results.csv")
    exp_b = pd.read_csv(RESULTS_DIR / "debiased_test_results.csv")
    comp_df = (
        exp_a[["Model", "Model_Slug", "Accuracy", "F1_Fake", "F1_Macro", "ROC_AUC"]]
        .merge(exp_b[["Model_Slug", "Accuracy", "F1_Fake", "F1_Macro", "ROC_AUC"]], on="Model_Slug", suffixes=("_ExpA", "_ExpB"))
        .merge(
            test_df_out[["Model_Slug", "Accuracy", "F1_Fake", "F1_Macro", "ROC_AUC"]].rename(
                columns={
                    "Accuracy": "Accuracy_ExpC",
                    "F1_Fake": "F1_Fake_ExpC",
                    "F1_Macro": "F1_Macro_ExpC",
                    "ROC_AUC": "ROC_AUC_ExpC",
                }
            ),
            on="Model_Slug",
        )
    )
    comp_df["Delta_MacroF1_C_minus_A"] = (comp_df["F1_Macro_ExpC"] - comp_df["F1_Macro_ExpA"]).round(4)
    comp_df["Delta_AUC_C_minus_A"] = (comp_df["ROC_AUC_ExpC"] - comp_df["ROC_AUC_ExpA"]).round(4)
    comp_df = comp_df.sort_values("F1_Macro_ExpC", ascending=False).reset_index(drop=True)
    comp_df.to_csv(PILOT_DIR / "exp_a_vs_b_vs_c_comparison.csv", index=False, encoding="utf-8-sig")

    # Figures
    plot_all_cms(cm_df_out, test_df_out, PILOT_FIGURES_DIR / "confusion_matrices_exp_c.png")
    plot_roc_curves(roc_data, PILOT_FIGURES_DIR / "roc_curves_exp_c.png")
    plot_three_way_comparison(comp_df, PILOT_FIGURES_DIR / "exp_a_vs_b_vs_c_macro_f1.png")
    plot_top_terms_exp_c(terms_df, PILOT_FIGURES_DIR / "top_tfidf_terms_exp_c.png")

    # Presentation Excel workbook
    xlsx_path = PILOT_DIR / "claim_only_pilot_summary.xlsx"
    overview_df = pd.DataFrame(
        [
            {"Item": "Pilot Experiment", "Details": "Experiment C — Claim-Only Classification Pilot (Non-Destructive)"},
            {"Item": "Research Question", "Details": "Does the model still perform well when fact-checking discourse is removed?"},
            {"Item": "Fake Input (label=1)", "Details": f"First verbatim quoted Marathi claim (>= {MIN_CLAIM_WORDS} words, excluding fact-checker self-refs/verdicts). Coverage: {ext_audit['fake_coverage_pct']}% ({len(fake_kept)}/{len(fake_rows)})."},
            {"Item": "Real Input (label=0)", "Details": "Marathi news lead excerpt with publisher dateline stripped, length-matched to Training Fake claim word-count distribution."},
            {"Item": "Word Count Parity", "Details": f"Median words — Fake Claims: {ext_audit['fake_median_words_overall']:.0f} | Real Leads: {ext_audit['real_median_words_overall']:.0f}"},
            {"Item": "Split Reuse & Anti-Leakage", "Details": "Exact existing train/val/test group_id splits reused; 5-fold StratifiedGroupKFold; Test untouched until final eval."},
            {"Item": "ASCII/English Guarantee", "Details": "0 English/ASCII letters in any pilot text or TF-IDF vocabulary."},
            {"Item": "Manual Spot-Check File", "Details": "outputs/claim_only_pilot/manual_audit_samples.csv (50 random Fake + 50 random Real)."},
        ]
    )
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        overview_df.to_excel(writer, sheet_name="Overview", index=False)
        comp_df.to_excel(writer, sheet_name="ExpA_vs_ExpB_vs_ExpC", index=False)
        val_df_out.to_excel(writer, sheet_name="ExpC_CV_Validation", index=False)
        test_df_out.to_excel(writer, sheet_name="ExpC_Test_Results", index=False)
        cm_df_out.to_excel(writer, sheet_name="ExpC_Confusion_Matrices", index=False)
        terms_df.to_excel(writer, sheet_name="ExpC_Top_TFIDF_Terms", index=False)
        audit_sample_df.to_excel(writer, sheet_name="Manual_Audit_100_Samples", index=False)
    style_excel(xlsx_path)

    print("\n" + "=" * 84)
    print("EXP C (CLAIM-ONLY PILOT) — UNTOUCHED TEST SET RESULTS")
    print("=" * 84)
    print(test_df_out[["Model", "Accuracy", "Precision_Fake", "Recall_Fake", "F1_Fake", "F1_Macro", "ROC_AUC", "TN_Real_as_Real", "FP_Real_as_Fake", "FN_Fake_as_Real", "TP_Fake_as_Fake"]].to_string(index=False))

    print("\n" + "=" * 84)
    print("3-WAY ABLATION COMPARISON: EXP A -> EXP B -> EXP C")
    print("=" * 84)
    print(comp_df.to_string(index=False))

    logger.info("Claim-Only Pilot completed in %.1fs! Workbook saved: %s", time.time() - t_all, xlsx_path)


if __name__ == "__main__":
    main()
