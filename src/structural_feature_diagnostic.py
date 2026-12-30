"""Diagnostic — Structural-Feature Classification (Non-Destructive Standalone Script).

Purpose:
    Tests whether surface formatting and structural statistics alone (length,
    punctuation, quotes, script mix, digits, URLs) can distinguish Fake (1) vs.
    Real (0) articles WITHOUT reading any Marathi words, meaning, TF-IDF, or
    source/publisher metadata.

    Leaves ALL existing files untouched (Data/, src/*.py, outputs/models/,
    outputs/splits/, outputs/results/, outputs/figures/, outputs/claim_only_pilot/,
    outputs/source_only_diagnostic/). Writes strictly to:
        outputs/structural_feature_diagnostic/

Methodology:
    - Reuses the exact existing group-aware stratified splits (train/val/test).
    - Reads raw `title` and `article_text` (read-only) solely to compute 22 numeric
      structural features (`image_path` and `source` are completely ignored).
    - Fits scalers/models strictly inside 5-fold StratifiedGroupKFold on Train only.
    - Evaluates all 5 models (SVM, Random Forest, Decision Tree, Logistic Regression,
      XGBoost) on the untouched Test Set (N = 1,177).
"""

from __future__ import annotations

import itertools
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import seaborn as sns
from openpyxl.styles import Alignment, Font, PatternFill
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.preprocessing import StandardScaler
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
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)

OUT_DIR = OUTPUTS_DIR / "structural_feature_diagnostic"
MODELS_OUT_DIR = OUT_DIR / "models"
FIGURES_OUT_DIR = OUT_DIR / "figures"

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
ASCII_ALPHA_RE = re.compile(r"[a-zA-Z]")
DIGIT_RE = re.compile(r"[0-9\u0966-\u096F]")
DEVA_CHAR_RE = re.compile(r"[\u0900-\u097F]")
ALPHA_DEVA_RE = re.compile(r"[\u0900-\u097Fa-zA-Z]")
SENT_SPLIT_RE = re.compile(r"[।.!?]+")
QUOTE_CHAR_RE = re.compile(r'["“”‘’\']')

FEATURE_COLS = [
    "title_char_len",
    "title_word_count",
    "title_avg_word_len",
    "body_char_len",
    "body_word_count",
    "body_avg_word_len",
    "body_sentence_count",
    "body_newline_count",
    "body_missing_flag",
    "title_to_body_word_ratio",
    "title_qmark_count",
    "title_excl_count",
    "title_quote_count",
    "title_colon_count",
    "body_qmark_count",
    "body_excl_count",
    "body_quote_count",
    "ascii_letter_count",
    "ascii_letter_ratio",
    "digit_count",
    "url_count",
    "devanagari_char_ratio",
]

MODEL_SPECS = [
    ("svm", "Support Vector Machine (SVM)"),
    ("random_forest", "Random Forest"),
    ("decision_tree", "Decision Tree"),
    ("logistic_regression", "Logistic Regression"),
    ("xgboost", "XGBoost"),
]


def extract_row_features(title_obj: object, body_obj: object) -> Dict[str, float]:
    title = "" if pd.isna(title_obj) else str(title_obj).strip()
    body = "" if pd.isna(body_obj) else str(body_obj).strip()
    combined = f"{title} {body}".strip()

    t_words = title.split() if title else []
    b_words = body.split() if body else []
    t_wc = len(t_words)
    b_wc = len(b_words)

    sents = [s for s in SENT_SPLIT_RE.split(body) if s.strip()] if body else []
    alpha_deva = len(ALPHA_DEVA_RE.findall(combined))
    ascii_cnt = len(ASCII_ALPHA_RE.findall(combined))
    deva_cnt = len(DEVA_CHAR_RE.findall(combined))

    return {
        "title_char_len": float(len(title)),
        "title_word_count": float(t_wc),
        "title_avg_word_len": float(np.mean([len(w) for w in t_words])) if t_wc else 0.0,
        "body_char_len": float(len(body)),
        "body_word_count": float(b_wc),
        "body_avg_word_len": float(np.mean([len(w) for w in b_words])) if b_wc else 0.0,
        "body_sentence_count": float(len(sents)),
        "body_newline_count": float(body.count("\n")),
        "body_missing_flag": 1.0 if b_wc == 0 else 0.0,
        "title_to_body_word_ratio": float(t_wc / max(1, b_wc)),
        "title_qmark_count": float(title.count("?")),
        "title_excl_count": float(title.count("!")),
        "title_quote_count": float(len(QUOTE_CHAR_RE.findall(title))),
        "title_colon_count": float(title.count(":")),
        "body_qmark_count": float(body.count("?")),
        "body_excl_count": float(body.count("!")),
        "body_quote_count": float(len(QUOTE_CHAR_RE.findall(body))),
        "ascii_letter_count": float(ascii_cnt),
        "ascii_letter_ratio": float(ascii_cnt / max(1, alpha_deva)),
        "digit_count": float(len(DIGIT_RE.findall(combined))),
        "url_count": float(len(URL_RE.findall(combined))),
        "devanagari_char_ratio": float(deva_cnt / max(1, alpha_deva)),
    }


def make_pipeline(slug: str, params: Dict[str, Any], scale_pos_weight: float) -> Pipeline:
    if slug == "svm":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            C=params["C"], class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000
                        ),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ]
        )
    if slug == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=params["C"], class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
                    ),
                ),
            ]
        )
    if slug == "random_forest":
        return Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=params["n_estimators"],
                        max_depth=params["max_depth"],
                        min_samples_leaf=params["min_samples_leaf"],
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                )
            ]
        )
    if slug == "decision_tree":
        return Pipeline(
            [
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=params["max_depth"],
                        min_samples_leaf=params["min_samples_leaf"],
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                )
            ]
        )
    if slug == "xgboost":
        return Pipeline(
            [
                (
                    "clf",
                    XGBClassifier(
                        objective="binary:logistic",
                        eval_metric="logloss",
                        n_estimators=params["n_estimators"],
                        max_depth=params["max_depth"],
                        learning_rate=params["learning_rate"],
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=scale_pos_weight,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                )
            ]
        )
    raise ValueError(slug)


def get_grid(slug: str) -> List[Dict[str, Any]]:
    if slug in ("svm", "logistic_regression"):
        return [{"C": c} for c in (0.1, 0.5, 1.0, 2.0, 5.0)]
    if slug == "random_forest":
        return [
            {"n_estimators": n, "max_depth": d, "min_samples_leaf": l}
            for n, d, l in itertools.product((150, 300), (10, 20, None), (1, 2))
        ]
    if slug == "decision_tree":
        return [
            {"max_depth": d, "min_samples_leaf": l}
            for d, l in itertools.product((4, 6, 10, 15, None), (1, 3, 5))
        ]
    if slug == "xgboost":
        return [
            {"n_estimators": n, "max_depth": d, "learning_rate": lr}
            for n, d, lr in itertools.product((100, 200), (3, 5), (0.05, 0.1))
        ]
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
            cmap="Greens",
            cbar=False,
            square=True,
            linewidths=1.0,
            linecolor="white",
            annot_kws={"size": 10, "weight": "bold"},
            xticklabels=["Real (0)", "Fake (1)"],
            yticklabels=["Real (0)", "Fake (1)"],
            ax=ax,
        )
        m = mlookup[name]
        ax.set_title(f"{name}\nAcc={m['Accuracy']:.3f} | F1={m['F1_Fake']:.3f} | AUC={m['ROC_AUC']:.3f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    ax_note = axes_flat[5]
    ax_note.axis("off")
    best = metrics_df.iloc[0]
    ax_note.text(
        0.07,
        0.5,
        (
            "Structural-Feature Diagnostic\n"
            "• 22 numeric formatting features\n"
            "• ZERO Marathi words / TF-IDF\n"
            "• ZERO source / image metadata\n"
            "• Same train/val/test splits\n\n"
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
        fontsize=9.8,
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#f0fdf4", edgecolor="#bbf7d0"),
    )
    fig.suptitle("Structural-Feature Classification — Confusion Matrices (Untouched Test Set)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(roc_data: Dict[str, tuple], out_path: Path) -> None:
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
    ax.set_xlabel("False Positive Rate", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=10.5, fontweight="bold")
    ax.set_title("ROC Curves — Structural-Feature Diagnostic (No Text Used)", fontsize=12.5, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_top_features(imp_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=300)
    for ax, model_col, title, color in [
        (axes[0], "RF_Importance", "Random Forest — Top 15 Structural Features", "#059669"),
        (axes[1], "XGB_Importance", "XGBoost — Top 15 Structural Features", "#ea580c"),
    ]:
        sub = imp_df.sort_values(model_col, ascending=False).head(15).iloc[::-1]
        ax.barh(sub["Feature"], sub[model_col], color=color)
        ax.set_xlabel("Feature Importance", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Most Predictive Non-Text Structural / Formatting Features", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def style_excel(path: Path) -> None:
    wb = openpyxl.load_workbook(path)
    fill = PatternFill(start_color="065F46", end_color="065F46", fill_type="solid")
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
    t0_all = time.time()
    for d in (OUT_DIR, MODELS_OUT_DIR, FIGURES_OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    logger.info("Loading existing splits & raw Excel files (read-only)...")
    train_s = pd.read_csv(TRAIN_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    val_s = pd.read_csv(VAL_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    test_s = pd.read_csv(TEST_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    splits_meta = pd.concat(
        [
            train_s[["article_id", "group_id", "label", "split"]],
            val_s[["article_id", "group_id", "label", "split"]],
            test_s[["article_id", "group_id", "label", "split"]],
        ],
        ignore_index=True,
    )
    splits_meta["label"] = splits_meta["label"].astype(int)

    fake_raw = pd.read_excel(FAKE_EXCEL_PATH, engine="openpyxl")[["article_id", "title", "article_text"]]
    real_raw = pd.read_excel(REAL_EXCEL_PATH, engine="openpyxl")[["article_id", "title", "article_text"]]
    fake_raw["article_id"] = fake_raw["article_id"].astype(str).str.strip()
    real_raw["article_id"] = real_raw["article_id"].astype(str).str.strip()
    raw_all = pd.concat([fake_raw, real_raw], ignore_index=True)

    merged = splits_meta.merge(raw_all, on="article_id", how="inner")
    assert len(merged) == len(splits_meta), "Split-to-raw merge mismatch!"

    logger.info("Extracting 22 purely numeric structural/formatting features...")
    feat_dicts = [extract_row_features(t, b) for t, b in zip(merged["title"], merged["article_text"])]
    feat_df = pd.concat([merged[["article_id", "group_id", "label", "split"]], pd.DataFrame(feat_dicts)], axis=1)
    feat_df.to_csv(OUT_DIR / "structural_features_dataset.csv", index=False, encoding="utf-8-sig")

    # Summary stats: Real vs Fake
    stat_rows = []
    for col in FEATURE_COLS:
        r_vals = feat_df.loc[feat_df["label"] == LABEL_REAL, col]
        f_vals = feat_df.loc[feat_df["label"] == LABEL_FAKE, col]
        stat_rows.append(
            {
                "Feature": col,
                "Real_Mean": round(float(r_vals.mean()), 4),
                "Real_Median": round(float(r_vals.median()), 4),
                "Fake_Mean": round(float(f_vals.mean()), 4),
                "Fake_Median": round(float(f_vals.median()), 4),
            }
        )
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(OUT_DIR / "feature_summary_fake_vs_real.csv", index=False, encoding="utf-8-sig")

    tr_df = feat_df[feat_df["split"] == "train"].reset_index(drop=True)
    va_df = feat_df[feat_df["split"] == "validation"].reset_index(drop=True)
    te_df = feat_df[feat_df["split"] == "test"].reset_index(drop=True)

    X_train = tr_df[FEATURE_COLS].values
    y_train = tr_df["label"].values
    g_train = tr_df["group_id"].values
    X_val = va_df[FEATURE_COLS].values
    y_val = va_df["label"].values
    X_test = te_df[FEATURE_COLS].values
    y_test = te_df["label"].values

    scale_pos_weight = float((y_train == LABEL_REAL).sum() / max(1, (y_train == LABEL_FAKE).sum()))
    sgkf = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_indices = list(sgkf.split(X_train, y_train, groups=g_train))

    val_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    cm_rows: List[Dict[str, Any]] = []
    roc_data: Dict[str, tuple] = {}
    fitted: Dict[str, Pipeline] = {}
    report_blocks: List[str] = [
        "DIAGNOSTIC: Structural-Feature Classification (22 numeric features — NO words, NO source)",
        f"Test set size: {len(te_df)} (Real [0] = {int((y_test == LABEL_REAL).sum())}, Fake [1] = {int((y_test == LABEL_FAKE).sum())})",
        "Positive class: 1 = Fake News | Negative class: 0 = Real News",
        "=" * 78,
    ]

    for slug, display_name in MODEL_SPECS:
        t0 = time.time()
        grid = get_grid(slug)
        best_mean, best_std, best_params = -1.0, 0.0, {}
        for params in grid:
            scores = []
            for tr_idx, va_idx in fold_indices:
                pipe = make_pipeline(slug, params, scale_pos_weight)
                pipe.fit(X_train[tr_idx], y_train[tr_idx])
                scores.append(float(f1_score(y_train[va_idx], pipe.predict(X_train[va_idx]), average="macro", zero_division=0)))
            m_s = float(np.mean(scores))
            if m_s > best_mean:
                best_mean, best_std, best_params = m_s, float(np.std(scores)), params

        best_pipe = make_pipeline(slug, best_params, scale_pos_weight)
        best_pipe.fit(X_train, y_train)
        fitted[slug] = best_pipe
        joblib.dump(best_pipe, MODELS_OUT_DIR / f"{slug}.joblib")

        vm = compute_metrics(y_val, best_pipe.predict(X_val), best_pipe.predict_proba(X_val)[:, 1])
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
                "Train_Time_Sec": round(time.time() - t0, 2),
                "Best_Params": json.dumps(best_params),
            }
        )

        y_pred = best_pipe.predict(X_test)
        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        tm = compute_metrics(y_test, y_pred, y_prob)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[LABEL_REAL, LABEL_FAKE]).ravel()
        fpr, tpr, _ = roc_curve(y_test, y_prob, pos_label=LABEL_FAKE)
        roc_data[slug] = (fpr, tpr, tm["ROC_AUC"])

        test_rows.append(
            {
                "Diagnostic": "Structural_Features_Only",
                "Model": display_name,
                "Model_Slug": slug,
                "Test_Samples": int(len(te_df)),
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
                target_names=["Real News (0)", "Fake News (1)"], digits=4, zero_division=0,
            )
        )
        report_blocks.append(f"ROC-AUC (Fake News = 1): {tm['ROC_AUC']:.4f} | TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        logger.info("  [%s] CV=%.4f±%.4f | TEST Acc=%.4f, Prec=%.4f, Rec=%.4f, F1=%.4f, Macro-F1=%.4f, AUC=%.4f",
                    display_name, best_mean, best_std, tm["Accuracy"], tm["Precision_Fake"], tm["Recall_Fake"], tm["F1_Fake"], tm["F1_Macro"], tm["ROC_AUC"])

    val_out = pd.DataFrame(val_rows).sort_values("Val_F1_Macro", ascending=False).reset_index(drop=True)
    test_out = pd.DataFrame(test_rows).sort_values("F1_Macro", ascending=False).reset_index(drop=True)
    cm_out = pd.DataFrame(cm_rows)

    val_out.to_csv(OUT_DIR / "validation_results.csv", index=False, encoding="utf-8-sig")
    test_out.to_csv(OUT_DIR / "test_results.csv", index=False, encoding="utf-8-sig")
    cm_out.to_csv(OUT_DIR / "confusion_matrices.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "classification_reports.txt").write_text("\n".join(report_blocks), encoding="utf-8")

    # Feature importances (RF & XGB)
    imp_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLS,
            "RF_Importance": np.round(fitted["random_forest"].named_steps["clf"].feature_importances_, 5),
            "XGB_Importance": np.round(fitted["xgboost"].named_steps["clf"].feature_importances_, 5),
        }
    ).sort_values("RF_Importance", ascending=False).reset_index(drop=True)
    imp_df.to_csv(OUT_DIR / "feature_importances.csv", index=False, encoding="utf-8-sig")

    # Figures
    plot_all_cms(cm_out, test_out, FIGURES_OUT_DIR / "confusion_matrices_structural.png")
    plot_roc_curves(roc_data, FIGURES_OUT_DIR / "roc_curves_structural.png")
    plot_top_features(imp_df, FIGURES_OUT_DIR / "top_structural_features.png")

    # Excel summary workbook
    xlsx_path = OUT_DIR / "structural_feature_diagnostic_summary.xlsx"
    overview_df = pd.DataFrame(
        [
            {"Item": "Diagnostic Experiment", "Details": "Structural-Feature Classification (Non-Destructive)"},
            {"Item": "Features Used", "Details": "22 numeric formatting/length/punctuation/script/URL features (ZERO Marathi words, ZERO TF-IDF, ZERO source/image metadata)"},
            {"Item": "Splits Reused", "Details": "Exact existing group_id stratified splits (5,487 Train / 1,175 Val / 1,177 Test)"},
            {"Item": "CV Strategy", "Details": "5-fold StratifiedGroupKFold inside Train only; Test untouched until final eval"},
        ]
    )
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        overview_df.to_excel(writer, sheet_name="Overview", index=False)
        stat_df.to_excel(writer, sheet_name="Feature_Summary_Real_vs_Fake", index=False)
        val_out.to_excel(writer, sheet_name="Validation_Results", index=False)
        test_out.to_excel(writer, sheet_name="Test_Results", index=False)
        cm_out.to_excel(writer, sheet_name="Confusion_Matrices", index=False)
        imp_df.to_excel(writer, sheet_name="Feature_Importances", index=False)
    style_excel(xlsx_path)

    print("\n=== STRUCTURAL-FEATURE DIAGNOSTIC — UNTOUCHED TEST SET (N=1,177) ===")
    print(test_out[["Model", "Accuracy", "Precision_Fake", "Recall_Fake", "F1_Fake", "F1_Macro", "ROC_AUC", "TN_Real_as_Real", "FP_Real_as_Fake", "FN_Fake_as_Real", "TP_Fake_as_Fake"]].to_string(index=False))
    print("\n=== TOP 10 STRUCTURAL FEATURES (Random Forest / XGBoost) ===")
    print(imp_df.head(10).to_string(index=False))
    logger.info("Structural-feature diagnostic finished in %.1fs! Saved to %s", time.time() - t0_all, OUT_DIR)


if __name__ == "__main__":
    main()
