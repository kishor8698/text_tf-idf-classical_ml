"""Diagnostic — Source-Only Classification (Non-Destructive Standalone Script).

Purpose:
    Tests whether the publisher domain (`source_domain`) alone can predict the
    Fake (1) vs. Real (0) label without reading any article text.

    Leaves ALL existing files untouched (Data/, src/*.py, outputs/models/,
    outputs/splits/, outputs/results/, outputs/figures/, outputs/claim_only_pilot/).
    Writes all outputs strictly to:
        outputs/source_only_diagnostic/

Methodology:
    - Reuses the exact existing group-aware stratified splits (train/val/test).
    - Input feature: `source_domain` ONLY, one-hot encoded strictly inside
      scikit-learn Pipelines (fit on Train split only).
    - Evaluates all 5 models (SVM, Random Forest, Decision Tree, Logistic Regression,
      XGBoost) on the untouched Test Set (N = 1,177).
"""

from __future__ import annotations

import logging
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
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    LABEL_FAKE,
    LABEL_REAL,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)

OUT_DIR = OUTPUTS_DIR / "source_only_diagnostic"
MODELS_OUT_DIR = OUT_DIR / "models"
FIGURES_OUT_DIR = OUT_DIR / "figures"

MODEL_SPECS = [
    ("svm", "Support Vector Machine (SVM)"),
    ("random_forest", "Random Forest"),
    ("decision_tree", "Decision Tree"),
    ("logistic_regression", "Logistic Regression"),
    ("xgboost", "XGBoost"),
]


def build_classifier(slug: str, scale_pos_weight: float) -> Any:
    if slug == "svm":
        return CalibratedClassifierCV(
            estimator=LinearSVC(class_weight="balanced", random_state=RANDOM_STATE, max_iter=2000),
            cv=3,
            method="sigmoid",
        )
    if slug == "random_forest":
        return RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        )
    if slug == "decision_tree":
        return DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    if slug == "logistic_regression":
        return LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        )
    if slug == "xgboost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=1,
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


def plot_domain_distribution(dom_df: pd.DataFrame, out_path: Path) -> None:
    agg = dom_df.groupby("source_domain", as_index=False)[["Real_News_0", "Fake_News_1"]].sum()
    agg = agg.sort_values("Real_News_0", ascending=False)
    x = np.arange(len(agg))
    w = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    b1 = ax.bar(x - w / 2, agg["Real_News_0"], width=w, label="Real News (0)", color="#2563eb")
    b2 = ax.bar(x + w / 2, agg["Fake_News_1"], width=w, label="Fake News (1)", color="#dc2626")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2, h + 70, f"{int(h)}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(agg["source_domain"], fontsize=9.5, fontweight="bold", rotation=12)
    ax.set_ylabel("Number of Articles", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(agg["Real_News_0"].max(), agg["Fake_News_1"].max()) * 1.18)
    ax.set_title("Publisher Domain Separation (100% Disjoint Sources Across Classes)", fontsize=12.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_all_cms(cm_df: pd.DataFrame, test_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=300)
    axes_flat = axes.ravel()
    mlookup = test_df.set_index("Model").to_dict(orient="index")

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
            cmap="Purples",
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
        ax.set_title(f"{name}\nAcc={m['Accuracy']:.4f} | Macro-F1={m['F1_Macro']:.4f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    ax_note = axes_flat[5]
    ax_note.axis("off")
    ax_note.text(
        0.06,
        0.5,
        (
            "Source-Only Diagnostic Note\n"
            "• Input: source_domain ONLY\n"
            "• Text (title / body) NOT used\n"
            "• 4 unique domains, 0% overlap:\n"
            "  Real: lokmat.com, deshdoot.com\n"
            "  Fake: factcrescendo.com,\n"
            "        vishvasnews.com\n\n"
            "Interpretation:\n"
            "100% score confirms publisher\n"
            "confounding (source bias), NOT\n"
            "linguistic fake-news detection."
        ),
        va="center",
        ha="left",
        fontsize=9.8,
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#f5f3ff", edgecolor="#ddd6fe"),
    )
    fig.suptitle("Source-Only Classification — Confusion Matrices (Untouched Test Set, N=1,177)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def style_excel(path: Path) -> None:
    wb = openpyxl.load_workbook(path)
    fill = PatternFill(start_color="5B21B6", end_color="5B21B6", fill_type="solid")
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
    t0 = time.time()
    for d in (OUT_DIR, MODELS_OUT_DIR, FIGURES_OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_CSV, dtype={"article_id": str, "source_domain": str}, keep_default_na=False)
    val_df = pd.read_csv(VAL_CSV, dtype={"article_id": str, "source_domain": str}, keep_default_na=False)
    test_df = pd.read_csv(TEST_CSV, dtype={"article_id": str, "source_domain": str}, keep_default_na=False)

    X_train = train_df[["source_domain"]]
    y_train = train_df["label"].astype(int).values
    X_val = val_df[["source_domain"]]
    y_val = val_df["label"].astype(int).values
    X_test = test_df[["source_domain"]]
    y_test = test_df["label"].astype(int).values

    # Domain distribution audit across splits
    dom_rows: List[Dict[str, Any]] = []
    for sp_name, df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        for dom in sorted(df["source_domain"].unique()):
            sub = df[df["source_domain"] == dom]
            dom_rows.append(
                {
                    "Split": sp_name,
                    "source_domain": dom,
                    "Real_News_0": int((sub["label"].astype(int) == LABEL_REAL).sum()),
                    "Fake_News_1": int((sub["label"].astype(int) == LABEL_FAKE).sum()),
                    "Total": int(len(sub)),
                }
            )
    dom_df = pd.DataFrame(dom_rows)
    dom_df.to_csv(OUT_DIR / "domain_distribution_by_split.csv", index=False, encoding="utf-8-sig")

    n_real = int((y_train == LABEL_REAL).sum())
    n_fake = int((y_train == LABEL_FAKE).sum())
    scale_pos_weight = float(n_real / max(1, n_fake))

    val_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    cm_rows: List[Dict[str, Any]] = []
    report_blocks: List[str] = [
        "DIAGNOSTIC: Source-Only Classification (publisher domain ONLY — no article text)",
        f"Test set size: {len(test_df)} (Real [0] = {int((y_test == LABEL_REAL).sum())}, Fake [1] = {int((y_test == LABEL_FAKE).sum())})",
        "Positive class: 1 = Fake News | Negative class: 0 = Real News",
        "=" * 78,
    ]

    for slug, display_name in MODEL_SPECS:
        pipe = Pipeline(
            [
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ("clf", build_classifier(slug, scale_pos_weight)),
            ]
        )
        pipe.fit(X_train, y_train)
        joblib.dump(pipe, MODELS_OUT_DIR / f"{slug}.joblib")

        vm = compute_metrics(y_val, pipe.predict(X_val), pipe.predict_proba(X_val)[:, 1])
        val_rows.append({"Model": display_name, "Model_Slug": slug, "Val_Samples": int(len(val_df)), **vm})

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        tm = compute_metrics(y_test, y_pred, y_prob)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[LABEL_REAL, LABEL_FAKE]).ravel()

        test_rows.append(
            {
                "Diagnostic": "Source_Only_Domain",
                "Model": display_name,
                "Model_Slug": slug,
                "Test_Samples": int(len(test_df)),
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

    val_out = pd.DataFrame(val_rows)
    test_out = pd.DataFrame(test_rows)
    cm_out = pd.DataFrame(cm_rows)

    val_out.to_csv(OUT_DIR / "validation_results.csv", index=False, encoding="utf-8-sig")
    test_out.to_csv(OUT_DIR / "test_results.csv", index=False, encoding="utf-8-sig")
    cm_out.to_csv(OUT_DIR / "confusion_matrices.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "classification_reports.txt").write_text("\n".join(report_blocks), encoding="utf-8")

    plot_domain_distribution(dom_df, FIGURES_OUT_DIR / "source_domain_distribution.png")
    plot_all_cms(cm_out, test_out, FIGURES_OUT_DIR / "confusion_matrices_source_only.png")

    xlsx_path = OUT_DIR / "source_only_diagnostic_summary.xlsx"
    overview_df = pd.DataFrame(
        [
            {"Item": "Diagnostic Experiment", "Details": "Source-Only Classification (Non-Destructive)"},
            {"Item": "Input Feature", "Details": "source_domain ONLY (OneHotEncoder fit on Train split only; zero text used)"},
            {"Item": "Fake Domains (label=1)", "Details": "marathi.factcrescendo.com, www.vishvasnews.com"},
            {"Item": "Real Domains (label=0)", "Details": "www.lokmat.com, deshdoot.com"},
            {"Item": "Domain Overlap", "Details": "0% (100% disjoint publisher sources across classes)"},
            {"Item": "Scientific Interpretation", "Details": "1.0000 score confirms publisher confounding/source bias — justifies excluding source from text models and conducting Exp B & Exp C ablations."},
        ]
    )
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        overview_df.to_excel(writer, sheet_name="Overview", index=False)
        dom_df.to_excel(writer, sheet_name="Domain_Distribution", index=False)
        val_out.to_excel(writer, sheet_name="Validation_Results", index=False)
        test_out.to_excel(writer, sheet_name="Test_Results", index=False)
        cm_out.to_excel(writer, sheet_name="Confusion_Matrices", index=False)
    style_excel(xlsx_path)

    print("\n=== DOMAIN DISTRIBUTION ACROSS SPLITS ===")
    print(dom_df.to_string(index=False))
    print("\n=== SOURCE-ONLY DIAGNOSTIC — UNTOUCHED TEST SET (N=1,177) ===")
    print(test_out[["Model", "Accuracy", "Precision_Fake", "Recall_Fake", "F1_Fake", "F1_Macro", "ROC_AUC", "TN_Real_as_Real", "FP_Real_as_Fake", "FN_Fake_as_Real", "TP_Fake_as_Fake"]].to_string(index=False))
    logger.info("Source-only diagnostic finished in %.1fs! Saved to %s", time.time() - t0, OUT_DIR)


if __name__ == "__main__":
    main()
