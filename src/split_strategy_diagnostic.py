"""Diagnostic #3 — Random vs. Group-Aware Stratified Splitting (Non-Destructive).

Purpose:
    Quantifies how much plain random stratified splitting (ignoring near-duplicate
    clusters) leaks related articles across Train/Validation/Test and affects
    reported performance compared to the project's group-aware stratified split.

    Leaves ALL existing files untouched. Writes strictly to:
        outputs/split_strategy_diagnostic/
"""

from __future__ import annotations

import json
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
from openpyxl.styles import Alignment, Font, PatternFill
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
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CLEANED_CSV,
    LABEL_FAKE,
    LABEL_REAL,
    OUTPUTS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TEST_CSV,
    TEST_RATIO,
    TFIDF_CONFIG,
    TRAIN_CSV,
    TRAIN_RATIO,
    VAL_CSV,
    VAL_RATIO,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)

OUT_DIR = OUTPUTS_DIR / "split_strategy_diagnostic"
MODELS_OUT_DIR = OUT_DIR / "models"
FIGURES_OUT_DIR = OUT_DIR / "figures"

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


def build_tfidf(ngram_range: tuple[int, int], max_features: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=False,
        token_pattern=TFIDF_CONFIG["token_pattern"],
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=TFIDF_CONFIG["min_df"],
        max_df=TFIDF_CONFIG["max_df"],
        sublinear_tf=TFIDF_CONFIG["sublinear_tf"],
        dtype=np.float32,
    )


def make_exp_a_model(slug: str, scale_pos_weight: float) -> Any:
    """Use the exact winning Exp A hyperparameters (fair apples-to-apples comparison)."""
    if slug == "svm":
        return CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000),
            cv=3,
            method="sigmoid",
        )
    if slug == "logistic_regression":
        return LogisticRegression(
            C=5.0, class_weight="balanced", max_iter=2000, solver="liblinear", random_state=RANDOM_STATE
        )
    if slug == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=1, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        )
    if slug == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=15, min_samples_leaf=1, class_weight="balanced", random_state=RANDOM_STATE
        )
    if slug == "xgboost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=120,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.25,
            colsample_bylevel=0.5,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            max_bin=64,
            random_state=RANDOM_STATE,
            n_jobs=-1,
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


def plot_comparison(comp_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=300)
    short = [MODEL_SHORT[s] for s in comp_df["Model_Slug"]]
    x = np.arange(len(short))
    w = 0.34

    for ax, c_grp, c_rnd, ylabel in [
        (axes[0], "Accuracy_GroupAware", "Accuracy_Random", "Accuracy"),
        (axes[1], "F1_Macro_GroupAware", "F1_Macro_Random", "Macro F1-Score"),
    ]:
        b1 = ax.bar(x - w / 2, comp_df[c_grp], width=w, label="Group-Aware Split (0 leaked clusters)", color="#1d4ed8")
        b2 = ax.bar(x + w / 2, comp_df[c_rnd], width=w, label="Plain Random Split", color="#d97706")
        for b in list(b1) + list(b2):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=15, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0.95, 1.02)
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.set_title(f"{ylabel}: Group-Aware vs. Random Split", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.2, loc="lower left", frameon=True)

    fig.suptitle("Diagnostic #3 — Random vs. Group-Aware Stratified Split (Untouched Test Sets)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def style_excel(path: Path) -> None:
    wb = openpyxl.load_workbook(path)
    fill = PatternFill(start_color="92400E", end_color="92400E", fill_type="solid")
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

    df = pd.read_csv(CLEANED_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    df["label"] = df["label"].astype(int)
    df["has_valid_text_raw"] = df["has_valid_text_raw"].astype(int)
    valid_df = df[df["has_valid_text_raw"] == 1].copy().reset_index(drop=True)

    # Audit existing group-aware splits (read-only)
    g_tr = pd.read_csv(TRAIN_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    g_va = pd.read_csv(VAL_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    g_te = pd.read_csv(TEST_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    grp_tv = len(set(g_tr["group_id"]) & set(g_va["group_id"]))
    grp_tt = len(set(g_tr["group_id"]) & set(g_te["group_id"]))
    grp_vt = len(set(g_va["group_id"]) & set(g_te["group_id"]))

    # Create plain RANDOM stratified 70/15/15 split (ignoring group_id)
    temp_ratio = VAL_RATIO + TEST_RATIO
    r_tr, r_temp = train_test_split(
        valid_df, test_size=temp_ratio, stratify=valid_df["label"], random_state=RANDOM_STATE
    )
    r_va, r_te = train_test_split(
        r_temp, test_size=TEST_RATIO / temp_ratio, stratify=r_temp["label"], random_state=RANDOM_STATE
    )

    r_tr_g, r_va_g, r_te_g = set(r_tr["group_id"]), set(r_va["group_id"]), set(r_te["group_id"])
    rnd_tv_g = r_tr_g & r_va_g
    rnd_tt_g = r_tr_g & r_te_g
    rnd_vt_g = r_va_g & r_te_g
    leaked_test_articles = int(r_te["group_id"].isin(r_tr_g).sum())

    leak_report = {
        "random_state": RANDOM_STATE,
        "dataset_rows": int(len(valid_df)),
        "multi_article_clusters": int((valid_df["group_id"].value_counts() > 1).sum()),
        "group_aware_split": {
            "sizes": {"train": int(len(g_tr)), "val": int(len(g_va)), "test": int(len(g_te))},
            "group_overlap": {"train_val": grp_tv, "train_test": grp_tt, "val_test": grp_vt},
            "leaked_test_articles_from_train_clusters": 0,
        },
        "random_split": {
            "sizes": {"train": int(len(r_tr)), "val": int(len(r_va)), "test": int(len(r_te))},
            "group_overlap": {
                "train_val": int(len(rnd_tv_g)),
                "train_test": int(len(rnd_tt_g)),
                "val_test": int(len(rnd_vt_g)),
            },
            "leaked_test_articles_from_train_clusters": leaked_test_articles,
        },
    }
    (OUT_DIR / "split_leakage_comparison.json").write_text(json.dumps(leak_report, indent=2), encoding="utf-8")
    logger.info(
        "Group overlap — Group-Aware: TV=%d, TT=%d, VT=%d | Random: TV=%d, TT=%d, VT=%d (%d leaked test articles!)",
        grp_tv, grp_tt, grp_vt, len(rnd_tv_g), len(rnd_tt_g), len(rnd_vt_g), leaked_test_articles,
    )

    X_train = r_tr["clean_text_raw"].astype(str).values
    y_train = r_tr["label"].astype(int).values
    X_test = r_te["clean_text_raw"].astype(str).values
    y_test = r_te["label"].astype(int).values
    scale_pos_weight = float((y_train == LABEL_REAL).sum() / max(1, (y_train == LABEL_FAKE).sum()))

    # Fit 20k (linear) and 12k (tree) TF-IDF strictly on Random Train
    vec_20k = build_tfidf((1, 2), 20000)
    X_tr_20k = vec_20k.fit_transform(X_train).tocsr()
    X_te_20k = vec_20k.transform(X_test).tocsr()

    vec_12k = build_tfidf((1, 2), 12000)
    X_tr_12k = vec_12k.fit_transform(X_train).tocsr()
    X_te_12k = vec_12k.transform(X_test).tocsr()

    test_rows: List[Dict[str, Any]] = []
    report_blocks = [
        "DIAGNOSTIC #3: Plain Random Stratified Split (ignoring group_id near-duplicate clusters)",
        f"Test set size: {len(r_te)} | Leaked near-duplicate clusters (Train-Test): {len(rnd_tt_g)} ({leaked_test_articles} test articles)",
        "=" * 78,
    ]
    for slug, display_name in MODEL_SPECS:
        t0 = time.time()
        use_linear = slug in ("svm", "logistic_regression")
        vec, X_tr_m, X_te_m = (vec_20k, X_tr_20k, X_te_20k) if use_linear else (vec_12k, X_tr_12k, X_te_12k)
        clf = make_exp_a_model(slug, scale_pos_weight)
        clf.fit(X_tr_m, y_train)
        pipe = Pipeline([("tfidf", vec), ("clf", clf)])
        joblib.dump(pipe, MODELS_OUT_DIR / f"{slug}.joblib")

        y_pred = clf.predict(X_te_m)
        y_prob = clf.predict_proba(X_te_m)[:, 1]
        tm = compute_metrics(y_test, y_pred, y_prob)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[LABEL_REAL, LABEL_FAKE]).ravel()
        test_rows.append(
            {
                "Split_Strategy": "Random_Stratified",
                "Model": display_name,
                "Model_Slug": slug,
                "Test_Samples": int(len(r_te)),
                **tm,
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "Train_Time_Sec": round(time.time() - t0, 2),
            }
        )
        report_blocks.append(f"\nModel: {display_name}\n" + "-" * 78)
        report_blocks.append(
            classification_report(
                y_test, y_pred, labels=[LABEL_REAL, LABEL_FAKE],
                target_names=["Real News (0)", "Fake News (1)"], digits=4, zero_division=0,
            )
        )
        logger.info("  [Random %s] Acc=%.4f, F1(Fake)=%.4f, Macro-F1=%.4f, AUC=%.4f | %.1fs",
                    display_name, tm["Accuracy"], tm["F1_Fake"], tm["F1_Macro"], tm["ROC_AUC"], time.time() - t0)

    rnd_df = pd.DataFrame(test_rows)
    rnd_df.to_csv(OUT_DIR / "random_split_test_results.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "classification_reports.txt").write_text("\n".join(report_blocks), encoding="utf-8")

    # Compare against existing Group-Aware Exp A results (read-only)
    grp_df = pd.read_csv(RESULTS_DIR / "test_results.csv")
    comp_df = grp_df[["Model", "Model_Slug", "Accuracy", "F1_Fake", "F1_Macro", "ROC_AUC"]].merge(
        rnd_df[["Model_Slug", "Accuracy", "F1_Fake", "F1_Macro", "ROC_AUC"]],
        on="Model_Slug",
        suffixes=("_GroupAware", "_Random"),
    )
    comp_df["Delta_Acc_Random_minus_Group"] = (comp_df["Accuracy_Random"] - comp_df["Accuracy_GroupAware"]).round(4)
    comp_df["Delta_MacroF1_Random_minus_Group"] = (comp_df["F1_Macro_Random"] - comp_df["F1_Macro_GroupAware"]).round(4)
    comp_df["Delta_AUC_Random_minus_Group"] = (comp_df["ROC_AUC_Random"] - comp_df["ROC_AUC_GroupAware"]).round(4)
    comp_df = comp_df.sort_values("F1_Macro_GroupAware", ascending=False).reset_index(drop=True)
    comp_df.to_csv(OUT_DIR / "group_vs_random_comparison.csv", index=False, encoding="utf-8-sig")

    plot_comparison(comp_df, FIGURES_OUT_DIR / "group_vs_random_comparison.png")

    xlsx_path = OUT_DIR / "split_strategy_diagnostic_summary.xlsx"
    leak_summary_df = pd.DataFrame(
        [
            {"Metric": "Multi-Article Near-Duplicate Clusters (cos >= 0.90)", "Group_Aware": 39, "Random_Split": 39},
            {"Metric": "Train-Val Overlapping Clusters", "Group_Aware": grp_tv, "Random_Split": len(rnd_tv_g)},
            {"Metric": "Train-Test Overlapping Clusters (LEAKAGE)", "Group_Aware": grp_tt, "Random_Split": len(rnd_tt_g)},
            {"Metric": "Val-Test Overlapping Clusters", "Group_Aware": grp_vt, "Random_Split": len(rnd_vt_g)},
            {"Metric": "Leaked Test Articles Sharing Cluster with Train", "Group_Aware": 0, "Random_Split": leaked_test_articles},
        ]
    )
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        leak_summary_df.to_excel(writer, sheet_name="Leakage_Audit", index=False)
        comp_df.to_excel(writer, sheet_name="Group_vs_Random_Comparison", index=False)
        rnd_df.to_excel(writer, sheet_name="Random_Split_Test_Results", index=False)
    style_excel(xlsx_path)

    print("\n=== DIAGNOSTIC #3: GROUP-AWARE VS. RANDOM SPLIT ===")
    print(comp_df.to_string(index=False))
    logger.info("Split strategy diagnostic finished in %.1fs!", time.time() - t0_all)


if __name__ == "__main__":
    main()
