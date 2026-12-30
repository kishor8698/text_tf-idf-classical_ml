"""Diagnostic #4 — Standard Regex vs. Devanagari-Safe Tokenization (Non-Destructive).

Purpose:
    Tests whether Devanagari-safe whitespace tokenization (`token_pattern=r"[^\\s]+"`)
    provides a measurable vocabulary-integrity and classification benefit over
    scikit-learn's standard default regex tokenizer (`token_pattern=r"(?u)\\b\\w\\w+\\b"`),
    which splits Marathi words incorrectly at combining vowel signs / matras.

    Evaluates on BOTH:
        - Exp A (Full Marathi-Only Articles, N=1,177)
        - Exp C (Claim-Only Pilot, N=954 — shorter ~17-word texts where fragmentation matters most!)

    Leaves ALL existing files untouched. Writes strictly to:
        outputs/tokenization_diagnostic/
"""

from __future__ import annotations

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
from openpyxl.styles import Alignment, Font, PatternFill
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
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
    RESULTS_DIR,
    TEST_CSV,
    TRAIN_CSV,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)

OUT_DIR = OUTPUTS_DIR / "tokenization_diagnostic"
MODELS_A_DIR = OUT_DIR / "models_exp_a_std"
MODELS_C_DIR = OUT_DIR / "models_exp_c_std"
FIGURES_OUT_DIR = OUT_DIR / "figures"

STD_PATTERN = r"(?u)\b\w\w+\b"
DEVA_PATTERN = r"[^\s]+"
STD_RX = re.compile(STD_PATTERN)
MATRA_OR_VIRAMA_RE = re.compile(r"[\u0900-\u0903\u093A-\u094F\u0951-\u0957\u0962-\u0963]")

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

SAMPLE_MARATHI_WORDS = [
    "पोलिसांनी",
    "व्हायरल",
    "मुख्यमंत्री",
    "महाराष्ट्रातील",
    "पडताळणी",
    "अत्याचारातील",
    "कारवाई",
    "व्हिडिओ",
    "निवडणुकीत",
    "सरकारने",
]


def build_std_tfidf(max_features: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=False,
        token_pattern=STD_PATTERN,
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        dtype=np.float32,
    )


def make_model(slug: str, scale_pos_weight: float, mode: str) -> Any:
    if slug == "svm":
        return CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000),
            cv=3,
            method="sigmoid",
        )
    if slug == "logistic_regression":
        c_val = 5.0 if mode == "exp_a" else 2.0
        return LogisticRegression(
            C=c_val, class_weight="balanced", max_iter=2000, solver="liblinear", random_state=RANDOM_STATE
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
            max_depth=6 if mode == "exp_a" else 4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.25 if mode == "exp_a" else 0.5,
            colsample_bylevel=0.5 if mode == "exp_a" else 1.0,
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


def audit_fragmentation(texts: List[str]) -> Dict[str, Any]:
    """Compare token fragmentation rate of Standard regex vs Devanagari-safe tokenizer."""
    total_words = 0
    fragmented_words = 0
    std_tokens_total = 0
    deva_tokens_total = 0
    dropped_single_char = 0
    for s in texts:
        words = s.split()
        total_words += len(words)
        deva_tokens_total += len(words)
        for w in words:
            toks = STD_RX.findall(w)
            std_tokens_total += len(toks)
            if len(toks) == 0:
                dropped_single_char += 1
                fragmented_words += 1
            elif len(toks) > 1 or toks[0] != w:
                fragmented_words += 1

    # Also measure unique unigram vocabulary distortion
    v_std = TfidfVectorizer(lowercase=False, token_pattern=STD_PATTERN, min_df=2)
    v_deva = TfidfVectorizer(lowercase=False, token_pattern=DEVA_PATTERN, min_df=2)
    v_std.fit(texts)
    v_deva.fit(texts)

    deva_unigrams = set(v_deva.vocabulary_.keys())
    std_unigrams = set(v_std.vocabulary_.keys())
    not_real_words = [t for t in std_unigrams if t not in deva_unigrams]

    return {
        "total_marathi_words": int(total_words),
        "words_broken_or_altered_by_std_regex": int(fragmented_words),
        "pct_words_broken_or_altered": round(100.0 * fragmented_words / max(1, total_words), 2),
        "words_completely_dropped_by_std_regex": int(dropped_single_char),
        "unique_unigrams_devanagari_safe": int(len(deva_unigrams)),
        "unique_unigrams_standard_regex": int(len(std_unigrams)),
        "std_vocab_tokens_not_valid_whole_words": int(len(not_real_words)),
        "pct_std_vocab_corrupted_fragments": round(100.0 * len(not_real_words) / max(1, len(std_unigrams)), 2),
        "sample_corrupted_tokens": sorted(not_real_words)[:20],
    }


def run_benchmark(
    label: str,
    mode: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models_dir: Path,
    deva_ref_csv: Path,
) -> pd.DataFrame:
    logger.info("=== %s: Standard Regex Tokenization ===", label)
    models_dir.mkdir(parents=True, exist_ok=True)
    scale_pos_weight = float((y_train == LABEL_REAL).sum() / max(1, (y_train == LABEL_FAKE).sum()))

    max_lin = 20000 if mode == "exp_a" else 12000
    vec_lin = build_std_tfidf(max_lin)
    X_tr_lin = vec_lin.fit_transform(X_train).tocsr()
    X_te_lin = vec_lin.transform(X_test).tocsr()

    vec_tree = build_std_tfidf(12000)
    X_tr_tree = vec_tree.fit_transform(X_train).tocsr()
    X_te_tree = vec_tree.transform(X_test).tocsr()

    rows = []
    for slug, display_name in MODEL_SPECS:
        t0 = time.time()
        use_lin = slug in ("svm", "logistic_regression")
        vec, X_tr_m, X_te_m = (vec_lin, X_tr_lin, X_te_lin) if use_lin else (vec_tree, X_tr_tree, X_te_tree)
        clf = make_model(slug, scale_pos_weight, mode)
        clf.fit(X_tr_m, y_train)
        joblib.dump(Pipeline([("tfidf", vec), ("clf", clf)]), models_dir / f"{slug}.joblib")

        y_pred = clf.predict(X_te_m)
        y_prob = clf.predict_proba(X_te_m)[:, 1]
        tm = compute_metrics(y_test, y_pred, y_prob)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[LABEL_REAL, LABEL_FAKE]).ravel()
        rows.append(
            {
                "Model": display_name,
                "Model_Slug": slug,
                "Accuracy_StdRegex": tm["Accuracy"],
                "F1_Fake_StdRegex": tm["F1_Fake"],
                "F1_Macro_StdRegex": tm["F1_Macro"],
                "ROC_AUC_StdRegex": tm["ROC_AUC"],
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "Train_Time_Sec": round(time.time() - t0, 2),
            }
        )
        logger.info("  [%s] StdRegex Acc=%.4f, Macro-F1=%.4f, AUC=%.4f | %.1fs",
                    display_name, tm["Accuracy"], tm["F1_Macro"], tm["ROC_AUC"], time.time() - t0)

    std_df = pd.DataFrame(rows)
    deva_df = pd.read_csv(deva_ref_csv)
    comp = deva_df[["Model", "Model_Slug", "Accuracy", "F1_Fake", "F1_Macro", "ROC_AUC"]].merge(
        std_df[["Model_Slug", "Accuracy_StdRegex", "F1_Fake_StdRegex", "F1_Macro_StdRegex", "ROC_AUC_StdRegex"]],
        on="Model_Slug",
    )
    comp = comp.rename(
        columns={
            "Accuracy": "Accuracy_DevaSafe",
            "F1_Fake": "F1_Fake_DevaSafe",
            "F1_Macro": "F1_Macro_DevaSafe",
            "ROC_AUC": "ROC_AUC_DevaSafe",
        }
    )
    comp["Delta_Acc_Deva_minus_Std"] = (comp["Accuracy_DevaSafe"] - comp["Accuracy_StdRegex"]).round(4)
    comp["Delta_MacroF1_Deva_minus_Std"] = (comp["F1_Macro_DevaSafe"] - comp["F1_Macro_StdRegex"]).round(4)
    comp["Delta_AUC_Deva_minus_Std"] = (comp["ROC_AUC_DevaSafe"] - comp["ROC_AUC_StdRegex"]).round(4)
    return comp.sort_values("F1_Macro_DevaSafe", ascending=False).reset_index(drop=True)


def plot_comparison(comp_a: pd.DataFrame, comp_c: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)
    for ax, comp, title, ylim_low in [
        (axes[0], comp_a, "Exp A (Full Articles): Macro-F1", 0.95),
        (axes[1], comp_c, "Exp C (Claim-Only Pilot): Macro-F1", 0.55),
    ]:
        short = [MODEL_SHORT[s] for s in comp["Model_Slug"]]
        x = np.arange(len(short))
        w = 0.34
        b1 = ax.bar(x - w / 2, comp["F1_Macro_DevaSafe"], width=w, label="Devanagari-Safe ([^\\s]+)", color="#0d9488")
        b2 = ax.bar(x + w / 2, comp["F1_Macro_StdRegex"], width=w, label="Standard Regex (\\b\\w\\w+\\b)", color="#dc2626")
        for b in list(b1) + list(b2):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=15, fontsize=9.5, fontweight="bold")
        ax.set_ylim(ylim_low, 1.05 if ylim_low > 0.9 else 1.0)
        ax.set_ylabel("Macro F1-Score", fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.2, loc="lower left", frameon=True)

    fig.suptitle("Diagnostic #4 — Standard Regex vs. Devanagari-Safe Tokenization", fontsize=13.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def style_excel(path: Path) -> None:
    wb = openpyxl.load_workbook(path)
    fill = PatternFill(start_color="0F766E", end_color="0F766E", fill_type="solid")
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
    for d in (OUT_DIR, MODELS_A_DIR, MODELS_C_DIR, FIGURES_OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Concrete Marathi word-splitting examples
    ex_rows = []
    for w in SAMPLE_MARATHI_WORDS:
        std_toks = STD_RX.findall(w)
        ex_rows.append(
            {
                "Original_Marathi_Word": w,
                "Devanagari_Safe_Output": w,
                "Standard_Regex_Output": " | ".join(std_toks) if std_toks else "<DROPPED>",
                "Num_Std_Fragments": len(std_toks),
                "Is_Broken": "Yes" if (len(std_toks) != 1 or std_toks[0] != w) else "No",
            }
        )
    ex_df = pd.DataFrame(ex_rows)
    ex_df.to_csv(OUT_DIR / "tokenization_examples.csv", index=False, encoding="utf-8-sig")

    # 2. Load existing Exp A splits (read-only)
    tr_a = pd.read_csv(TRAIN_CSV, keep_default_na=False)
    te_a = pd.read_csv(TEST_CSV, keep_default_na=False)
    frag_audit_a = audit_fragmentation(tr_a["clean_text_raw"].astype(str).tolist())

    # 3. Load existing Exp C pilot dataset (read-only)
    pilot_df = pd.read_csv(OUTPUTS_DIR / "claim_only_pilot" / "claim_only_dataset.csv", keep_default_na=False)
    tr_c = pilot_df[pilot_df["split"] == "train"].reset_index(drop=True)
    te_c = pilot_df[pilot_df["split"] == "test"].reset_index(drop=True)
    frag_audit_c = audit_fragmentation(tr_c["pilot_text"].astype(str).tolist())

    audit_all = {
        "standard_pattern": STD_PATTERN,
        "devanagari_safe_pattern": DEVA_PATTERN,
        "exp_a_train_fragmentation": frag_audit_a,
        "exp_c_train_fragmentation": frag_audit_c,
    }
    (OUT_DIR / "vocab_fragmentation_audit.json").write_text(
        json.dumps(audit_all, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "Fragmentation (Exp A train): %.2f%% words broken/altered | %.2f%% std vocab corrupted!",
        frag_audit_a["pct_words_broken_or_altered"], frag_audit_a["pct_std_vocab_corrupted_fragments"],
    )
    logger.info(
        "Fragmentation (Exp C train): %.2f%% words broken/altered | %.2f%% std vocab corrupted!",
        frag_audit_c["pct_words_broken_or_altered"], frag_audit_c["pct_std_vocab_corrupted_fragments"],
    )

    # 4. Run benchmarks on BOTH Exp A and Exp C
    comp_a = run_benchmark(
        "Exp A (Full Marathi)", "exp_a",
        tr_a["clean_text_raw"].astype(str).values, tr_a["label"].astype(int).values,
        te_a["clean_text_raw"].astype(str).values, te_a["label"].astype(int).values,
        MODELS_A_DIR, RESULTS_DIR / "test_results.csv",
    )
    comp_c = run_benchmark(
        "Exp C (Claim-Only)", "exp_c",
        tr_c["pilot_text"].astype(str).values, tr_c["label"].astype(int).values,
        te_c["pilot_text"].astype(str).values, te_c["label"].astype(int).values,
        MODELS_C_DIR, OUTPUTS_DIR / "claim_only_pilot" / "test_results.csv",
    )

    comp_a.to_csv(OUT_DIR / "exp_a_standard_vs_devanagari.csv", index=False, encoding="utf-8-sig")
    comp_c.to_csv(OUT_DIR / "exp_c_standard_vs_devanagari.csv", index=False, encoding="utf-8-sig")

    plot_comparison(comp_a, comp_c, FIGURES_OUT_DIR / "tokenization_comparison.png")

    xlsx_path = OUT_DIR / "tokenization_diagnostic_summary.xlsx"
    frag_df = pd.DataFrame(
        [
            {"Dataset": "Exp A Train (Full Articles)", **{k: v for k, v in frag_audit_a.items() if k != "sample_corrupted_tokens"}},
            {"Dataset": "Exp C Train (Claim-Only Pilot)", **{k: v for k, v in frag_audit_c.items() if k != "sample_corrupted_tokens"}},
        ]
    )
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        ex_df.to_excel(writer, sheet_name="Word_Splitting_Examples", index=False)
        frag_df.to_excel(writer, sheet_name="Vocab_Fragmentation_Audit", index=False)
        comp_a.to_excel(writer, sheet_name="ExpA_DevaSafe_vs_StdRegex", index=False)
        comp_c.to_excel(writer, sheet_name="ExpC_DevaSafe_vs_StdRegex", index=False)
    style_excel(xlsx_path)

    print("\n=== MARATHI WORD SPLITTING EXAMPLES ===")
    print(ex_df.to_string(index=False))
    print("\n=== EXP A: DEVANAGARI-SAFE VS. STANDARD REGEX ===")
    print(comp_a.to_string(index=False))
    print("\n=== EXP C (CLAIM-ONLY): DEVANAGARI-SAFE VS. STANDARD REGEX ===")
    print(comp_c.to_string(index=False))
    logger.info("Tokenization diagnostic finished in %.1fs!", time.time() - t0_all)


if __name__ == "__main__":
    main()
