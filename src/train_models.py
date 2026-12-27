"""Train and tune 5 traditional ML models using leak-free TF-IDF Pipelines.

Models trained:
    1. Support Vector Machine (SVM)      - Calibrated LinearSVC (sigmoid probabilities for ROC-AUC)
    2. Random Forest                     - RandomForestClassifier
    3. Decision Tree                     - DecisionTreeClassifier
    4. Logistic Regression               - LogisticRegression
    5. XGBoost                           - XGBClassifier (tree_method='hist', max_bin=64)

Feature extraction (TF-IDF):
    Devanagari-safe word-level TF-IDF (`token_pattern=r"[^\\s]+"`, preserves Marathi vowel
    signs/matras, `sublinear_tf=True`, `min_df=2`, `max_df=0.95`, `dtype=np.float32`).
    Matches the proven methodology of the reference `visual/` study while remaining fast
    and memory-efficient on full-length Marathi articles (avg ~2,065 chars/article).

Anti-leakage guarantees:
    - Uses 5-fold `StratifiedGroupKFold` on `group_id` strictly within Train ONLY
      (zero near-duplicate leakage across CV folds).
    - Inside each fold, TF-IDF is fit STRICTLY on that fold's training indices ONCE per
      variant (w11_20k, w12_20k, w12_12k) — mathematically identical to fitting inside
      GridSearchCV without redundant refits.
    - The best model is refit on the FULL Training split wrapped inside a standard
      scikit-learn `Pipeline([("tfidf", vectorizer), ("clf", estimator)])` and saved.
    - Validation split is used strictly for model comparison / selection.
    - The Test split (`outputs/splits/test.csv`) is NOT loaded or touched here.
    - Automated assertion guarantees ZERO English/ASCII letters in every fitted vocabulary.
"""

from __future__ import annotations

import itertools
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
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
    LABEL_FAKE,
    LABEL_REAL,
    MODELS_DEBIASED_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TFIDF_CONFIG,
    TRAIN_CSV,
    VAL_CSV,
    VECTORIZERS_DIR,
    ensure_directories,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)

MODEL_SPECS = [
    ("svm", "Support Vector Machine (SVM)"),
    ("random_forest", "Random Forest"),
    ("decision_tree", "Decision Tree"),
    ("logistic_regression", "Logistic Regression"),
    ("xgboost", "XGBoost"),
]


def build_tfidf(
    ngram_range: Tuple[int, int] = (1, 2),
    max_features: int | None = None,
) -> TfidfVectorizer:
    """Create a Devanagari-safe word-level TF-IDF vectorizer."""
    return TfidfVectorizer(
        lowercase=False,
        token_pattern=TFIDF_CONFIG["token_pattern"],
        ngram_range=ngram_range,
        max_features=max_features or TFIDF_CONFIG["max_features"],
        min_df=TFIDF_CONFIG["min_df"],
        max_df=TFIDF_CONFIG["max_df"],
        sublinear_tf=TFIDF_CONFIG["sublinear_tf"],
        dtype=np.float32,
    )


def verify_marathi_only_vocab(vec: TfidfVectorizer) -> int:
    """Assert ZERO English/ASCII letters exist in the fitted TF-IDF vocabulary."""
    vocab = vec.vocabulary_
    ascii_terms = [tok for tok in vocab.keys() if any(ch.isascii() and ch.isalpha() for ch in tok)]
    assert len(ascii_terms) == 0, (
        f"English/ASCII tokens leaked into TF-IDF vocabulary: {ascii_terms[:10]}"
    )
    return int(len(vocab))


def extract_top_tfidf_terms(
    lr_pipeline: Pipeline,
    svm_pipeline: Pipeline,
    top_k: int = 25,
) -> pd.DataFrame:
    """Extract top discriminative Marathi TF-IDF terms for Fake (1) vs Real (0)."""
    rows: List[Dict[str, Any]] = []

    def append_model_terms(model_name: str, vec: TfidfVectorizer, coefs: np.ndarray) -> None:
        terms = np.array(vec.get_feature_names_out())
        for idx in np.argsort(coefs)[-top_k:][::-1]:
            rows.append(
                {
                    "Model": model_name,
                    "Feature_Type": "word",
                    "Predicted_Class": "Fake News (1)",
                    "Term": str(terms[idx]),
                    "Weight": round(float(coefs[idx]), 4),
                }
            )
        for idx in np.argsort(coefs)[:top_k]:
            rows.append(
                {
                    "Model": model_name,
                    "Feature_Type": "word",
                    "Predicted_Class": "Real News (0)",
                    "Term": str(terms[idx]),
                    "Weight": round(float(coefs[idx]), 4),
                }
            )

    append_model_terms(
        "Logistic Regression",
        lr_pipeline.named_steps["tfidf"],
        lr_pipeline.named_steps["clf"].coef_[0],
    )
    svm_cal = svm_pipeline.named_steps["clf"]
    svm_coefs = np.mean([cc.estimator.coef_[0] for cc in svm_cal.calibrated_classifiers_], axis=0)
    append_model_terms(
        "Support Vector Machine (SVM)",
        svm_pipeline.named_steps["tfidf"],
        svm_coefs,
    )
    return pd.DataFrame(rows)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute binary classification metrics (positive class = 1 = Fake News)."""
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision_Fake": round(float(precision_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "Recall_Fake": round(float(recall_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "F1_Fake": round(float(f1_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "F1_Macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def make_estimator(slug: str, params: Dict[str, Any], scale_pos_weight: float) -> Any:
    """Instantiate a classifier from a slug and hyperparameter dict."""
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
            colsample_bytree=0.25,
            colsample_bylevel=0.5,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            max_bin=64,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model slug: {slug}")


def get_search_space(slug: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Return (tfidf_variants, classifier_param_dicts) for each model."""
    if slug == "svm":
        return (
            ["w11_20k", "w12_20k"],
            [{"C": c} for c in (0.25, 0.5, 1.0, 2.0)],
        )
    if slug == "logistic_regression":
        return (
            ["w11_20k", "w12_20k"],
            [{"C": c} for c in (0.5, 1.0, 2.0, 5.0)],
        )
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
    raise ValueError(f"Unknown model slug: {slug}")


def run_experiment(
    experiment_name: str,
    text_col: str,
    valid_flag_col: str,
    train_df_full: pd.DataFrame,
    val_df_full: pd.DataFrame,
    out_models_dir: Path,
    vectorizer_out_path: Path,
    results_prefix: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Precompute leak-free per-fold TF-IDF once, tune 5 models via CV, and score on Validation."""
    print(f"\n{'=' * 78}", flush=True)
    print(f"EXPERIMENT: {experiment_name} (column={text_col})", flush=True)
    print(f"{'=' * 78}", flush=True)

    train_df = train_df_full[train_df_full[valid_flag_col] == 1].copy().reset_index(drop=True)
    val_df = val_df_full[val_df_full[valid_flag_col] == 1].copy().reset_index(drop=True)

    X_train = train_df[text_col].astype(str).values
    y_train = train_df["label"].astype(int).values
    groups_train = train_df["group_id"].astype(str).values
    X_val = val_df[text_col].astype(str).values
    y_val = val_df["label"].astype(int).values

    n_real = int((y_train == LABEL_REAL).sum())
    n_fake = int((y_train == LABEL_FAKE).sum())
    scale_pos_weight = float(n_real / max(1, n_fake))
    logger.info(
        "Train=%d (Real=%d, Fake=%d, scale_pos_weight=%.3f) | Val=%d (Real=%d, Fake=%d)",
        len(train_df), n_real, n_fake, scale_pos_weight,
        len(val_df), int((y_val == LABEL_REAL).sum()), int((y_val == LABEL_FAKE).sum()),
    )
    logger.info("Test set is NOT loaded or touched anywhere during training/tuning.")

    # Fit full-train TF-IDF variants strictly on X_train ONLY
    t_vec = time.time()
    variant_specs = {
        "w11_20k": ((1, 1), TFIDF_CONFIG["max_features"]),
        "w12_20k": ((1, 2), TFIDF_CONFIG["max_features"]),
        "w12_12k": ((1, 2), TFIDF_CONFIG["tree_max_features"]),
    }
    full_train_cache: Dict[str, Tuple[TfidfVectorizer, csr_matrix]] = {}
    val_matrix_cache: Dict[str, csr_matrix] = {}
    for var_name, (ng, mf) in variant_specs.items():
        vec = build_tfidf(ngram_range=ng, max_features=mf)
        X_tr_mat = vec.fit_transform(X_train).tocsr()
        verify_marathi_only_vocab(vec)
        full_train_cache[var_name] = (vec, X_tr_mat)
        val_matrix_cache[var_name] = vec.transform(X_val).tocsr()

    standalone_vec = full_train_cache["w12_20k"][0]
    standalone_vocab = int(len(standalone_vec.vocabulary_))
    vectorizer_out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(standalone_vec, vectorizer_out_path)
    logger.info(
        "Fit & saved standalone TF-IDF vectorizer (%s) in %.1fs | vocab=%d",
        vectorizer_out_path.name, time.time() - t_vec, standalone_vocab,
    )

    # Precompute leak-free per-fold TF-IDF matrices (fit strictly on fold train indices!)
    sgkf = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_indices = list(sgkf.split(X_train, y_train, groups=groups_train))

    t_folds = time.time()
    fold_cache: Dict[str, List[Tuple[csr_matrix, np.ndarray, csr_matrix, np.ndarray]]] = {
        k: [] for k in variant_specs
    }
    for fold_i, (tr_idx, va_idx) in enumerate(fold_indices, start=1):
        tf0 = time.time()
        X_tr_txt, X_va_txt = X_train[tr_idx], X_train[va_idx]
        y_tr, y_va = y_train[tr_idx], y_train[va_idx]
        for var_name, (ng, mf) in variant_specs.items():
            vec = build_tfidf(ngram_range=ng, max_features=mf)
            X_tr_f = vec.fit_transform(X_tr_txt).tocsr()
            X_va_f = vec.transform(X_va_txt).tocsr()
            fold_cache[var_name].append((X_tr_f, y_tr, X_va_f, y_va))
        logger.info("  Fold %d/%d leak-free TF-IDF cached in %.1fs", fold_i, CV_FOLDS, time.time() - tf0)
    logger.info("All %d-fold TF-IDF caches ready in %.1fs.", CV_FOLDS, time.time() - t_folds)

    val_rows: List[Dict[str, Any]] = []
    cv_summary: Dict[str, Any] = {
        "experiment": experiment_name,
        "text_column": text_col,
        "train_size": int(len(train_df)),
        "val_size": int(len(val_df)),
        "cv_strategy": f"StratifiedGroupKFold(n_splits={CV_FOLDS}, shuffle=True, random_state={RANDOM_STATE})",
        "scoring": "f1_macro",
        "tfidf_base_config": TFIDF_CONFIG,
        "standalone_vectorizer_path": str(vectorizer_out_path),
        "standalone_vocab_size": standalone_vocab,
        "models": {},
    }
    fitted_pipelines: Dict[str, Pipeline] = {}

    for slug, display_name in MODEL_SPECS:
        t0 = time.time()
        variants, clf_grid = get_search_space(slug)
        logger.info("[%s] Tuning %d configs × %d folds...", display_name, len(variants) * len(clf_grid), CV_FOLDS)

        best_mean = -1.0
        best_std = 0.0
        best_variant = ""
        best_params: Dict[str, Any] = {}

        for var_name in variants:
            fold_mats = fold_cache[var_name]
            for params in clf_grid:
                fold_scores: List[float] = []
                for X_tr, y_tr, X_va, y_va in fold_mats:
                    clf = make_estimator(slug, params, scale_pos_weight)
                    clf.fit(X_tr, y_tr)
                    preds = clf.predict(X_va)
                    fold_scores.append(float(f1_score(y_va, preds, average="macro", zero_division=0)))
                mean_score = float(np.mean(fold_scores))
                std_score = float(np.std(fold_scores))
                if mean_score > best_mean:
                    best_mean = mean_score
                    best_std = std_score
                    best_variant = var_name
                    best_params = params

        # Refit best classifier strictly on FULL Training split only
        best_vec, X_train_best = full_train_cache[best_variant]
        best_clf = make_estimator(slug, best_params, scale_pos_weight)
        best_clf.fit(X_train_best, y_train)
        best_pipe = Pipeline([("tfidf", best_vec), ("clf", best_clf)])
        fitted_pipelines[slug] = best_pipe
        elapsed = time.time() - t0

        vocab_size = verify_marathi_only_vocab(best_vec)

        # Evaluate on cached Validation matrix (instant, avoids redundant transform)
        X_val_best = val_matrix_cache[best_variant]
        y_val_pred = best_clf.predict(X_val_best)
        y_val_prob = best_clf.predict_proba(X_val_best)[:, 1]
        val_metrics = compute_metrics(y_val, y_val_pred, y_val_prob)

        # Save complete self-contained Pipeline (TF-IDF + Classifier)
        out_models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipe, out_models_dir / f"{slug}.joblib")

        recorded_params = {
            "tfidf_variant": best_variant,
            "tfidf_ngram_range": list(variant_specs[best_variant][0]),
            "tfidf_max_features": variant_specs[best_variant][1],
            **best_params,
        }
        row = {
            "Experiment": experiment_name,
            "Model": display_name,
            "Model_Slug": slug,
            "CV_Mean_F1_Macro": round(best_mean, 4),
            "CV_Std_F1_Macro": round(best_std, 4),
            "Val_Accuracy": val_metrics["Accuracy"],
            "Val_Precision_Fake": val_metrics["Precision_Fake"],
            "Val_Recall_Fake": val_metrics["Recall_Fake"],
            "Val_F1_Fake": val_metrics["F1_Fake"],
            "Val_F1_Macro": val_metrics["F1_Macro"],
            "Val_ROC_AUC": val_metrics["ROC_AUC"],
            "TFIDF_Vocab_Size": vocab_size,
            "Train_Time_Sec": round(elapsed, 2),
            "Best_Params": json.dumps(recorded_params),
        }
        val_rows.append(row)
        cv_summary["models"][slug] = {
            "display_name": display_name,
            "best_params": recorded_params,
            "cv_mean_f1_macro": row["CV_Mean_F1_Macro"],
            "cv_std_f1_macro": row["CV_Std_F1_Macro"],
            "tfidf_vocab_size": vocab_size,
            "train_time_sec": row["Train_Time_Sec"],
            "val_metrics": val_metrics,
        }

        logger.info(
            "  Best=%s | CV F1-Macro=%.4f ± %.4f | Val Acc=%.4f, F1(Fake)=%.4f, Macro-F1=%.4f, AUC=%.4f | Vocab=%d | Time=%.1fs",
            recorded_params, row["CV_Mean_F1_Macro"], row["CV_Std_F1_Macro"],
            val_metrics["Accuracy"], val_metrics["F1_Fake"], val_metrics["F1_Macro"],
            val_metrics["ROC_AUC"], vocab_size, elapsed,
        )

    val_df_out = pd.DataFrame(val_rows).sort_values("Val_F1_Macro", ascending=False).reset_index(drop=True)
    val_df_out.to_csv(RESULTS_DIR / f"{results_prefix}validation_results.csv", index=False, encoding="utf-8-sig")

    (RESULTS_DIR / f"{results_prefix}cv_results.json").write_text(
        json.dumps(cv_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    top_terms_df = extract_top_tfidf_terms(
        fitted_pipelines["logistic_regression"],
        fitted_pipelines["svm"],
        top_k=25,
    )
    top_terms_df.to_csv(RESULTS_DIR / f"{results_prefix}top_tfidf_features.csv", index=False, encoding="utf-8-sig")

    return val_df_out, cv_summary


def main() -> None:
    ensure_directories()
    if not TRAIN_CSV.exists() or not VAL_CSV.exists():
        raise FileNotFoundError("Split CSVs missing. Run `python src/prepare_splits.py` first.")

    train_df = pd.read_csv(TRAIN_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    val_df = pd.read_csv(VAL_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    for d in (train_df, val_df):
        d["label"] = d["label"].astype(int)
        d["has_valid_text_raw"] = d["has_valid_text_raw"].astype(int)
        d["has_valid_text_debiased"] = d["has_valid_text_debiased"].astype(int)

    # Experiment A: Primary (Marathi/Devanagari-ONLY text, title + article_text)
    val_raw, _ = run_experiment(
        experiment_name="Exp_A_Marathi_Only",
        text_col="clean_text_raw",
        valid_flag_col="has_valid_text_raw",
        train_df_full=train_df,
        val_df_full=val_df,
        out_models_dir=MODELS_DIR,
        vectorizer_out_path=VECTORIZERS_DIR / "tfidf_vectorizer_exp_a.joblib",
        results_prefix="",
    )

    # Experiment B: Ablation (Marathi-ONLY + source/fact-check boilerplate & verdict scrubbed)
    val_deb, _ = run_experiment(
        experiment_name="Exp_B_Marathi_Debiased",
        text_col="clean_text_debiased",
        valid_flag_col="has_valid_text_debiased",
        train_df_full=train_df,
        val_df_full=val_df,
        out_models_dir=MODELS_DEBIASED_DIR,
        vectorizer_out_path=VECTORIZERS_DIR / "tfidf_vectorizer_exp_b.joblib",
        results_prefix="debiased_",
    )

    print("\n" + "=" * 84)
    print("VALIDATION SUMMARY — EXPERIMENT A (Marathi-Only Text)")
    print("=" * 84)
    print(val_raw[["Model", "CV_Mean_F1_Macro", "Val_Accuracy", "Val_Precision_Fake", "Val_Recall_Fake", "Val_F1_Fake", "Val_F1_Macro", "Val_ROC_AUC"]].to_string(index=False))

    print("\n" + "=" * 84)
    print("VALIDATION SUMMARY — EXPERIMENT B (Boilerplate/Verdict Scrubbed)")
    print("=" * 84)
    print(val_deb[["Model", "CV_Mean_F1_Macro", "Val_Accuracy", "Val_Precision_Fake", "Val_Recall_Fake", "Val_F1_Fake", "Val_F1_Macro", "Val_ROC_AUC"]].to_string(index=False))


if __name__ == "__main__":
    main()
