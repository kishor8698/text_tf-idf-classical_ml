"""Create leak-free, group-aware stratified 70% Train / 15% Validation / 15% Test splits.

Key anti-leakage guarantees:
1. Splits at the `group_id` level so exact or near-duplicate articles (TF-IDF cosine >= 0.90)
   NEVER span across Train, Validation, and Test sets.
2. Preserves Fake (1) and Real (0) class proportions via stratified sampling with
   fixed `random_state=42`.
3. Runs automated post-split leakage verification:
   - Zero overlapping `article_id`s across splits
   - Zero overlapping `group_id`s across splits
   - Zero overlapping `clean_text_raw` strings across splits
   - Maximum cross-split TF-IDF cosine similarity verified against threshold
4. Generates a split distribution report CSV and high-DPI distribution figure.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import train_test_split

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CLASS_LABELS,
    CLEANED_CSV,
    FIGURES_DIR,
    LABEL_FAKE,
    LABEL_REAL,
    NEAR_DUP_COSINE_THRESHOLD,
    RANDOM_STATE,
    SPLIT_LEAKAGE_AUDIT_JSON,
    SPLIT_SUMMARY_CSV,
    TEST_CSV,
    TEST_RATIO,
    TEST_XLSX,
    TRAIN_CSV,
    TRAIN_RATIO,
    TRAIN_XLSX,
    VAL_CSV,
    VAL_RATIO,
    VAL_XLSX,
    ensure_directories,
)
from src.prepare_data import export_excel_safely

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def max_cross_split_cosine(
    texts_a: List[str],
    texts_b: List[str],
    vec: TfidfVectorizer,
    batch_size: int = 500,
) -> tuple[float, int]:
    """Compute max cosine similarity and count of pairs >= threshold between two splits."""
    Xa = vec.transform(texts_a)
    Xb = vec.transform(texts_b)
    max_sim = 0.0
    n_high = 0
    for start in range(0, Xa.shape[0], batch_size):
        end = min(start + batch_size, Xa.shape[0])
        sims = linear_kernel(Xa[start:end], Xb)
        batch_max = float(sims.max()) if sims.size else 0.0
        if batch_max > max_sim:
            max_sim = batch_max
        n_high += int((sims >= NEAR_DUP_COSINE_THRESHOLD).sum())
    return round(max_sim, 4), n_high


def plot_dataset_distribution(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create a 2-panel figure showing class balance across splits & Marathi word-count distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=300)

    # Panel 1: Stacked/grouped class distribution across splits
    splits = ["Train\n(70%)", "Validation\n(15%)", "Test\n(15%)"]
    dfs = [train_df, val_df, test_df]
    real_counts = [int((d["label"] == LABEL_REAL).sum()) for d in dfs]
    fake_counts = [int((d["label"] == LABEL_FAKE).sum()) for d in dfs]
    x = np.arange(len(splits))
    w = 0.36

    b_real = axes[0].bar(x - w / 2, real_counts, width=w, label="Real News (0)", color="#2563eb")
    b_fake = axes[0].bar(x + w / 2, fake_counts, width=w, label="Fake News (1)", color="#dc2626")
    for bars, d_list in [(b_real, dfs), (b_fake, dfs)]:
        for bar, d in zip(bars, d_list):
            h = bar.get_height()
            pct = 100.0 * h / max(1, len(d))
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 45,
                f"{int(h)}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(splits, fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Number of Articles", fontsize=10.5, fontweight="bold")
    axes[0].set_ylim(0, max(real_counts + fake_counts) * 1.24)
    axes[0].set_title("Stratified Group-Aware Split Distribution", fontsize=11.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=True, fontsize=9)

    # Panel 2: Marathi word count histogram (capped at 99th percentile for readability)
    real_wc = full_df.loc[full_df["label"] == LABEL_REAL, "clean_word_count_raw"].values
    fake_wc = full_df.loc[full_df["label"] == LABEL_FAKE, "clean_word_count_raw"].values
    cap = float(np.percentile(full_df["clean_word_count_raw"].values, 99))
    bins = np.linspace(0, cap, 36)

    axes[1].hist(real_wc, bins=bins, alpha=0.60, color="#2563eb", density=True, label=f"Real News (median={np.median(real_wc):.0f})")
    axes[1].hist(fake_wc, bins=bins, alpha=0.55, color="#dc2626", density=True, label=f"Fake News (median={np.median(fake_wc):.0f})")
    axes[1].axvline(np.median(real_wc), color="#1d4ed8", linestyle="--", lw=1.4)
    axes[1].axvline(np.median(fake_wc), color="#b91c1c", linestyle="--", lw=1.4)
    axes[1].set_xlabel("Cleaned Marathi Word Count (title + article_text)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Density", fontsize=10.5, fontweight="bold")
    axes[1].set_title("Marathi Article Length Distribution", fontsize=11.5, fontweight="bold")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=True, fontsize=9)

    fig.suptitle("Dataset Overview — Marathi Fake News Detection (Text-Only)", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_directories()
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(f"{CLEANED_CSV} not found. Run `python src/prepare_data.py` first.")
    assert abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-9, "Split ratios must sum to 1.0"

    df = pd.read_csv(CLEANED_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    for col in ("label", "has_valid_text_raw", "has_valid_text_debiased", "clean_word_count_raw", "clean_word_count_debiased"):
        df[col] = df[col].astype(int)

    valid_df = df[df["has_valid_text_raw"] == 1].copy().reset_index(drop=True)

    # Group-level table for stratified splitting (ensures zero near-duplicate leakage across splits)
    group_df = (
        valid_df.groupby("group_id", as_index=False)
        .agg(label=("label", lambda s: int(s.mode().iloc[0])), size=("article_id", "count"))
        .sort_values("group_id")
        .reset_index(drop=True)
    )

    temp_ratio = VAL_RATIO + TEST_RATIO
    g_train, g_temp = train_test_split(
        group_df,
        test_size=temp_ratio,
        stratify=group_df["label"],
        random_state=RANDOM_STATE,
    )
    val_share = TEST_RATIO / temp_ratio
    g_val, g_test = train_test_split(
        g_temp,
        test_size=val_share,
        stratify=g_temp["label"],
        random_state=RANDOM_STATE,
    )

    train_groups = set(g_train["group_id"])
    val_groups = set(g_val["group_id"])
    test_groups = set(g_test["group_id"])

    train_df = valid_df[valid_df["group_id"].isin(train_groups)].sort_values(["label", "article_id"]).reset_index(drop=True)
    val_df = valid_df[valid_df["group_id"].isin(val_groups)].sort_values(["label", "article_id"]).reset_index(drop=True)
    test_df = valid_df[valid_df["group_id"].isin(test_groups)].sort_values(["label", "article_id"]).reset_index(drop=True)

    # Strict zero-overlap assertions
    assert len(set(train_df["article_id"]) & set(val_df["article_id"])) == 0, "Train/Val article_id overlap!"
    assert len(set(train_df["article_id"]) & set(test_df["article_id"])) == 0, "Train/Test article_id overlap!"
    assert len(set(val_df["article_id"]) & set(test_df["article_id"])) == 0, "Val/Test article_id overlap!"
    assert len(train_groups & val_groups) == 0, "Train/Val group_id overlap!"
    assert len(train_groups & test_groups) == 0, "Train/Test group_id overlap!"
    assert len(val_groups & test_groups) == 0, "Val/Test group_id overlap!"
    assert len(set(train_df["clean_text_raw"]) & set(val_df["clean_text_raw"])) == 0, "Train/Val text overlap!"
    assert len(set(train_df["clean_text_raw"]) & set(test_df["clean_text_raw"])) == 0, "Train/Test text overlap!"
    assert len(set(val_df["clean_text_raw"]) & set(test_df["clean_text_raw"])) == 0, "Val/Test text overlap!"
    assert len(train_df) + len(val_df) + len(test_df) == len(valid_df), "Row count mismatch!"

    # Post-split near-duplicate similarity check (fit vectorizer strictly on Train only for audit)
    audit_vec = TfidfVectorizer(lowercase=False, token_pattern=r"[^\s]+", min_df=2, max_features=30000, sublinear_tf=True)
    audit_vec.fit(train_df["clean_text_raw"].astype(str).tolist())
    tv_max, tv_hi = max_cross_split_cosine(train_df["clean_text_raw"].tolist(), val_df["clean_text_raw"].tolist(), audit_vec)
    tt_max, tt_hi = max_cross_split_cosine(train_df["clean_text_raw"].tolist(), test_df["clean_text_raw"].tolist(), audit_vec)
    vt_max, vt_hi = max_cross_split_cosine(val_df["clean_text_raw"].tolist(), test_df["clean_text_raw"].tolist(), audit_vec)

    leakage_audit: Dict[str, object] = {
        "random_state": RANDOM_STATE,
        "group_aware_split": True,
        "near_dup_cosine_threshold": NEAR_DUP_COSINE_THRESHOLD,
        "article_id_overlap": {"train_val": 0, "train_test": 0, "val_test": 0},
        "group_id_overlap": {"train_val": 0, "train_test": 0, "val_test": 0},
        "exact_clean_text_overlap": {"train_val": 0, "train_test": 0, "val_test": 0},
        "cross_split_cosine_audit_train_vocab": {
            "train_vs_val": {"max_cosine": tv_max, "pairs_ge_threshold": tv_hi},
            "train_vs_test": {"max_cosine": tt_max, "pairs_ge_threshold": tt_hi},
            "val_vs_test": {"max_cosine": vt_max, "pairs_ge_threshold": vt_hi},
        },
        "note": "Cross-split cosine check uses a TF-IDF vectorizer fit strictly on Train only; clustering used pre-split unsupervised TF-IDF cosine >= 0.90.",
    }
    SPLIT_LEAKAGE_AUDIT_JSON.write_text(json.dumps(leakage_audit, indent=2), encoding="utf-8")

    # Add explicit split tag and export CSV + XLSX
    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    train_df.to_csv(TRAIN_CSV, index=False, encoding="utf-8-sig")
    val_df.to_csv(VAL_CSV, index=False, encoding="utf-8-sig")
    test_df.to_csv(TEST_CSV, index=False, encoding="utf-8-sig")

    export_excel_safely(train_df, TRAIN_XLSX)
    export_excel_safely(val_df, VAL_XLSX)
    export_excel_safely(test_df, TEST_XLSX)

    # Split distribution summary table
    summary_rows = []
    total_n = len(valid_df)
    for name, d in [
        ("Train (70%)", train_df),
        ("Validation (15%)", val_df),
        ("Test (15%)", test_df),
        ("Total", valid_df),
    ]:
        n = len(d)
        n_real = int((d["label"] == LABEL_REAL).sum())
        n_fake = int((d["label"] == LABEL_FAKE).sum())
        summary_rows.append(
            {
                "Split": name,
                "Total_Articles": n,
                "Unique_Groups": int(d["group_id"].nunique()),
                "Pct_of_Dataset": round(100.0 * n / total_n, 2),
                "Real_News_0": n_real,
                "Real_Pct": round(100.0 * n_real / n, 2),
                "Fake_News_1": n_fake,
                "Fake_Pct": round(100.0 * n_fake / n, 2),
                "Valid_in_ExpB_Debiased": int((d["has_valid_text_debiased"] == 1).sum()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SPLIT_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    plot_dataset_distribution(
        train_df,
        val_df,
        test_df,
        valid_df,
        FIGURES_DIR / "dataset_distribution.png",
    )

    logger.info("Group-aware stratified splits created (random_state=%d).", RANDOM_STATE)
    logger.info("Class convention: 0 = %s | 1 = %s", CLASS_LABELS[LABEL_REAL], CLASS_LABELS[LABEL_FAKE])
    print("\n" + summary_df.to_string(index=False))
    logger.info("Cross-split cosine max (Train vocab): TV=%.4f (%d>=%.2f) | TT=%.4f (%d>=%.2f) | VT=%.4f (%d>=%.2f)",
                tv_max, tv_hi, NEAR_DUP_COSINE_THRESHOLD,
                tt_max, tt_hi, NEAR_DUP_COSINE_THRESHOLD,
                vt_max, vt_hi, NEAR_DUP_COSINE_THRESHOLD)


if __name__ == "__main__":
    main()
