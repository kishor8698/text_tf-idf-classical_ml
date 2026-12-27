"""Audit, consolidate, clean, deduplicate, and cluster near-duplicate articles.

Reads the two original READ-ONLY Excel master files:
    - Data/Marathi_FakeNews_dataset/fake_news_master_dataset.xlsx
    - Data/Marathi_RealNews_dataset/real_news_master_dataset.xlsx

Strictly uses only `title` and `article_text` for text feature extraction.
Completely ignores `image_path`. Never modifies the original Excel files.

Outputs:
    - outputs/processed/marathi_news_cleaned.csv & .xlsx
    - outputs/dataset_summary/dataset_audit.json & .csv
    - outputs/dataset_summary/label_mapping_log.csv
    - outputs/dataset_summary/excluded_rows.csv
    - outputs/dataset_summary/near_duplicate_clusters.csv
    - outputs/dataset_summary/data_cleaning_log.json
    - outputs/dataset_summary/python_environment.json
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import platform
import re
import sys
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CLEANED_CSV,
    CLEANED_XLSX,
    DATA_CLEANING_LOG_JSON,
    DATASET_AUDIT_CSV,
    DATASET_AUDIT_JSON,
    EXCLUDED_ROWS_CSV,
    FAKE_EXCEL_PATH,
    LABEL_FAKE,
    LABEL_MAPPING_LOG_CSV,
    LABEL_REAL,
    MIN_MARATHI_WORDS,
    NEAR_DUP_COSINE_THRESHOLD,
    NEAR_DUPLICATES_CSV,
    PYTHON_ENV_JSON,
    RAW_AUDIT_PATTERNS,
    REAL_EXCEL_PATH,
    REQUIRED_COLUMNS,
    ensure_directories,
)
from src.text_preprocessing import (
    clean_marathi_text,
    detect_boilerplate_hits,
    devanagari_char_ratio,
    map_raw_label,
    sanitize_for_excel,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ASCII_LETTER_RE = re.compile(r"[a-zA-Z]")


class UnionFind:
    """Disjoint-set structure for clustering near-duplicate articles."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def safe_domain(url: object) -> str:
    try:
        return urlparse(str(url)).netloc.lower() or "missing"
    except Exception:
        return "invalid"


def is_text_like(series: pd.Series) -> bool:
    return pd.api.types.is_string_dtype(series) or series.dtype == object


def export_excel_safely(df: pd.DataFrame, path: Path) -> None:
    """Export DataFrame to Excel safely (strip illegal XML chars & cap cell length)."""
    safe_df = df.copy()
    for col in safe_df.columns:
        if is_text_like(safe_df[col]):
            safe_df[col] = safe_df[col].map(sanitize_for_excel)
            if col in {"raw_combined_text", "clean_text_raw", "clean_text_debiased", "title", "article_text"}:
                safe_df[col] = safe_df[col].astype(str).str.slice(0, 32000)
    safe_df.to_excel(path, index=False, engine="openpyxl")


def record_environment() -> Dict[str, Any]:
    """Capture Python and core library versions for strict reproducibility."""
    packages = [
        "numpy", "pandas", "scipy", "scikit-learn", "xgboost",
        "matplotlib", "seaborn", "openpyxl", "joblib", "tqdm",
    ]
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    env_info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": versions,
    }
    PYTHON_ENV_JSON.write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    return env_info


def audit_raw_df(df: pd.DataFrame, name: str, path: Path) -> Dict[str, Any]:
    """Build structured raw dataset audit before any modification."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{name} missing required columns: {missing_cols}")

    combined = (df["title"].fillna("").astype(str) + " " + df["article_text"].fillna("").astype(str)).str.strip()
    boilerplate_counts: Dict[str, int] = {}
    for pat in RAW_AUDIT_PATTERNS:
        rx = re.compile(pat, flags=re.IGNORECASE)
        cnt = int(combined.map(lambda s: bool(rx.search(s))).sum())
        if cnt > 0:
            boilerplate_counts[pat] = cnt

    return {
        "dataset": name,
        "file_path": str(path),
        "raw_rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "unique_article_ids": int(df["article_id"].nunique(dropna=False)),
        "rows_with_ascii_letters": int(combined.map(lambda s: bool(ASCII_LETTER_RE.search(s))).sum()),
        "source_domains": df["source"].map(safe_domain).value_counts().to_dict(),
        "raw_label_counts": {repr(k): int(v) for k, v in df["label"].value_counts(dropna=False).items()},
        "boilerplate_hits": boilerplate_counts,
    }


def assign_near_duplicate_groups(df: pd.DataFrame, threshold: float) -> tuple[pd.Series, pd.DataFrame]:
    """Cluster near-duplicate articles via cosine similarity over Devanagari TF-IDF.

    NOTE: This step ONLY groups identical/near-duplicate articles together so they
    cannot leak across Train/Val/Test splits. No labels or target statistics are used.
    """
    texts = df["clean_text_raw"].astype(str).tolist()
    ids = df["article_id"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()
    n = len(texts)

    vec = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"[^\s]+",
        min_df=2,
        max_features=30000,
        sublinear_tf=True,
    )
    X = vec.fit_transform(texts)
    uf = UnionFind(n)
    pair_rows: List[Dict[str, Any]] = []
    batch_size = 500

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = linear_kernel(X[start:end], X)
        r_offs, cols = np.where(sims >= threshold)
        for r_off, c in zip(r_offs, cols):
            r = start + int(r_off)
            c = int(c)
            if c <= r:
                continue
            sim = float(sims[r_off, c])
            uf.union(r, c)
            pair_rows.append(
                {
                    "article_id_a": ids[r],
                    "label_a": labels[r],
                    "article_id_b": ids[c],
                    "label_b": labels[c],
                    "cosine_similarity": round(sim, 4),
                    "same_class": int(labels[r] == labels[c]),
                }
            )

    roots = [uf.find(i) for i in range(n)]
    root_to_gid: Dict[int, str] = {}
    group_ids: List[str] = []
    for root in roots:
        if root not in root_to_gid:
            root_to_gid[root] = f"GRP_{len(root_to_gid):05d}"
        group_ids.append(root_to_gid[root])

    pairs_df = pd.DataFrame(pair_rows)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values("cosine_similarity", ascending=False).reset_index(drop=True)
    return pd.Series(group_ids, index=df.index, name="group_id"), pairs_df


def main() -> None:
    ensure_directories()
    env_info = record_environment()
    logger.info("Python %s | scikit-learn %s | xgboost %s", sys.version.split()[0],
                env_info["packages"]["scikit-learn"], env_info["packages"]["xgboost"])

    if not FAKE_EXCEL_PATH.exists():
        raise FileNotFoundError(f"Fake dataset not found: {FAKE_EXCEL_PATH}")
    if not REAL_EXCEL_PATH.exists():
        raise FileNotFoundError(f"Real dataset not found: {REAL_EXCEL_PATH}")

    logger.info("Loading raw Excel files (read-only)...")
    fake_raw = pd.read_excel(FAKE_EXCEL_PATH, engine="openpyxl")
    real_raw = pd.read_excel(REAL_EXCEL_PATH, engine="openpyxl")

    fake_audit = audit_raw_df(fake_raw, "Marathi_FakeNews_Master", FAKE_EXCEL_PATH)
    real_audit = audit_raw_df(real_raw, "Marathi_RealNews_Master", REAL_EXCEL_PATH)

    # Tag source dataset before consolidation
    fake_df = fake_raw.copy()
    fake_df["source_dataset"] = "fake_dataset"
    real_df = real_raw.copy()
    real_df["source_dataset"] = "real_dataset"

    # Combine strictly ignoring `image_path` (text-only experiment)
    combined = pd.concat([fake_df, real_df], ignore_index=True)
    raw_total = len(combined)
    logger.info("Combined raw rows: %d (Fake=%d, Real=%d)", raw_total, len(fake_df), len(real_df))

    # Drop image_path immediately to enforce text-only experimental boundary
    combined_no_img = combined.drop(columns=["image_path"]).copy()
    combined_no_img["article_id"] = combined_no_img["article_id"].astype(str).str.strip()
    combined_no_img["source_domain"] = combined_no_img["source"].map(safe_domain)
    combined_no_img["title_clean_flag"] = combined_no_img["title"].fillna("").astype(str).str.strip().ne("")
    combined_no_img["body_missing_flag"] = combined_no_img["article_text"].isna() | combined_no_img["article_text"].fillna("").astype(str).str.strip().eq("")

    # Step 1: Transparent label inspection & mapping
    mapped_labels = []
    map_reasons = []
    label_log_rows: Dict[tuple[str, str], Dict[str, Any]] = {}

    for raw_lbl, src_ds in zip(combined_no_img["label"], combined_no_img["source_dataset"]):
        mapped, reason = map_raw_label(raw_lbl, src_ds)
        mapped_labels.append(mapped)
        map_reasons.append(reason)
        key = (src_ds, repr(raw_lbl))
        if key not in label_log_rows:
            label_log_rows[key] = {
                "source_dataset": src_ds,
                "raw_label_repr": repr(raw_lbl),
                "raw_python_type": type(raw_lbl).__name__,
                "mapped_label": "EXCLUDE" if mapped is None else int(mapped),
                "action": "exclude" if mapped is None else "keep",
                "reason": reason,
                "count": 0,
            }
        label_log_rows[key]["count"] += 1

    combined_no_img["mapped_label"] = mapped_labels
    combined_no_img["label_map_reason"] = map_reasons
    label_log_df = pd.DataFrame(list(label_log_rows.values())).sort_values(
        ["source_dataset", "action", "count"], ascending=[True, True, False]
    ).reset_index(drop=True)
    label_log_df.to_csv(LABEL_MAPPING_LOG_CSV, index=False, encoding="utf-8-sig")

    excluded_records: List[Dict[str, Any]] = []
    excl_label_mask = combined_no_img["mapped_label"].isna()
    for _, r in combined_no_img[excl_label_mask].iterrows():
        excluded_records.append(
            {
                "article_id": r["article_id"],
                "source_dataset": r["source_dataset"],
                "raw_label": repr(r["label"]),
                "title_preview": str(r["title"])[:120],
                "exclusion_reason": r["label_map_reason"],
            }
        )
    df = combined_no_img[~excl_label_mask].copy().reset_index(drop=True)
    df["label"] = df["mapped_label"].astype(int)
    n_after_label_filter = len(df)
    logger.info("After label mapping/exclusion: %d kept, %d excluded (ambiguous/verified-true verdicts)",
                n_after_label_filter, int(excl_label_mask.sum()))

    # Step 2: Combine `title` and `article_text` ONLY and apply Marathi-only cleaning
    title_str = df["title"].fillna("").astype(str).str.strip()
    body_str = df["article_text"].fillna("").astype(str).str.strip()
    df["raw_combined_text"] = np.where(body_str != "", title_str + " " + body_str, title_str)
    df["raw_title_only"] = title_str
    df["clean_text_raw"] = df["raw_combined_text"].map(lambda s: clean_marathi_text(s, strip_watermarks=False))
    df["clean_text_debiased"] = df["raw_combined_text"].map(lambda s: clean_marathi_text(s, strip_watermarks=True))
    df["clean_word_count_raw"] = df["clean_text_raw"].map(lambda s: len(s.split()) if s else 0)
    df["clean_word_count_debiased"] = df["clean_text_debiased"].map(lambda s: len(s.split()) if s else 0)
    df["devanagari_ratio_raw"] = df["clean_text_raw"].map(devanagari_char_ratio)
    df["devanagari_ratio_debiased"] = df["clean_text_debiased"].map(devanagari_char_ratio)
    df["boilerplate_hits"] = df["clean_text_raw"].map(lambda s: " | ".join(detect_boilerplate_hits(s)))
    df["has_boilerplate"] = df["boilerplate_hits"].ne("").astype(int)

    # Strict verification: ZERO English/ASCII letters in cleaned Marathi text
    ascii_leak_raw = int(df["clean_text_raw"].map(lambda s: bool(ASCII_LETTER_RE.search(s))).sum())
    ascii_leak_deb = int(df["clean_text_debiased"].map(lambda s: bool(ASCII_LETTER_RE.search(s))).sum())
    assert ascii_leak_raw == 0, f"Found {ascii_leak_raw} rows with ASCII letters in clean_text_raw!"
    assert ascii_leak_deb == 0, f"Found {ascii_leak_deb} rows with ASCII letters in clean_text_debiased!"

    # Step 3: Filter rows with fewer than MIN_MARATHI_WORDS meaningful Marathi words
    short_mask = df["clean_word_count_raw"] < MIN_MARATHI_WORDS
    for _, r in df[short_mask].iterrows():
        excluded_records.append(
            {
                "article_id": r["article_id"],
                "source_dataset": r["source_dataset"],
                "raw_label": repr(r["label"]),
                "title_preview": str(r["title"])[:120],
                "exclusion_reason": f"insufficient_marathi_words({r['clean_word_count_raw']}<{MIN_MARATHI_WORDS})",
            }
        )
    df = df[~short_mask].copy().reset_index(drop=True)
    n_after_short_filter = len(df)

    # Step 4: Remove exact duplicates on cleaned Marathi text (keep longest original text deterministically)
    df = df.sort_values(["clean_word_count_raw", "article_id"], ascending=[False, True]).reset_index(drop=True)
    dup_mask = df["clean_text_raw"].duplicated(keep="first")
    for _, r in df[dup_mask].iterrows():
        excluded_records.append(
            {
                "article_id": r["article_id"],
                "source_dataset": r["source_dataset"],
                "raw_label": repr(r["label"]),
                "title_preview": str(r["title"])[:120],
                "exclusion_reason": "exact_duplicate_cleaned_marathi_text",
            }
        )
    df = df[~dup_mask].copy().reset_index(drop=True)
    df = df.sort_values(["label", "article_id"]).reset_index(drop=True)
    n_after_dedup = len(df)

    # Flag validity for Experiment B (debiased ablation)
    df["has_valid_text_raw"] = (df["clean_word_count_raw"] >= MIN_MARATHI_WORDS).astype(int)
    df["has_valid_text_debiased"] = (df["clean_word_count_debiased"] >= MIN_MARATHI_WORDS).astype(int)
    df["label_name"] = df["label"].map({LABEL_REAL: "Real News", LABEL_FAKE: "Fake News"})

    # Step 5: Cluster near-duplicate articles (cosine >= NEAR_DUP_COSINE_THRESHOLD)
    logger.info("Computing near-duplicate clusters (TF-IDF cosine >= %.2f)...", NEAR_DUP_COSINE_THRESHOLD)
    group_series, near_dup_pairs = assign_near_duplicate_groups(df, NEAR_DUP_COSINE_THRESHOLD)
    df["group_id"] = group_series
    n_groups = int(df["group_id"].nunique())
    n_multi_groups = int((df["group_id"].value_counts() > 1).sum())
    near_dup_pairs.to_csv(NEAR_DUPLICATES_CSV, index=False, encoding="utf-8-sig")

    # Save excluded rows log
    excl_df = pd.DataFrame(excluded_records)
    excl_df.to_csv(EXCLUDED_ROWS_CSV, index=False, encoding="utf-8-sig")

    # Select clean, well-documented column order for consolidated dataset
    out_cols = [
        "article_id",
        "group_id",
        "label",
        "label_name",
        "source_dataset",
        "source_domain",
        "label_map_reason",
        "raw_title_only",
        "body_missing_flag",
        "clean_text_raw",
        "clean_text_debiased",
        "clean_word_count_raw",
        "clean_word_count_debiased",
        "devanagari_ratio_raw",
        "devanagari_ratio_debiased",
        "has_boilerplate",
        "boilerplate_hits",
        "has_valid_text_raw",
        "has_valid_text_debiased",
    ]
    cleaned_df = df[out_cols].copy()
    cleaned_df.to_csv(CLEANED_CSV, index=False, encoding="utf-8-sig")
    export_excel_safely(cleaned_df, CLEANED_XLSX)

    # Save dataset audit summary CSV & JSON
    n_real = int((cleaned_df["label"] == LABEL_REAL).sum())
    n_fake = int((cleaned_df["label"] == LABEL_FAKE).sum())
    n_real_bp = int(((cleaned_df["label"] == LABEL_REAL) & (cleaned_df["has_boilerplate"] == 1)).sum())
    n_fake_bp = int(((cleaned_df["label"] == LABEL_FAKE) & (cleaned_df["has_boilerplate"] == 1)).sum())

    audit_summary_rows = [
        {"Metric": "Raw Fake News Records", "Value": int(len(fake_raw))},
        {"Metric": "Raw Real News Records", "Value": int(len(real_raw))},
        {"Metric": "Raw Combined Records", "Value": int(raw_total)},
        {"Metric": "Excluded: Ambiguous / Verified-True Labels in Fake File", "Value": int(excl_label_mask.sum())},
        {"Metric": f"Excluded: Fewer than {MIN_MARATHI_WORDS} Marathi Words", "Value": int(short_mask.sum())},
        {"Metric": "Excluded: Exact Duplicate Cleaned Marathi Texts", "Value": int(dup_mask.sum())},
        {"Metric": "Final Consolidated Cleaned Records (Exp A)", "Value": int(n_after_dedup)},
        {"Metric": "Final Real News (label=0)", "Value": n_real},
        {"Metric": "Final Fake News (label=1)", "Value": n_fake},
        {"Metric": "Final Valid Debiased Records (Exp B)", "Value": int(cleaned_df["has_valid_text_debiased"].sum())},
        {"Metric": "Rows with Missing Body (Title Retained)", "Value": int(cleaned_df["body_missing_flag"].sum())},
        {"Metric": "ASCII Letters Remaining in Cleaned Text", "Value": 0},
        {"Metric": f"Near-Duplicate Pairs (Cosine >= {NEAR_DUP_COSINE_THRESHOLD})", "Value": int(len(near_dup_pairs))},
        {"Metric": "Cross-Class Near-Duplicate Pairs", "Value": int((near_dup_pairs["same_class"] == 0).sum()) if not near_dup_pairs.empty else 0},
        {"Metric": "Multi-Article Near-Duplicate Clusters", "Value": n_multi_groups},
        {"Metric": "Total Unique Split Groups", "Value": n_groups},
        {"Metric": "Boilerplate/Watermark Hit Rate — Real (%)", "Value": round(100.0 * n_real_bp / max(1, n_real), 2)},
        {"Metric": "Boilerplate/Watermark Hit Rate — Fake (%)", "Value": round(100.0 * n_fake_bp / max(1, n_fake), 2)},
        {"Metric": "Median Marathi Words — Real (Exp A)", "Value": float(cleaned_df.loc[cleaned_df["label"] == LABEL_REAL, "clean_word_count_raw"].median())},
        {"Metric": "Median Marathi Words — Fake (Exp A)", "Value": float(cleaned_df.loc[cleaned_df["label"] == LABEL_FAKE, "clean_word_count_raw"].median())},
        {"Metric": "Median Marathi Words — Real (Exp B)", "Value": float(cleaned_df.loc[cleaned_df["label"] == LABEL_REAL, "clean_word_count_debiased"].median())},
        {"Metric": "Median Marathi Words — Fake (Exp B)", "Value": float(cleaned_df.loc[cleaned_df["label"] == LABEL_FAKE, "clean_word_count_debiased"].median())},
    ]
    pd.DataFrame(audit_summary_rows).to_csv(DATASET_AUDIT_CSV, index=False, encoding="utf-8-sig")

    full_audit = {
        "fake_raw_audit": fake_audit,
        "real_raw_audit": real_audit,
        "cleaning_pipeline": {
            "text_columns_used": ["title", "article_text"],
            "ignored_columns": ["image_path"],
            "raw_combined_rows": int(raw_total),
            "after_label_mapping": int(n_after_label_filter),
            "excluded_label_rows": int(excl_label_mask.sum()),
            "after_min_marathi_words_filter": int(n_after_short_filter),
            "excluded_short_rows": int(short_mask.sum()),
            "after_exact_deduplication": int(n_after_dedup),
            "excluded_exact_duplicates": int(dup_mask.sum()),
            "min_marathi_words": MIN_MARATHI_WORDS,
            "ascii_letters_remaining_raw": ascii_leak_raw,
            "ascii_letters_remaining_debiased": ascii_leak_deb,
            "near_duplicate_cosine_threshold": NEAR_DUP_COSINE_THRESHOLD,
            "near_duplicate_pairs": int(len(near_dup_pairs)),
            "multi_article_clusters": n_multi_groups,
            "total_groups": n_groups,
            "final_real_0": n_real,
            "final_fake_1": n_fake,
            "real_boilerplate_hit_pct": round(100.0 * n_real_bp / max(1, n_real), 2),
            "fake_boilerplate_hit_pct": round(100.0 * n_fake_bp / max(1, n_fake), 2),
        },
    }
    DATASET_AUDIT_JSON.write_text(json.dumps(full_audit, ensure_ascii=False, indent=2), encoding="utf-8")
    DATA_CLEANING_LOG_JSON.write_text(json.dumps(full_audit["cleaning_pipeline"], ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("Data preparation complete!")
    logger.info("  Final cleaned dataset : %d rows (Real=%d [%.2f%%], Fake=%d [%.2f%%])",
                n_after_dedup, n_real, 100.0 * n_real / n_after_dedup, n_fake, 100.0 * n_fake / n_after_dedup)
    logger.info("  Near-duplicate pairs  : %d across %d multi-article clusters", len(near_dup_pairs), n_multi_groups)
    logger.info("  Boilerplate hit rate  : Real=%.2f%% | Fake=%.2f%%",
                100.0 * n_real_bp / max(1, n_real), 100.0 * n_fake_bp / max(1, n_fake))
    logger.info("  Saved consolidated    : %s & %s", CLEANED_CSV.name, CLEANED_XLSX.name)


if __name__ == "__main__":
    main()
