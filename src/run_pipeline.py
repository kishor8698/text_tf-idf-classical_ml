"""End-to-end runner for the Marathi Fake News Detection (Text-Only) pipeline."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import evaluate_models, prepare_data, prepare_splits, train_models

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    t_all = time.time()
    steps = [
        ("1. Data Audit, Cleaning, Label Mapping & Near-Duplicate Clustering", prepare_data.main),
        ("2. Group-Aware Stratified 70/15/15 Splits & Leakage Verification", prepare_splits.main),
        ("3. Leak-Free TF-IDF Pipelines & 5-Fold StratifiedGroupKFold Training", train_models.main),
        ("4. Untouched Test Evaluation, Figures & Research Excel Workbook", evaluate_models.main),
    ]
    for title, fn in steps:
        print("\n" + "#" * 84)
        print(f"# {title}")
        print("#" * 84)
        t0 = time.time()
        fn()
        logger.info("Completed '%s' in %.1fs", title, time.time() - t0)

    logger.info("Full pipeline completed successfully in %.1fs.", time.time() - t_all)


if __name__ == "__main__":
    main()
