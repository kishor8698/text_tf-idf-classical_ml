"""Central configuration for Marathi Fake News Detection (Text-Only Pipeline).

Class label convention (used consistently across splits, models, metrics, and plots):
    0 = Real News (REAL, negative class)
    1 = Fake News (FAKE, positive class)

All original Excel datasets inside Data/ remain strictly READ-ONLY.
All derived datasets, splits, vectorizers, models, metrics, and figures live in outputs/.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project & Data Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data"
FAKE_EXCEL_PATH = DATA_DIR / "Marathi_FakeNews_dataset" / "fake_news_master_dataset.xlsx"
REAL_EXCEL_PATH = DATA_DIR / "Marathi_RealNews_dataset" / "real_news_master_dataset.xlsx"

# Expected schema in both raw Excel files (image_path is strictly ignored)
REQUIRED_COLUMNS = [
    "article_id",
    "title",
    "article_text",
    "article_word_count",
    "image_path",
    "label",
    "source",
]

# Output directory hierarchy
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATASET_SUMMARY_DIR = OUTPUTS_DIR / "dataset_summary"
PROCESSED_DIR = OUTPUTS_DIR / "processed"
SPLITS_DIR = OUTPUTS_DIR / "splits"
VECTORIZERS_DIR = OUTPUTS_DIR / "vectorizers"
MODELS_DIR = OUTPUTS_DIR / "models"
MODELS_DEBIASED_DIR = MODELS_DIR / "debiased"
RESULTS_DIR = OUTPUTS_DIR / "results"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Key derived files
DATASET_AUDIT_JSON = DATASET_SUMMARY_DIR / "dataset_audit.json"
DATASET_AUDIT_CSV = DATASET_SUMMARY_DIR / "dataset_audit_summary.csv"
LABEL_MAPPING_LOG_CSV = DATASET_SUMMARY_DIR / "label_mapping_log.csv"
EXCLUDED_ROWS_CSV = DATASET_SUMMARY_DIR / "excluded_rows.csv"
NEAR_DUPLICATES_CSV = DATASET_SUMMARY_DIR / "near_duplicate_clusters.csv"
DATA_CLEANING_LOG_JSON = DATASET_SUMMARY_DIR / "data_cleaning_log.json"
PYTHON_ENV_JSON = DATASET_SUMMARY_DIR / "python_environment.json"

CLEANED_CSV = PROCESSED_DIR / "marathi_news_cleaned.csv"
CLEANED_XLSX = PROCESSED_DIR / "marathi_news_cleaned.xlsx"

TRAIN_CSV = SPLITS_DIR / "train.csv"
VAL_CSV = SPLITS_DIR / "val.csv"
TEST_CSV = SPLITS_DIR / "test.csv"
TRAIN_XLSX = SPLITS_DIR / "train.xlsx"
VAL_XLSX = SPLITS_DIR / "val.xlsx"
TEST_XLSX = SPLITS_DIR / "test.xlsx"
SPLIT_SUMMARY_CSV = SPLITS_DIR / "split_summary.csv"
SPLIT_LEAKAGE_AUDIT_JSON = SPLITS_DIR / "split_leakage_audit.json"

# ---------------------------------------------------------------------------
# Label Convention & Reproducibility
# ---------------------------------------------------------------------------
LABEL_REAL = 0
LABEL_FAKE = 1
CLASS_LABELS = {
    LABEL_REAL: "Real News",
    LABEL_FAKE: "Fake News",
}
CLASS_SHORT_LABELS = {
    LABEL_REAL: "REAL",
    LABEL_FAKE: "FAKE",
}

RANDOM_STATE = 42

# Stratified split proportions (must sum to 1.0)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Cross-validation folds (applied strictly inside the training split)
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# Data Cleaning & Near-Duplicate Controls
# ---------------------------------------------------------------------------
MIN_MARATHI_WORDS = 2  # Require at least 2 meaningful Marathi/Devanagari words
NEAR_DUP_COSINE_THRESHOLD = 0.90  # Group articles >= 0.90 TF-IDF cosine into same split

# ---------------------------------------------------------------------------
# Default TF-IDF Parameters (documented & logged for reproducibility)
# ---------------------------------------------------------------------------
TFIDF_CONFIG = {
    "analyzer": "word",
    "token_pattern": r"[^\s]+",
    "ngram_range": (1, 2),
    "max_features": 20000,
    "tree_max_features": 12000,
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
    "dtype": "float32",
    "note": "Devanagari-safe word TF-IDF matching the reference visual/ pipeline; character 3-5 n-grams (45k features, >10M non-zeros) caused multi-hour CPU bottlenecks in XGBoost on full-length Marathi articles.",
}

# ---------------------------------------------------------------------------
# Marathi Stopwords (reference list — NOT blindly stripped because negations
# such as "नाही" carry critical truthfulness signal in fake news detection)
# ---------------------------------------------------------------------------
MARATHI_STOPWORDS = {
    "आहे", "आहेत", "आणि", "व", "किंवा", "पण", "परंतु", "म्हणून", "कारण",
    "की", "तर", "तरी", "जसे", "तसे", "असे", "या", "त्या", "हा", "ही", "हे",
    "तो", "ती", "ते", "त्यांनी", "त्याने", "तिने", "आम्ही", "आपण", "मी", "तुम्ही",
    "माझा", "माझी", "माझे", "त्याचा", "त्याची", "त्याचे", "याचा", "याची", "याचे",
    "होता", "होती", "होते", "होतो", "असून", "असल्याचे", "असलेले", "असलेला",
    "एक", "दोन", "सर्व", "काही", "खूप", "अधिक", "कमी", "येथे", "तेथे", "कोण",
    "काय", "कसे", "कधी", "कुठे", "कोणाचे", "मधून", "मध्ये", "साठी", "कडून",
    "द्वारे", "बरोबर", "विना", "वर", "खाली", "पुढे", "मागे", "जवळ", "नंतर",
    "आधी", "पर्यंत", "पासून", "बद्दल", "सुद्धा", "देखील", "हीच", "हाच", "तेच",
}

# ---------------------------------------------------------------------------
# Source-Signature, Fact-Check Methodology & Verdict Terms (Audit + Exp B ONLY)
# Identified directly from raw dataset inspection:
#   - Fake dataset (Fact Crescendo, Vishvas News) contains debunking boilerplate
#   - Real dataset (Lokmat, Deshdoot) contains news-portal branding
# ---------------------------------------------------------------------------
MARATHI_WATERMARK_AND_BOILERPLATE_PATTERNS = [
    # Fact-check publishers & branding (concentrated in Fake dataset)
    r"फॅक्ट\s*क्रेसेंडो",
    r"क्रेसेंडो",
    r"विश्वास\s*न्यू[जझ़]?",
    r"फॅक्ट\s*चेक",
    r"फॅक्टचेक",
    r"फॅक्ट\s*चेकिंग",
    r"बूम\s*लाईव्ह",
    r"लोकमत\s*फॅक्ट",
    r"मटा\s*फॅक्ट",
    # Fact-check verification workflow & verdict terms
    r"सत्य\s*पडताळणी",
    r"तथ्य\s*पडताळणी",
    r"पडताळणी",
    r"निष्कर्ष",
    r"दावा\s*खोटा",
    r"व्हायरल\s*दावा",
    r"जाणून\s*घ्या\s*सत्य",
    r"वाचा\s*सत्य",
    r"रिव्हर्स\s*इमेज",
    r"की\s*फ्रेम",
    r"कीवर्ड\s*सर्च",
    r"गुगल\s*सर्च",
    r"आर्काईव्ह",
    r"अर्काईव्ह",
    r"खोटे",
    r"खोटं",
    r"खोटा",
    r"खोटी",
    r"खोट्या",
    r"अफवा",
    r"चुकीचे",
    r"चुकीचा",
    r"चुकीची",
    r"भ्रामक",
    r"निराधार",
    r"दिशाभूल",
    # Real news portal watermarks & branding
    r"लोकमत",
    r"देशदूत",
    r"सार्वमत",
    r"सकाळ",
    r"लोकसत्ता",
    r"पुढारी",
    r"शिल्पकार\s*विकासाचा",
    r"एबीपी\s*माझा",
    r"साम\s*टीव्ही",
    r"झी\s*२४\s*तास",
    r"बीबीसी\s*मराठी",
]

# Legacy audit patterns (raw text English + Marathi detection prior to cleaning)
RAW_AUDIT_PATTERNS = MARATHI_WATERMARK_AND_BOILERPLATE_PATTERNS + [
    r"\bfact\s*crescendo\b",
    r"\bvishvas\s*news\b",
    r"\bfact\s*check\b",
    r"\blokmat\b",
    r"\bdeshdoot\b",
    r"\bsakal\b",
    r"\bloksatta\b",
    r"\bpudhari\b",
]


def ensure_directories() -> None:
    """Create all output directories if they do not already exist."""
    for d in (
        DATASET_SUMMARY_DIR,
        PROCESSED_DIR,
        SPLITS_DIR,
        VECTORIZERS_DIR,
        MODELS_DIR,
        MODELS_DEBIASED_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
