"""Unicode-safe Marathi-ONLY (Devanagari) text preprocessing & label mapping.

Design principles for Marathi Fake News Detection:
1. Applies Unicode NFC normalization so decomposed Devanagari sequences unify.
2. Strips URLs, email addresses, @handles, HTML tags, and control/zero-width chars.
3. Retains strictly Marathi/Devanagari script characters (U+0900..U+0963, U+0970..U+097F)
   and whitespace — removing ALL English/Latin text, ASCII & Devanagari digits,
   dandas (। ॥), punctuation, and symbols.
4. Preserves meaningful Marathi words (including negation words such as "नाही") and
   keeps combining vowel signs / matras attached via whitespace tokenization
   (unlike regex `\\b\\w+\\b`, which wrongly fragments Marathi words at matras).
5. Maps raw dataset labels transparently after auditing both Excel files:
   - Real dataset: "Real" -> 0
   - Fake dataset: False/Misleading/Altered/Mixture/Missing Context/Partly False/
     False Headline/Satire (incl. bilingual & Excel-boolean variants) -> 1
   - Ambiguous/verified-true rows in Fake file ("True", "True (सत्य)", "Explainer",
     "Insight") -> excluded with full audit logging so label noise is avoided.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Tuple

from src.config import (
    LABEL_FAKE,
    LABEL_REAL,
    MARATHI_STOPWORDS,
    MARATHI_WATERMARK_AND_BOILERPLATE_PATTERNS,
)

# Compiled regex patterns
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
HANDLE_RE = re.compile(r"@\w+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\ufeff]")
# Keep strictly Devanagari letters/marks (exclude dandas U+0964-0965 & Devanagari digits U+0966-096F)
NON_DEVANAGARI_RE = re.compile(r"[^\u0900-\u0963\u0970-\u097F\s]")
MULTI_SPACE_RE = re.compile(r"\s+")
# Real Devanagari letter (independent vowel or consonant, not an isolated matra/mark)
DEVANAGARI_LETTER_RE = re.compile(r"[\u0904-\u0939\u0958-\u0961\u0972-\u097F]")
DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
ALPHA_OR_DEVA_RE = re.compile(r"[\u0900-\u097Fa-zA-Z]")
ASCII_LETTER_RE = re.compile(r"[a-zA-Z]")

COMPILED_MARATHI_BOILERPLATE: List[Tuple[str, re.Pattern[str]]] = [
    (pat, re.compile(pat, flags=re.IGNORECASE))
    for pat in MARATHI_WATERMARK_AND_BOILERPLATE_PATTERNS
]

# Explicit exclusion tokens inside fake_news_master_dataset.xlsx (non-fake / verified-true verdicts)
EXCLUDE_LABEL_SUBSTRINGS = (
    "true",
    "explainer",
    "insight",
)

# Explicit accepted Fake-class label keywords (lower-cased normalized matching)
FAKE_LABEL_SUBSTRINGS = (
    "false",
    "misleading",
    "altered",
    "mixture",
    "missing context",
    "missing-context",
    "partly false",
    "satire",
    "असत्य",
    "चुकीचे",
    "अर्धसत्य",
    "संमिश्र",
)


def sanitize_for_excel(value: object) -> object:
    """Strip illegal XML/Excel control characters so openpyxl export never fails."""
    if not isinstance(value, str):
        return value
    return CTRL_RE.sub(" ", value)


def normalize_unicode(text: str) -> str:
    """Normalize text to NFC and remove invisible/control characters."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = CTRL_RE.sub(" ", text)
    return text


def detect_boilerplate_hits(text: str) -> List[str]:
    """Return unique Marathi source/fact-check boilerplate terms present in text."""
    if not text:
        return []
    norm = normalize_unicode(text)
    hits: List[str] = []
    seen = set()
    for _, regex in COMPILED_MARATHI_BOILERPLATE:
        for m in regex.finditer(norm):
            tok = m.group(0).strip()
            if tok and tok not in seen:
                seen.add(tok)
                hits.append(tok)
    return hits


def strip_boilerplate_terms(text: str) -> str:
    """Remove known fact-check publisher names, workflow & verdict terms (Exp B)."""
    out = text
    for _, regex in COMPILED_MARATHI_BOILERPLATE:
        out = regex.sub(" ", out)
    return out


def is_meaningful_marathi_token(token: str, remove_stopwords: bool = False) -> bool:
    """Keep tokens containing at least one real Devanagari letter (no ASCII letters)."""
    if not token:
        return False
    if ASCII_LETTER_RE.search(token):
        return False
    if not DEVANAGARI_LETTER_RE.search(token):
        return False
    if remove_stopwords and token in MARATHI_STOPWORDS:
        return False
    return True


def clean_marathi_text(
    raw_text: str,
    strip_watermarks: bool = False,
    remove_stopwords: bool = False,
) -> str:
    """Extract and clean strictly Marathi/Devanagari-ONLY text.

    Removes ALL English/Latin letters, URLs, emails, @mentions, HTML tags,
    digits (ASCII 0-9 & Devanagari ०-९), dandas, punctuation, and invisible symbols.
    """
    if not raw_text or not isinstance(raw_text, str):
        return ""

    text = normalize_unicode(raw_text)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = HANDLE_RE.sub(" ", text)

    # Retain strictly Devanagari script characters and spaces
    text = NON_DEVANAGARI_RE.sub(" ", text)

    if strip_watermarks:
        text = strip_boilerplate_terms(text)

    text = MULTI_SPACE_RE.sub(" ", text).strip()
    if not text:
        return ""

    tokens = [
        tok
        for tok in text.split(" ")
        if is_meaningful_marathi_token(tok, remove_stopwords=remove_stopwords)
    ]
    return " ".join(tokens)


def devanagari_char_ratio(text: str) -> float:
    """Return fraction of alphabetic/Devanagari characters that are Devanagari."""
    if not text:
        return 0.0
    total = len(ALPHA_OR_DEVA_RE.findall(text))
    if total == 0:
        return 0.0
    deva = len(DEVANAGARI_CHAR_RE.findall(text))
    return round(deva / total, 4)


def map_raw_label(raw_label: object, source_dataset: str) -> Tuple[Optional[int], str]:
    """Map an inspected raw Excel label value to binary label (0=Real, 1=Fake) or None (exclude).

    Args:
        raw_label: Raw cell value from Excel (handles Python bool False parsed by Excel).
        source_dataset: Either "fake_dataset" or "real_dataset".

    Returns:
        (mapped_label_or_None, reason_string)
    """
    if source_dataset == "real_dataset":
        norm = MULTI_SPACE_RE.sub(" ", str(raw_label).strip().lower())
        if norm == "real":
            return LABEL_REAL, "verified_real_label"
        return None, f"unexpected_real_dataset_label:{repr(raw_label)}"

    # Fake dataset: Excel converts literal 'FALSE' to Python bool False
    if isinstance(raw_label, bool):
        if raw_label is False:
            return LABEL_FAKE, "excel_boolean_false_mapped_to_fake"
        return None, "excel_boolean_true_excluded_ambiguous"

    if raw_label is None or (isinstance(raw_label, float) and raw_label != raw_label):
        return None, "missing_label_excluded"

    norm = MULTI_SPACE_RE.sub(" ", normalize_unicode(str(raw_label)).strip().lower())

    for excl in EXCLUDE_LABEL_SUBSTRINGS:
        if excl in norm:
            return None, f"excluded_non_fake_verdict:{norm}"

    for accept in FAKE_LABEL_SUBSTRINGS:
        if accept in norm:
            return LABEL_FAKE, f"mapped_fake_verdict:{norm}"

    return None, f"unrecognized_label_excluded:{repr(raw_label)}"
