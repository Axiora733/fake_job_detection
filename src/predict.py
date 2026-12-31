"""
Phase 4: Input validation, prediction, verdict logic, and safe text highlighting.

Privacy & Security (SRS NFR-02, NFR-03):
- This module NEVER stores, writes, or logs user-pasted job text.
- highlight_text_html() escapes ALL user text with html.escape() before adding
  any <mark> tags, preventing XSS if a posting contains HTML or <script> tags.
"""

from html import escape
import math
from pathlib import Path
import sys


# Allow importing sibling modules whether run as script or package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import clean_text
from src.rules import SEVERITY_SERIOUS, find_red_flags, has_serious_flag


# Validation and verdict thresholds (SRS FR-18 to FR-21, Section 12.2).
MIN_WORD_COUNT = 30
MAX_CHAR_COUNT = 50_000
FAKE_THRESHOLD = 0.65
GENUINE_THRESHOLD = 0.35

# Verdict labels used across prediction logic, UI, and tests.
VERDICT_FAKE = "Likely Fake"
VERDICT_GENUINE = "Likely Genuine"
VERDICT_VERIFY = "Needs Verification"

# User-friendly error messages (SRS Section 3.6.7).
MSG_EMPTY = "Please paste a job posting first."
MSG_TOO_SHORT = "This is too short to analyse. Please paste the full posting."
MSG_TOO_LONG = (
    f"This posting is too long to analyse safely. Please limit input to {MAX_CHAR_COUNT:,} characters."
)
MSG_MODEL_MISSING = "The model is not ready. Run the training script first."
MSG_UNEXPECTED = "Something went wrong. Please try again."

# Default paths for saved Phase 2 artifacts.
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.joblib"


def count_words(text: str) -> int:
    """Count whitespace-separated words in a string."""
    if not text or not isinstance(text, str):
        return 0
    return len(text.split())


def validate_input(raw_text: str) -> tuple[bool, str | None]:
    """Validate that user input is non-empty, within size limits, and has >= 30 words.

    Returns:
        (True, None) if valid, or (False, friendly_error_message) if invalid.
    """
    if not raw_text or not isinstance(raw_text, str) or not raw_text.strip():
        return False, MSG_EMPTY

    if len(raw_text) > MAX_CHAR_COUNT:
        return False, MSG_TOO_LONG

    if count_words(raw_text) < MIN_WORD_COUNT:
        return False, MSG_TOO_SHORT

    # Reject postings that consist only of HTML tags, scripts, or invisible chars.
    cleaned = clean_text(raw_text)
    if not cleaned:
        return False, MSG_TOO_SHORT

    return True, None


def decide_verdict(fake_probability: float, flags: list[dict]) -> dict:
    """Apply the verdict and confidence rules in exact SRS Section 12.2 order.

    Rules (where p is the calibrated probability of Fake):
      1. p > 0.65                            -> Likely Fake        (confidence = p)
      2. p < 0.35 and no serious red flag    -> Likely Genuine     (confidence = 1 - p)
      3. p < 0.35 and a serious red flag     -> Needs Verification (confidence = p)
      4. 0.35 <= p <= 0.65                   -> Needs Verification (confidence = p)
    """
    p = float(fake_probability)
    if not math.isfinite(p):
        raise ValueError("Model returned a non-finite probability.")

    p = max(0.0, min(1.0, p))
    serious_present = has_serious_flag(flags)

    if p > FAKE_THRESHOLD:
        return {
            "verdict": VERDICT_FAKE,
            "confidence": p,
            "confidence_label": "Confidence (Fake)",
            "explanation": (
                "The text patterns look strongly similar to fraudulent postings "
                "seen in training. Treat this offer with caution."
            ),
            "overridden_by_flag": False,
        }

    if p < GENUINE_THRESHOLD and not serious_present:
        return {
            "verdict": VERDICT_GENUINE,
            "confidence": 1.0 - p,
            "confidence_label": "Confidence (Genuine)",
            "explanation": (
                "The text looks similar to genuine postings and no serious warning "
                "signs were triggered. Still verify the company before applying."
            ),
            "overridden_by_flag": False,
        }

    if p < GENUINE_THRESHOLD and serious_present:
        return {
            "verdict": VERDICT_VERIFY,
            "confidence": p,
            "confidence_label": "Probability of Fake",
            "explanation": (
                "The model alone leaned Genuine, but a serious red flag (such as a "
                "fee, deposit, or sensitive information request) was found. "
                "Do not share money or personal details until you verify independently."
            ),
            "overridden_by_flag": True,
        }

    return {
        "verdict": VERDICT_VERIFY,
        "confidence": p,
        "confidence_label": "Probability of Fake",
        "explanation": (
            "The model is uncertain about this posting (probability is in the middle "
            "range). Check the company's official website and recruiter details carefully."
        ),
        "overridden_by_flag": False,
    }


def _is_valid_span(flag: dict, text_length: int | None) -> bool:
    """Return True if flag contains valid, in-bounds integer start/end offsets."""
    start = flag.get("start")
    end = flag.get("end")
    if isinstance(start, bool) or isinstance(end, bool):
        return False
    if not isinstance(start, int) or not isinstance(end, int):
        return False
    if start < 0 or end <= start:
        return False
    if text_length is not None and end > text_length:
        return False
    return True


def _select_non_overlapping_spans(
    flags: list[dict],
    text_length: int | None = None,
) -> list[dict]:
    """Choose non-overlapping spans to highlight cleanly, preferring Serious flags."""
    severity_rank = {SEVERITY_SERIOUS: 0}
    ordered = sorted(
        (f for f in flags if isinstance(f, dict) and _is_valid_span(f, text_length)),
        key=lambda f: (
            severity_rank.get(str(f.get("severity") or ""), 1),
            f["start"],
            -(f["end"] - f["start"]),
        ),
    )

    chosen: list[dict] = []
    for candidate in ordered:
        c_start, c_end = candidate["start"], candidate["end"]
        overlaps = any(not (c_end <= s["start"] or c_start >= s["end"]) for s in chosen)
        if not overlaps:
            chosen.append(candidate)

    # Sort back into left-to-right reading order for HTML assembly.
    chosen.sort(key=lambda f: f["start"])
    return chosen


def highlight_text_html(raw_text: str, flags: list[dict]) -> str:
    """Return HTML-safe text with detected red flags wrapped in <mark> tags.

    Every piece of raw_text (both plain text and matched phrases) passes through
    html.escape() BEFORE any HTML tags are inserted, so pasted HTML or script
    tags are displayed harmlessly as text.
    """
    if not raw_text or not isinstance(raw_text, str):
        return ""

    spans = _select_non_overlapping_spans(flags, text_length=len(raw_text))
    parts: list[str] = []
    cursor = 0

    for flag in spans:
        start, end = flag["start"], flag["end"]
        if start > cursor:
            plain_chunk = escape(raw_text[cursor:start]).replace("\n", "<br>")
            parts.append(plain_chunk)

        is_serious = flag.get("severity") == SEVERITY_SERIOUS
        css_class = "flag-serious" if is_serious else "flag-caution"
        badge_text = "Serious" if is_serious else "Caution"
        tooltip = escape(
            f"{badge_text} — {flag.get('category', '')}: {flag.get('reason', '')}",
            quote=True,
        )
        matched_html = escape(raw_text[start:end]).replace("\n", "<br>")
        parts.append(
            f'<mark class="{css_class}" title="{tooltip}">{matched_html}</mark>'
        )
        cursor = end

    if cursor < len(raw_text):
        parts.append(escape(raw_text[cursor:]).replace("\n", "<br>"))

    return "".join(parts)


def load_model(model_path: str | Path = MODEL_PATH):
    """Load the saved calibrated pipeline from disk and verify its interface."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(MSG_MODEL_MISSING)

    # Import joblib lazily so pure-logic helpers stay usable without joblib installed.
    import joblib

    model = joblib.load(path)
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Loaded model does not provide predict_proba().")
    return model


def is_valid_metrics(metrics: object) -> bool:
    """Validate that loaded metrics match the schema saved by src/train.py."""
    if not isinstance(metrics, dict):
        return False
    required_numeric = ("precision", "recall", "f1")
    for key in required_numeric:
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(float(value)):
            return False
    if not isinstance(metrics.get("model_name"), str) or not metrics["model_name"].strip():
        return False
    return True


def load_metrics(metrics_path: str | Path = METRICS_PATH) -> dict | None:
    """Load saved evaluation metrics if available and valid; return None otherwise."""
    path = Path(metrics_path)
    if not path.is_file():
        return None

    import joblib

    try:
        data = joblib.load(path)
    except Exception:
        return None

    return data if is_valid_metrics(data) else None


def _get_fake_probability(model, cleaned_text: str) -> float:
    """Extract the calibrated finite probability for the Fake class (label = 1)."""
    probabilities = model.predict_proba([cleaned_text])[0]
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 not in classes:
        raise ValueError("Model does not contain the Fake class (label = 1).")
    fake_index = classes.index(1)
    prob = float(probabilities[fake_index])
    if not math.isfinite(prob):
        raise ValueError("Model returned a non-finite probability.")
    return prob


def predict_job(
    raw_text: str,
    model=None,
    model_path: str | Path = MODEL_PATH,
) -> dict:
    """Validate, clean, run the ML model + rule engine, and decide the verdict.

    Returns a dictionary containing:
      - ok                  : True if analysis ran, False on validation/model error
      - error               : friendly error string (or None when ok=True)
      - verdict             : "Likely Fake", "Likely Genuine", or "Needs Verification"
      - fake_probability    : calibrated probability of Fake (0.0 to 1.0)
      - confidence          : score to display per SRS Section 12.3
      - confidence_label    : plain-English label for the score
      - explanation         : short sentence explaining the verdict
      - overridden_by_flag  : True when a serious flag overrode a Genuine result
      - flags               : list of detected red flag dicts
      - highlighted_html    : XSS-safe HTML with flagged phrases highlighted
      - word_count          : number of words in the input
    """
    is_valid, error_message = validate_input(raw_text)
    if not is_valid:
        return {
            "ok": False,
            "error": error_message,
            "word_count": count_words(raw_text),
        }

    # Always scan the ORIGINAL raw text for red flags so highlights match input.
    flags = find_red_flags(raw_text)

    try:
        active_model = model if model is not None else load_model(model_path)
        cleaned = clean_text(raw_text)
        fake_prob = _get_fake_probability(active_model, cleaned)
        verdict_info = decide_verdict(fake_prob, flags)
    except FileNotFoundError:
        return {
            "ok": False,
            "error": MSG_MODEL_MISSING,
            "word_count": count_words(raw_text),
        }
    except Exception:
        # Do not expose raw stack traces or pasted text in error messages.
        return {
            "ok": False,
            "error": MSG_UNEXPECTED,
            "word_count": count_words(raw_text),
        }

    return {
        "ok": True,
        "error": None,
        "verdict": verdict_info["verdict"],
        "fake_probability": fake_prob,
        "confidence": verdict_info["confidence"],
        "confidence_label": verdict_info["confidence_label"],
        "explanation": verdict_info["explanation"],
        "overridden_by_flag": verdict_info["overridden_by_flag"],
        "flags": flags,
        "highlighted_html": highlight_text_html(raw_text, flags),
        "word_count": count_words(raw_text),
    }
