"""
Phase 1: Data loading and text preprocessing for the Fake Job Detection System.

Why this module matters:
- Both training (src/train.py) and prediction (src/predict.py) import clean_text()
  from here. Using one shared function guarantees the model sees the exact same
  text format during prediction as it saw during training.
- Red flag rules (Phase 3) will inspect the ORIGINAL raw text instead, so
  highlighted phrases match what the user actually pasted.
"""

from __future__ import annotations

from html import unescape
import math
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


# The five text columns we combine from the EMSCAD dataset.
# Other columns (like company_logo, salary_range, location) are ignored in v1.
TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]

# Target column: 0 = Genuine posting, 1 = Fake (fraudulent) posting.
TARGET_COLUMN = "fraudulent"

# Project root and default path where the Kaggle EMSCAD CSV should be placed.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "fake_job_postings.csv"

# Compiled regex patterns (kept for compatibility and simple whitespace cleanup).
# Matches <script>...</script> and <style>...</style> blocks including content.
SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)[^>]*>.*?</\1>",
    flags=re.IGNORECASE | re.DOTALL,
)
# Matches HTML tags (e.g. <p>, </p>, <br/>, <a href="...">, <!-- ... -->).
# Requiring a tag-start character after '<' avoids deleting text like "< 50k and > 20k".
HTML_TAG_RE = re.compile(r"<(?:/?[A-Za-z][^>]*|![^>]*|\?[^>]*)>")
# Matches null bytes, zero-width formatting chars, and Unicode bidi override controls.
CONTROL_CHARS_RE = re.compile(r"[\x00\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
# Matches one or more whitespace characters (spaces, tabs, newlines, &nbsp;).
WHITESPACE_RE = re.compile(r"\s+")


def _strip_block_tag_linear(value: str, tag_name: str) -> str:
    """Remove <tag_name ...>...</tag_name> blocks in guaranteed O(n) time."""
    lower = value.lower()
    open_token = f"<{tag_name}"
    close_token = f"</{tag_name}>"
    out: list[str] = []
    pos = 0
    length = len(value)

    while pos < length:
        start = lower.find(open_token, pos)
        if start == -1:
            out.append(value[pos:])
            break

        after_name = start + len(open_token)
        if after_name < length and (
            lower[after_name].isalnum() or lower[after_name] in "_-"
        ):
            # False prefix match such as <scripting>; keep literal text.
            out.append(value[pos:after_name])
            pos = after_name
            continue

        open_end = lower.find(">", after_name)
        if open_end == -1:
            # No closing '>' anywhere ahead; copy remainder in O(1) searches.
            out.append(value[pos:])
            break

        close_start = lower.find(close_token, open_end + 1)
        if close_start == -1:
            # No matching closing tag anywhere ahead; stop searching to avoid O(n^2).
            out.append(value[pos:])
            break

        out.append(value[pos:start])
        out.append(" ")
        pos = close_start + len(close_token)

    return "".join(out)


def _strip_html_tags_linear(value: str) -> str:
    """Replace HTML tags and comments with spaces in guaranteed O(n) time."""
    out: list[str] = []
    pos = 0
    length = len(value)

    while pos < length:
        lt = value.find("<", pos)
        if lt == -1:
            out.append(value[pos:])
            break

        # Handle HTML comments <!-- ... --> linearly.
        if value.startswith("<!--", lt):
            comment_end = value.find("-->", lt + 4)
            if comment_end == -1:
                out.append(value[pos:])
                break
            out.append(value[pos:lt])
            out.append(" ")
            pos = comment_end + 3
            continue

        if lt + 1 < length:
            nxt = value[lt + 1]
            is_tag_start = (
                nxt.isalpha()
                or nxt in "!?"
                or (nxt == "/" and lt + 2 < length and value[lt + 2].isalpha())
            )
        else:
            is_tag_start = False

        if not is_tag_start:
            # Preserve comparisons like "Salary < 50k".
            out.append(value[pos : lt + 1])
            pos = lt + 1
            continue

        gt = value.find(">", lt + 1)
        if gt == -1:
            # No closing '>' anywhere ahead; avoid O(n^2) rescanning.
            out.append(value[pos:])
            break

        out.append(value[pos:lt])
        out.append(" ")
        pos = gt + 1

    return "".join(out)


def _strip_html_linear(value: str) -> str:
    """Remove script/style blocks and remaining HTML tags without regex backtracking."""
    value = _strip_block_tag_linear(value, "script")
    value = _strip_block_tag_linear(value, "style")
    return _strip_html_tags_linear(value)


def clean_text(text) -> str:
    """Clean a single text value before feeding it to the ML model.

    Steps:
    1. Convert missing values (None or NaN) to an empty string.
    2. Remove null bytes, zero-width characters, and bidi override controls.
    3. Remove <script> and <style> blocks completely (linear-time parser).
    4. Replace HTML tags with a space so neighbouring words do not stick together.
    5. Decode HTML entities (e.g. '&amp;' -> '&', '&nbsp;' -> space) and strip
       any HTML tags that were hidden as entities (e.g. '&lt;b&gt;').
    6. Convert to lowercase so 'Deposit' and 'deposit' count as the same word.
    7. Collapse repeated whitespace into a single space and trim both ends.
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""

    value = str(text)
    value = CONTROL_CHARS_RE.sub("", value)

    # Remove script/style contents first, then strip remaining HTML tags linearly.
    value = _strip_html_linear(value)

    # Decode HTML entities, then strip tags once more in case entities hid tags.
    value = unescape(value)
    value = CONTROL_CHARS_RE.sub("", value)
    value = _strip_html_linear(value)

    # Normalise case and collapse extra whitespace.
    value = value.lower()
    value = WHITESPACE_RE.sub(" ", value).strip()
    return value


def _validate_and_read_csv(csv_path: str | Path) -> pd.DataFrame:
    """Read the EMSCAD CSV and verify that all required columns exist."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Please download 'Real / Fake Job Posting Prediction' (EMSCAD) from Kaggle "
            "and place the CSV file at 'data/fake_job_postings.csv'."
        )

    import pandas as pd
    from pandas.errors import EmptyDataError, ParserError

    try:
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin-1")
    except (EmptyDataError, ParserError) as exc:
        raise ValueError(f"Could not parse CSV file '{path}': {exc}") from exc

    required_columns = TEXT_COLUMNS + [TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required column(s) in '{path}': {', '.join(missing_columns)}"
        )

    return df


def _clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate target values, combine/clean text fields, and drop duplicates.

    Returns:
        A tuple of (clean_df, stats_dict) where clean_df has columns
        ['text', 'fraudulent'].
    """
    import pandas as pd

    raw_rows = len(df)
    required_columns = TEXT_COLUMNS + [TARGET_COLUMN]
    missing_per_column = {
        col: int(df[col].isna().sum()) for col in required_columns
    }

    # Drop any rows where the target label is missing.
    working = df.dropna(subset=[TARGET_COLUMN]).copy()
    missing_target_dropped = raw_rows - len(working)

    # Confirm the target column contains only 0 (Genuine) and 1 (Fake).
    target_numeric = pd.to_numeric(working[TARGET_COLUMN], errors="raise")
    unique_values = set(target_numeric.unique())
    if not unique_values.issubset({0, 1}):
        raise ValueError(
            f"Column '{TARGET_COLUMN}' must contain only 0 and 1. "
            f"Found: {sorted(unique_values)}"
        )
    working[TARGET_COLUMN] = target_numeric.astype(int)

    # Replace missing text fields with "" so one empty field does not drop the row.
    text_parts = working[TEXT_COLUMNS].fillna("").astype(str)
    combined_raw = text_parts.agg(" ".join, axis=1)

    # Clean the combined text using the same function prediction will use.
    working["text"] = combined_raw.apply(clean_text)

    # Drop postings that become completely empty after cleaning.
    before_empty_drop = len(working)
    working = working[working["text"] != ""].copy()
    empty_text_dropped = before_empty_drop - len(working)

    # Count duplicates whose cleaned text matches another row with a different label.
    label_counts = working.groupby("text")[TARGET_COLUMN].nunique()
    conflicting_label_texts = int((label_counts > 1).sum())

    # Remove duplicate postings BEFORE train/test split to prevent data leakage.
    before_dedup = len(working)
    working = working.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(working)

    clean_df = working[["text", TARGET_COLUMN]].copy()

    # Build a factual summary dictionary (all numbers come directly from the data).
    genuine_count = int((clean_df[TARGET_COLUMN] == 0).sum())
    fake_count = int((clean_df[TARGET_COLUMN] == 1).sum())
    final_rows = len(clean_df)

    stats = {
        "raw_rows": raw_rows,
        "missing_per_column": missing_per_column,
        "missing_target_dropped": missing_target_dropped,
        "empty_text_dropped": empty_text_dropped,
        "duplicates_removed": duplicates_removed,
        "conflicting_label_texts": conflicting_label_texts,
        "final_rows": final_rows,
        "genuine_count": genuine_count,
        "fake_count": fake_count,
        "genuine_pct": (genuine_count / final_rows * 100) if final_rows else 0.0,
        "fake_pct": (fake_count / final_rows * 100) if final_rows else 0.0,
        "avg_word_count": (
            float(clean_df["text"].str.split().str.len().mean()) if final_rows else 0.0
        ),
    }
    return clean_df, stats


def load_data(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load, combine, clean, and de-duplicate the EMSCAD job postings CSV.

    Returns:
        DataFrame with two columns:
        - 'text': combined and cleaned posting text
        - 'fraudulent': integer target label (0 = Genuine, 1 = Fake)
    """
    raw_df = _validate_and_read_csv(csv_path)
    clean_df, _ = _clean_dataframe(raw_df)
    return clean_df


def summarize_dataset(csv_path: str | Path = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, dict]:
    """Load the CSV and return both the cleaned DataFrame and a summary dict."""
    raw_df = _validate_and_read_csv(csv_path)
    return _clean_dataframe(raw_df)


def print_summary(csv_path: str | Path, clean_df: pd.DataFrame, stats: dict) -> None:
    """Print a readable data preparation summary to the console."""
    print("=" * 60)
    print("PHASE 1: DATA PREPROCESSING SUMMARY")
    print("=" * 60)
    print(f"Source file            : {csv_path}")
    print(f"Raw rows loaded        : {stats['raw_rows']:,}")
    print("\nMissing values per required column (before filling):")
    for col, count in stats["missing_per_column"].items():
        print(f"  - {col:<18}: {count:,}")

    print("\nRows removed:")
    print(f"  - Missing target     : {stats['missing_target_dropped']:,}")
    print(f"  - Empty after clean  : {stats['empty_text_dropped']:,}")
    print(f"  - Duplicate text     : {stats['duplicates_removed']:,}")
    if stats["conflicting_label_texts"] > 0:
        print(
            f"  - Note: {stats['conflicting_label_texts']:,} duplicate text group(s) "
            "had conflicting labels (kept first occurrence)."
        )

    print(f"\nFinal clean rows       : {stats['final_rows']:,}")
    print(
        f"  - Genuine (0)        : {stats['genuine_count']:,} "
        f"({stats['genuine_pct']:.2f}%)"
    )
    print(
        f"  - Fake (1)           : {stats['fake_count']:,} "
        f"({stats['fake_pct']:.2f}%)"
    )
    print(f"Average words/posting  : {stats['avg_word_count']:.1f}")

    if not clean_df.empty:
        sample = clean_df.iloc[0]
        preview = sample["text"][:200] + ("..." if len(sample["text"]) > 200 else "")
        print(f"\nSample cleaned posting (fraudulent={sample[TARGET_COLUMN]}):")
        print(f"  {preview}")
    print("=" * 60)


if __name__ == "__main__":
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_PATH
    try:
        cleaned_df, summary_stats = summarize_dataset(data_path)
        print_summary(data_path, cleaned_df, summary_stats)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
