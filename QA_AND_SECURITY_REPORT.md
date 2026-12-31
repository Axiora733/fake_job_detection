# Automated Testing & Penetration Testing Report

**Project:** `fake_job_detection_system`  
**Scope:** Automated unit/regression testing, static analysis (`ruff` with Bandit `S` + Bugbear `B` rules, `mypy`), white-box security audit, and local non-destructive robustness/penetration checks.

---

## Executive Summary

| Check | Before Fixes | After Fixes |
| :--- | :--- | :--- |
| **`pytest` automated suite** | 35 passed, 4 skipped | **62 passed, 4 skipped** (0.06s) |
| **`ruff` (`F,W,S,B,E`, excl. `E501,E402`)** | 6 errors (`F821`) | **0 errors — All checks passed** |
| **`mypy` (`src/`, `app.py`)** | 8 errors | **0 errors in 6 source files** |
| **`python3 -m py_compile`** | Clean | **Clean** |
| **ReDoS (`<script>` × 4000)** | 433.37 ms (`O(n²)`) | **2.33 ms (`O(n)`, 186× faster)** |
| **ReDoS (`<!--` × 4000)** | 273.45 ms (`O(n²)`) | **0.32 ms (`O(n)`, 854× faster)** |
| **XSS payload suite (7 payloads)** | 0 unescaped tags | **0 unescaped tags** |
| **Zero-width evasion test** | 0/3 flags detected (bypassed) | **3/3 flags detected** (exact offsets) |
| **`FAKE_SAMPLE` coverage** | 9 flags detected | **12 flags detected** |

> **Note:** Outbound PyPI access was blocked in the audit VM sandbox, and `data/fake_job_postings.csv` plus `models/*.joblib` are not committed to the repo. Because of this, 4 `pandas`-dependent tests in `tests/test_preprocess.py` were skipped, and live runtime testing of `src/train.py` and `streamlit run app.py` should be run locally once dependencies and the dataset are installed.

---

## Security & Reliability Findings (All Remediated)

| ID | Severity | Finding | Location | Status | Remediation Applied |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SEC-01** | **High** | **ReDoS (`O(n²)`) backtracking** on unclosed `<script>`, `<style>`, `<a>`, and `<!--` inputs (`12–32 KB` took `211–433 ms`) | [`src/preprocess.py`](src/preprocess.py) | **Fixed** | Replaced regex HTML/script stripping in `clean_text()` with guaranteed linear-time `O(n)` parsers (`_strip_block_tag_linear`, `_strip_html_tags_linear`). |
| **SEC-02** | **High** | **`NaN`/`Inf` probabilities silently returned `Likely Fake` (100% confidence)** because `max(0.0, min(1.0, nan)) == 1.0` | [`src/predict.py`](src/predict.py) | **Fixed** | Added `math.isfinite()` checks in `decide_verdict()` and `_get_fake_probability()`, plus explicit check that class `1` exists. Bad model outputs now fail safely with `MSG_UNEXPECTED`. |
| **SEC-03** | **Medium** | **No maximum input size (DoS / memory exhaustion)**; 100 KB+ accepted by `validate_input()` and `st.text_area` had no `max_chars` | [`src/predict.py`](src/predict.py), [`app.py`](app.py) | **Fixed** | Enforced `MAX_CHAR_COUNT = 50_000` in both `validate_input()` (`MSG_TOO_LONG`) and `st.text_area(max_chars=MAX_CHAR_COUNT)`. |
| **SEC-04** | **Medium** | **Zero-width character rule evasion** (`O\u200bTP`, `reg\u200bistration fee`, `Wha\u200btsApp only` bypassed all rules → `[]`) | [`src/rules.py`](src/rules.py) | **Fixed** | Added `_strip_invisible_with_map()` to scan normalized text while mapping `start`/`end` offsets back to the exact original `raw_text` slice. |
| **SEC-05** | **Medium** | **Null bytes & Unicode bidi override chars preserved** (`\x00`, `\u202e`, `\u200b`) | [`src/preprocess.py`](src/preprocess.py) | **Fixed** | Added `CONTROL_CHARS_RE` stripping inside `clean_text()` before and after HTML entity decoding. |
| **SEC-06** | **Medium** | **HTML-only input bypassed validation** (`"<b> </b> " * 15` passed `validate_input()` even though cleaned text is empty) | [`src/predict.py`](src/predict.py) | **Fixed** | `validate_input()` now rejects inputs whose `clean_text()` result is empty with `MSG_TOO_SHORT`. |
| **SEC-07** | **Medium** | **Unchecked highlight span bounds/types** (negative `start` corrupted HTML; non-int `start` raised `TypeError`) | [`src/predict.py`](src/predict.py) | **Fixed** | Added `_is_valid_span()` enforcing non-bool `int` offsets with `0 <= start < end <= len(raw_text)`. |
| **SEC-08** | **Medium** | **Unprotected artifact loading & stale model cache** (corrupt `model.joblib`/`metrics.joblib` crashed startup; retraining didn't invalidate `@st.cache_resource`; unescaped `model_name` markdown) | [`app.py`](app.py), [`src/predict.py`](src/predict.py) | **Fixed** | Keyed cache by `(path, mtime_ns, file_size)`; added `predict_proba` check in `load_model()` and `is_valid_metrics()` schema validation in `load_metrics()`; escaped `model_name`/`calibration_method`; added `_format_count()`. |
| **SEC-09** | **Low** | **Missing Streamlit hardening config** | [`.streamlit/config.toml`](.streamlit/config.toml) | **Fixed** | Added config with `enableXsrfProtection = true`, `enableCORS = true`, `showErrorDetails = "none"`, `gatherUsageStats = false`, `headless = true`. |
| **BUG-01** | **Medium** | **6 `ruff F821` / 5 `mypy` undefined `pd` errors + 3 `mypy` errors** in `rules.py` and `predict.py` | [`src/preprocess.py`](src/preprocess.py), [`src/rules.py`](src/rules.py), [`src/predict.py`](src/predict.py) | **Fixed** | Added `TYPE_CHECKING` import of `pandas as pd`, `Rule` `TypedDict` in `rules.py`, and explicit annotations in `predict.py`. |
| **BUG-02** | **Low** | **Missed scam phrases in `FAKE_SAMPLE`** (`"ID proof"`, `"Selection is guaranteed"`, `"without any interview"`) | [`src/rules.py`](src/rules.py) | **Fixed** | Added patterns for `id proof` (Serious) and `selection/job/placement is guaranteed` / `without (any) interview` (Caution). |
| **BUG-03** | **Low** | **Trailing punctuation captured on `t.me/` / `wa.me/` links** (`t.me/fakejob123).`) | [`src/rules.py`](src/rules.py) | **Fixed** | Trimmed `TRAILING_PUNCT` from shortlink matches while keeping exact offsets. |
| **BUG-04** | **Low** | **CWD-relative `DEFAULT_DATA_PATH` & CSV encoding/parse errors** | [`src/preprocess.py`](src/preprocess.py) | **Fixed** | Anchored `DEFAULT_DATA_PATH` to `PROJECT_ROOT`; added `latin-1` fallback and friendly `ValueError` for `EmptyDataError`/`ParserError`. |
| **BUG-05** | **Low** | **Non-atomic model saves, missing dataset class/size check, hardcoded report paths** | [`src/train.py`](src/train.py) | **Fixed** | Added `_atomic_dump()` (`tempfile` + `os.replace`), `_validate_training_data()`, and `model_path`/`metrics_path` parameters on `print_test_report()`. |

---

## ReDoS Benchmark Comparison

| Adversarial Input | Before Fix | After Fix | Speedup |
| :--- | ---: | ---: | ---: |
| `4,000 × "<script>"` (32 KB) | 433.37 ms | 2.33 ms | **186×** |
| `4,000 × "<style>"` (28 KB) | 381.80 ms | 2.33 ms | **164×** |
| `4,000 × "<a "` (12 KB) | 211.40 ms | 0.73 ms | **290×** |
| `4,000 × "<!--"` (16 KB) | 273.45 ms | 0.32 ms | **854×** |
| `20,000 × "<script>"` (160 KB) | — | 11.66 ms | Linear `O(n)` |

---

## Accepted / Remaining Risks & Local Verification Commands

1. **Accepted Design Risk — `joblib.load()` / Pickle Deserialization:**  
   `joblib.load()` executes arbitrary Python code if an attacker replaces `models/model.joblib` or `models/metrics.joblib`. This is inherent to scikit-learn `.joblib` pipelines; `load_model()` and `load_metrics()` validate interfaces/schemas, and `README.md` warns users to only load locally trained artifacts.
2. **Double-Encoded HTML Entities in `clean_text()`:**  
   `&amp;lt;script&amp;gt;` decodes once to literal `&lt;script&gt;` (no XSS impact because `app.py` escapes raw text via `highlight_text_html()` and never renders `clean_text()` as HTML).
3. **Not Applicable (Verified Absent):** SQL Injection (no DB), CSV Formula Injection (read-only CSV), and XSS (verified across 7 payloads).
4. **Run Locally After Downloading Dataset:**
   ```bash
   pip install -r requirements.txt
   pytest -v
   python3 src/train.py       # after placing data/fake_job_postings.csv
   streamlit run app.py
   ```

---

## New Automated Test File Added

- [`tests/test_security.py`](tests/test_security.py) — **27 tests** covering linear-time HTML stripping, control/bidi char sanitization, `DEFAULT_DATA_PATH` resolution, zero-width evasion resistance, shortlink punctuation trimming, missed `FAKE_SAMPLE` phrases, XSS payload escaping, invalid highlight spans, `MAX_CHAR_COUNT` limit, HTML-only bypass rejection, `NaN`/`Inf`/single-class model handling, and `is_valid_metrics()` schema validation.
