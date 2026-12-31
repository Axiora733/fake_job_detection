"""Automated security, robustness, and regression tests.

Covers:
- ReDoS / linear-time HTML stripping in src/preprocess.py
- Null-byte, zero-width, and Unicode bidi control character stripping
- XSS, HTML injection, and tooltip attribute breakout prevention
- Highlight span bounds and type validation
- Zero-width rule evasion resistance & trailing shortlink punctuation trimming
- Missed scam phrase regressions (ID proof, selection is guaranteed, without interview)
- Input length DoS cap (MAX_CHAR_COUNT) and HTML-only validation bypass
- Non-finite (NaN / Inf) probability rejection and single-class model handling
- Metrics schema validation for safe sidebar rendering
- Project-root-relative DEFAULT_DATA_PATH in src/preprocess.py
"""

from pathlib import Path
import sys
import time

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (
    MAX_CHAR_COUNT,
    MSG_TOO_LONG,
    MSG_TOO_SHORT,
    MSG_UNEXPECTED,
    decide_verdict,
    highlight_text_html,
    is_valid_metrics,
    predict_job,
    validate_input,
)
from src.preprocess import DEFAULT_DATA_PATH, clean_text
from src.rules import SEVERITY_SERIOUS, find_red_flags


class NanModel:
    classes_ = [0, 1]

    def predict_proba(self, texts):
        return [[float("nan"), float("nan")]]


class InfModel:
    classes_ = [0, 1]

    def predict_proba(self, texts):
        return [[0.0, float("inf")]]


class SingleClassModel:
    classes_ = [0]

    def predict_proba(self, texts):
        return [[1.0]]


class TestPreprocessSecurity:
    """Linear-time HTML stripping and control character sanitization."""

    @pytest.mark.parametrize(
        "payload",
        [
            "<script>" * 5000,
            "<style>" * 5000,
            "<a " * 5000,
            "<!--" * 5000,
        ],
    )
    def test_unclosed_tags_finish_in_linear_time(self, payload):
        start = time.perf_counter()
        result = clean_text(payload)
        elapsed = time.perf_counter() - start
        assert isinstance(result, str)
        assert elapsed < 0.15

    def test_strips_null_bytes_zero_width_and_bidi_controls(self):
        raw = "hello\x00world\u200b\u200c\u200d\ufeff\u202etest"
        assert clean_text(raw) == "helloworldtest"

    def test_default_data_path_is_project_root_absolute(self):
        assert DEFAULT_DATA_PATH.is_absolute()
        assert DEFAULT_DATA_PATH == PROJECT_ROOT / "data" / "fake_job_postings.csv"

    def test_false_script_prefix_tag_does_not_swallow_following_text(self):
        raw = "<scripting>hello</scripting> world"
        assert "world" in clean_text(raw)


class TestRulesSecurityAndRegressions:
    """Rule evasion resistance and previously missed scam phrases."""

    def test_zero_width_evasion_is_caught_with_exact_offsets(self):
        raw = "Share your O\u200bTP and reg\u200bistration fee via Wha\u200btsApp only."
        flags = find_red_flags(raw)
        assert len(flags) == 3
        for flag in flags:
            assert raw[flag["start"] : flag["end"]] == flag["phrase"]
        assert any(f["severity"] == SEVERITY_SERIOUS for f in flags)

    def test_trailing_punctuation_trimmed_from_shortlinks(self):
        raw = "Contact us at https://t.me/fakejob123)."
        flags = find_red_flags(raw)
        assert len(flags) == 1
        assert flags[0]["phrase"] == "t.me/fakejob123"
        assert raw[flags[0]["start"] : flags[0]["end"]] == "t.me/fakejob123"

    def test_fake_sample_id_proof_and_selection_guaranteed_detected(self):
        raw = "Send your ID proof. Selection is guaranteed without any interview."
        flags = find_red_flags(raw)
        phrases = {f["phrase"].lower() for f in flags}
        assert "id proof" in phrases
        assert "selection is guaranteed" in phrases
        assert "without any interview" in phrases
        assert any(f["phrase"].lower() == "id proof" and f["severity"] == SEVERITY_SERIOUS for f in flags)


class TestPredictSecurity:
    """XSS safety, DoS bounds, span bounds, NaN/Inf handling, and metrics schema."""

    @pytest.mark.parametrize(
        "payload",
        [
            "<script>alert(1)</script> Pay a registration fee",
            "<img src=x onerror=alert(1)> bank details",
            '"><script>alert(1)</script> WhatsApp only',
            "' onmouseover='alert(1)' OTP",
            "&lt;script&gt;alert(1)&lt;/script&gt; security deposit",
            "<svg/onload=alert(1)> Aadhaar card",
            '<b>bold</b>\n\n<iframe src="evil"></iframe> registration fee',
        ],
    )
    def test_highlight_escapes_all_xss_payloads(self, payload):
        flags = find_red_flags(payload)
        html_out = highlight_text_html(payload, flags)
        stripped = html_out.replace("<mark ", "").replace("</mark>", "").replace("<br>", "")
        assert "<" not in stripped

    def test_highlight_ignores_invalid_and_out_of_bounds_spans(self):
        raw = "Hello world"
        bad_flags = [
            {"start": -5, "end": 5, "severity": "Serious", "category": "X", "reason": "r"},
            {"start": 0, "end": 999, "severity": "Serious", "category": "X", "reason": "r"},
            {"start": "a", "end": 2, "severity": "Serious", "category": "X", "reason": "r"},
            {"start": True, "end": 4, "severity": "Serious", "category": "X", "reason": "r"},
            {"start": 5, "end": 5, "severity": "Serious", "category": "X", "reason": "r"},
            {"start": 0, "end": 5, "severity": None, "category": "<b>C</b>", "reason": '"q"'},
        ]
        html_out = highlight_text_html(raw, bad_flags)
        assert html_out.startswith('<mark class="flag-caution" title="Caution — &lt;b&gt;C&lt;/b&gt;: &quot;q&quot;">Hello</mark>')
        assert html_out.endswith(" world")

    def test_rejects_oversized_input(self):
        huge = "a" * (MAX_CHAR_COUNT + 1)
        assert validate_input(huge) == (False, MSG_TOO_LONG)

    def test_rejects_html_only_input(self):
        html_only = "<b> </b> " * 20
        assert validate_input(html_only) == (False, MSG_TOO_SHORT)

    @pytest.mark.parametrize("bad_prob", [float("nan"), float("inf"), float("-inf")])
    def test_decide_verdict_rejects_non_finite_probability(self, bad_prob):
        with pytest.raises(ValueError, match="non-finite"):
            decide_verdict(bad_prob, [])

    @pytest.mark.parametrize("bad_model", [NanModel(), InfModel(), SingleClassModel()])
    def test_predict_job_fails_safely_on_bad_model_outputs(self, bad_model):
        result = predict_job("word " * 35, model=bad_model)
        assert result["ok"] is False
        assert result["error"] == MSG_UNEXPECTED

    def test_is_valid_metrics_schema_checks(self):
        valid = {"model_name": "Logistic Regression", "precision": 0.9, "recall": 0.8, "f1": 0.85}
        assert is_valid_metrics(valid) is True
        assert is_valid_metrics(None) is False
        assert is_valid_metrics({}) is False
        assert is_valid_metrics({**valid, "precision": float("nan")}) is False
        assert is_valid_metrics({**valid, "recall": "high"}) is False
        assert is_valid_metrics({**valid, "f1": True}) is False
        assert is_valid_metrics({**valid, "model_name": "  "}) is False
