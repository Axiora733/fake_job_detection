"""Tests for Phase 4 validation, verdict logic, highlighting, and prediction."""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (
    MSG_EMPTY,
    MSG_MODEL_MISSING,
    MSG_TOO_SHORT,
    MSG_UNEXPECTED,
    VERDICT_FAKE,
    VERDICT_GENUINE,
    VERDICT_VERIFY,
    decide_verdict,
    highlight_text_html,
    predict_job,
    validate_input,
)
from src.rules import find_red_flags


GENUINE_SAMPLE = (
    "Software Trainee at an example company in Chennai. You will work with the "
    "development team to write, test and document features for our billing product. "
    "Applicants should have a degree in computer science or a related field and basic "
    "knowledge of Python and SQL. The selection process includes a written test and "
    "two interviews. Apply through the careers page on our company website."
)

FAKE_SAMPLE = (
    "Urgent hiring! Work from home typing job, earn 50,000 rupees per week for only "
    "one hour a day. No experience needed. Limited seats, apply today. Pay a refundable "
    "registration fee of 1,500 rupees to confirm your place. Send your ID proof and "
    "bank details on WhatsApp only, or write to sample.recruiter@gmail.com. "
    "Selection is guaranteed without any interview."
)


class DummyModel:
    """Minimal stand-in for a calibrated scikit-learn pipeline."""

    classes_ = [0, 1]

    def __init__(self, fake_prob: float):
        self.fake_prob = fake_prob

    def predict_proba(self, texts):
        return [[1.0 - self.fake_prob, self.fake_prob] for _ in texts]


class BrokenModel:
    """Stand-in model that raises an unexpected runtime error."""

    classes_ = [0, 1]

    def predict_proba(self, texts):
        raise RuntimeError("secret internal failure")


class TestValidateInput:
    """Tests for empty and short input rejection (FR-18)."""

    def test_rejects_empty_and_whitespace(self):
        assert validate_input("") == (False, MSG_EMPTY)
        assert validate_input("   \n\t  ") == (False, MSG_EMPTY)
        assert validate_input(None) == (False, MSG_EMPTY)

    def test_rejects_under_30_words(self):
        short_text = " ".join(["word"] * 29)
        assert validate_input(short_text) == (False, MSG_TOO_SHORT)

    def test_accepts_30_or_more_words(self):
        exact_text = " ".join(["word"] * 30)
        assert validate_input(exact_text) == (True, None)


class TestDecideVerdict:
    """Tests for verdict thresholds and serious-flag override (FR-19 to FR-21)."""

    serious_flag = [{"severity": "Serious", "category": "Payment request", "phrase": "fee", "reason": "r"}]
    caution_flag = [{"severity": "Caution", "category": "Pressure", "phrase": "urgent", "reason": "r"}]

    def test_above_065_is_likely_fake(self):
        result = decide_verdict(0.66, [])
        assert result["verdict"] == VERDICT_FAKE
        assert result["confidence"] == pytest.approx(0.66)
        assert result["overridden_by_flag"] is False

    @pytest.mark.parametrize("prob", [0.35, 0.50, 0.65])
    def test_middle_range_is_needs_verification(self, prob):
        result = decide_verdict(prob, [])
        assert result["verdict"] == VERDICT_VERIFY
        assert result["confidence"] == pytest.approx(prob)
        assert result["overridden_by_flag"] is False

    def test_below_035_without_serious_flag_is_likely_genuine(self):
        result = decide_verdict(0.34, [])
        assert result["verdict"] == VERDICT_GENUINE
        assert result["confidence"] == pytest.approx(0.66)
        assert result["overridden_by_flag"] is False

    def test_caution_flag_does_not_override_genuine(self):
        result = decide_verdict(0.20, self.caution_flag)
        assert result["verdict"] == VERDICT_GENUINE
        assert result["confidence"] == pytest.approx(0.80)

    def test_serious_flag_overrides_genuine_to_needs_verification(self):
        result = decide_verdict(0.20, self.serious_flag)
        assert result["verdict"] == VERDICT_VERIFY
        assert result["confidence"] == pytest.approx(0.20)
        assert result["overridden_by_flag"] is True

    def test_out_of_range_probabilities_are_clamped(self):
        assert decide_verdict(1.5, [])["confidence"] == pytest.approx(1.0)
        assert decide_verdict(-0.2, [])["confidence"] == pytest.approx(1.0)


class TestHighlightTextHtml:
    """Tests for HTML escaping and overlap handling (NFR-03)."""

    def test_escapes_script_and_html_tags(self):
        raw = "<b>Hello</b> <script>alert(1)</script>\nPay a registration fee now."
        flags = find_red_flags(raw)
        html_out = highlight_text_html(raw, flags)

        assert "<script>" not in html_out
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
        assert "&lt;b&gt;Hello&lt;/b&gt;" in html_out
        assert "<br>" in html_out
        assert '<mark class="flag-serious"' in html_out
        assert "registration fee</mark>" in html_out

    def test_overlapping_spans_prefer_serious_flag(self):
        raw = "Pay a security deposit today"
        flags = [
            {"start": 0, "end": 22, "severity": "Caution", "category": "Test", "reason": "c"},
            {"start": 6, "end": 22, "severity": "Serious", "category": "Pay", "reason": "s"},
        ]
        html_out = highlight_text_html(raw, flags)
        assert "flag-serious" in html_out
        assert "flag-caution" not in html_out


class TestPredictJob:
    """End-to-end tests for predict_job() using dummy models."""

    def test_bad_input_returns_error_without_calling_model(self):
        result = predict_job("Too short", model=BrokenModel())
        assert result["ok"] is False
        assert result["error"] == MSG_TOO_SHORT

    def test_missing_model_returns_friendly_message(self, tmp_path):
        result = predict_job(GENUINE_SAMPLE, model=None, model_path=tmp_path / "missing.joblib")
        assert result["ok"] is False
        assert result["error"] == MSG_MODEL_MISSING

    def test_unexpected_model_error_is_hidden_safely(self):
        result = predict_job(GENUINE_SAMPLE, model=BrokenModel())
        assert result["ok"] is False
        assert result["error"] == MSG_UNEXPECTED
        assert "secret" not in result["error"]

    def test_genuine_prediction_flow(self):
        result = predict_job(GENUINE_SAMPLE, model=DummyModel(0.12))
        assert result["ok"] is True
        assert result["verdict"] == VERDICT_GENUINE
        assert result["confidence"] == pytest.approx(0.88)
        assert result["flags"] == []

    def test_fake_prediction_flow(self):
        result = predict_job(FAKE_SAMPLE, model=DummyModel(0.91))
        assert result["ok"] is True
        assert result["verdict"] == VERDICT_FAKE
        assert result["confidence"] == pytest.approx(0.91)
        assert len(result["flags"]) >= 1

    def test_serious_flag_override_flow(self):
        result = predict_job(FAKE_SAMPLE, model=DummyModel(0.15))
        assert result["ok"] is True
        assert result["verdict"] == VERDICT_VERIFY
        assert result["overridden_by_flag"] is True
        assert result["fake_probability"] == pytest.approx(0.15)
