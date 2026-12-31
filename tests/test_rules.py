"""Tests for Phase 3 rule-based red flag detector (src/rules.py)."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rules import SEVERITY_CAUTION, SEVERITY_SERIOUS, find_red_flags, has_serious_flag


def test_empty_and_none_inputs():
    assert find_red_flags("") == []
    assert find_red_flags(None) == []
    assert has_serious_flag([]) is False


def test_genuine_posting_has_no_false_positives():
    genuine = (
        "Software Engineer at Northstar Cloud Systems. We are building scalable APIs "
        "with Python and PostgreSQL. You will collaborate with product managers, "
        "write automated tests, and review pull requests. Requirements: 2 years of "
        "experience with Python, REST APIs, and Git. We offer competitive salary, "
        "health insurance, and flexible hybrid work. Apply on our website or email "
        "careers@northstarcloud.example.com. Salary is paid monthly to your bank account."
    )
    assert find_red_flags(genuine) == []


def test_low_false_positive_phrases_are_ignored():
    text = (
        "Join a leading credit card company with pan-India operations. "
        "Salary is transferred to your bank account every month. Apply now on our portal."
    )
    assert find_red_flags(text) == []


def test_all_five_categories_and_serious_sorting():
    scam = (
        "URGENT HIRING! Work from home, earn $500 per week with no experience needed. "
        "Limited seats — apply today! Email hiring123@yahoo.com or message on WhatsApp only. "
        "Pay a refundable registration fee and share your OTP, Aadhaar card, and bank details."
    )
    flags = find_red_flags(scam)

    categories = {f["category"] for f in flags}
    assert categories == {
        "Payment request",
        "Sensitive information",
        "Unrealistic offer",
        "Pressure",
        "Suspicious contact",
    }
    assert has_serious_flag(flags) is True
    # Serious flags must appear before Caution flags.
    severities = [f["severity"] for f in flags]
    first_caution = severities.index(SEVERITY_CAUTION)
    assert all(s == SEVERITY_SERIOUS for s in severities[:first_caution])
    assert all(s == SEVERITY_CAUTION for s in severities[first_caution:])


def test_match_offsets_and_required_fields():
    text = "Please pay a security deposit and send your PAN card via Telegram only."
    flags = find_red_flags(text)
    assert len(flags) == 3
    for flag in flags:
        assert set(flag.keys()) >= {"phrase", "category", "severity", "reason", "start", "end"}
        assert text[flag["start"]:flag["end"]] == flag["phrase"]
        assert flag["reason"].strip() != ""


def test_case_insensitive_deduplication():
    text = "Pay a registration fee now. Yes, REGISTRATION FEE is mandatory."
    flags = find_red_flags(text)
    reg_fees = [f for f in flags if f["phrase"].lower() == "registration fee"]
    assert len(reg_fees) == 1


def test_standalone_refundable_deposit_is_serious():
    flags = find_red_flags("Please send a refundable deposit of Rs 500.")
    assert any(
        f["phrase"].lower() == "refundable deposit" and f["severity"] == SEVERITY_SERIOUS
        for f in flags
    )


def test_caution_only_returns_false_for_has_serious_flag():
    text = "Urgent hiring! Limited seats. No experience needed. Email jobs@gmail.com."
    flags = find_red_flags(text)
    assert len(flags) >= 4
    assert has_serious_flag(flags) is False


def test_india_specific_upi_and_prepaid_task_scams_are_serious():
    text = (
        "Complete prepaid tasks and recharge your wallet to unlock the next task. "
        "Please pay via UPI, scan the QR code to pay, or share your UPI PIN."
    )
    flags = find_red_flags(text)
    assert has_serious_flag(flags) is True
    phrases = {f["phrase"].lower() for f in flags}
    assert "prepaid tasks" in phrases
    assert "recharge your wallet" in phrases
    assert "pay via upi" in phrases
    assert "scan the qr code to pay" in phrases
    assert "upi pin" in phrases


def test_review_task_scam_and_trailing_rupees_are_caution():
    text = (
        "Part-time task job! Earn 50,000 rupees per week. "
        "Get paid to like videos or do a Google Maps review task."
    )
    flags = find_red_flags(text)
    assert has_serious_flag(flags) is False
    categories = {f["category"] for f in flags}
    assert categories == {"Unrealistic offer"}
    assert len(flags) >= 3

