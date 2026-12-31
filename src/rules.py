"""
Phase 3: Rule-based red flag detector for job postings.

Why run fixed rules alongside the ML model?
- The ML model learns statistical patterns from the EMSCAD dataset, which is
  mostly older postings. It can miss brand-new scam phrases (like OTP or
  WhatsApp-only hiring).
- Fixed rules reliably catch known scam signals and explain EXACTLY which
  phrase triggered each warning in plain English.
- IMPORTANT: find_red_flags() runs on the ORIGINAL raw text (not clean_text),
  so the returned phrase matches what the user actually pasted.

To add a new rule: simply append a dictionary to RED_FLAG_RULES below.
No changes to the Streamlit app are required.
"""

import re
import sys
from typing import TypedDict


class Rule(TypedDict):
    category: str
    severity: str
    pattern: re.Pattern[str]
    reason: str


# Severity levels used by Phase 4 verdict logic and UI styling.
SEVERITY_SERIOUS = "Serious"
SEVERITY_CAUTION = "Caution"

# Zero-width and invisible formatting characters used to evade keyword rules.
INVISIBLE_CHARS = frozenset({"\u200b", "\u200c", "\u200d", "\ufeff", "\u2060"})
# Trailing sentence punctuation trimmed from shortlink matches (e.g. t.me/foo).
TRAILING_PUNCT = ".,;:!?)]}\"'"

# Each rule has:
#   - category : short group name shown to the user
#   - severity : "Serious" (can override a Genuine ML result) or "Caution"
#   - pattern  : compiled case-insensitive regex
#   - reason   : plain-English explanation of why the phrase is risky
RED_FLAG_RULES: list[Rule] = [
    # ------------------------------------------------------------------
    # SERIOUS: Payment requests (SRS FR-13)
    # ------------------------------------------------------------------
    {
        "category": "Payment request",
        "severity": SEVERITY_SERIOUS,
        "pattern": re.compile(
            r"\b(?:(?:refundable\s+)?(?:registration|processing|application|training|"
            r"joining|onboarding|interview|verification|upfront)|refundable)\s+"
            r"(?:fee|fees|charge|charges|deposit|payment)s?\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Genuine employers do not normally ask applicants to pay a fee or deposit.",
    },
    {
        "category": "Payment request",
        "severity": SEVERITY_SERIOUS,
        "pattern": re.compile(
            r"\bsecurity\s+deposit\b",
            flags=re.IGNORECASE,
        ),
        "reason": "A job offer should never require a security deposit before you start.",
    },
    {
        "category": "Payment request",
        "severity": SEVERITY_SERIOUS,
        "pattern": re.compile(
            r"\b(?:pay|send|transfer|deposit)\s+"
            r"(?:a\s+|an\s+|the\s+|some\s+)?"
            r"(?:(?:₹|rs\.?|inr|\$|usd|£|€)\s*\d[\d,]*\s+)?"
            r"(?:fee|fees|deposit|charges?|money|amount)\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Being asked to pay or transfer money as part of applying is a major scam sign.",
    },
    {
        "category": "Payment request",
        "severity": SEVERITY_SERIOUS,
        "pattern": re.compile(
            r"\bpay(?:ing)?\s+(?:to\s+apply|before\s+joining|"
            r"for\s+(?:training|equipment|kit|laptop|uniform|id\s*card|certificate))\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Legitimate companies cover hiring costs and do not ask you to pay upfront for tools or ID cards.",
    },
    {
        "category": "Payment request",
        "severity": SEVERITY_SERIOUS,
        "pattern": re.compile(
            r"\b(?:wire\s+transfer|western\s+union|moneygram|"
            r"pay(?:ment)?\s+(?:via|by|in|through)\s+"
            r"(?:gift\s*cards?|crypto(?:currency)?|bitcoin|usdt))\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Untraceable payment methods like wire transfers or gift cards are commonly used in scams.",
    },
    {
        "category": "Payment request",
        "severity": SEVERITY_SERIOUS,
        "pattern": re.compile(
            r"\b(?:(?:pay|send|transfer)\s+(?:via|by|using|through)\s+"
            r"(?:upi|google\s*pay|gpay|phonepe|paytm)|"
            r"scan\s+(?:the\s+|this\s+)?qr\s*code\s+to\s+"
            r"(?:pay|send|receive|verify)|"
            r"prepaid\s+tasks?|"
            r"recharge\s+(?:your\s+)?(?:wallet|account)|"
            r"wallet\s+recharge|"
            r"unlock\s+(?:the\s+)?(?:next\s+)?task)\b",
            flags=re.IGNORECASE,
        ),
        "reason": "UPI/QR payment prompts and prepaid task recharges are common patterns in modern job scams.",
    },
    # ------------------------------------------------------------------
    # SERIOUS: Sensitive information asked upfront (SRS FR-14)
    # ------------------------------------------------------------------
    {
        "category": "Sensitive information",
        "severity": SEVERITY_SERIOUS,
        "pattern": re.compile(
            r"\b(?:otp|one[\s-]time\s+password|atm\s+pin|bank\s+pin|upi\s+pin|cvv|"
            r"card\s+number|net\s*banking|"
            r"(?:credit|debit)\s+card\s+(?:details?|number|info(?:rmation)?))\b",
            flags=re.IGNORECASE,
        ),
        "reason": "This information can be used immediately to steal money or hijack your accounts.",
    },
    {
        "category": "Sensitive information",
        "severity": SEVERITY_SERIOUS,
        "pattern": re.compile(
            r"\b(?:bank\s+(?:account\s+)?details?|bank\s+account\s+number|"
            r"routing\s+number|ifsc\s+code)\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Employers only need bank details after a formal offer and onboarding—never during application.",
    },
    {
        "category": "Sensitive information",
        "severity": SEVERITY_SERIOUS,
        "pattern": re.compile(
            r"\b(?:(?:aadhaar|aadhar)(?:\s+(?:card|number|no\.?|details?|copy))?|"
            r"pan\s+card|pan\s+number|"
            r"ssn|social\s+security\s+(?:number|no\.?)|"
            r"passport\s+(?:copy|number|details?)|"
            r"driver'?s?\s+licen[cs]e\s+(?:copy|number|details?)|"
            r"national\s+id|id\s+proof|id\s+documents?\s+upfront|"
            r"kyc\s+(?:details?|documents?|verification\s+upfront))\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Sharing government ID or KYC documents upfront puts you at risk of identity theft.",
    },
    # ------------------------------------------------------------------
    # CAUTION: Unrealistic offers (SRS FR-15)
    # ------------------------------------------------------------------
    {
        "category": "Unrealistic offer",
        "severity": SEVERITY_CAUTION,
        "pattern": re.compile(
            r"\b(?:earn|make)\s+(?:up\s+to\s+)?"
            r"(?:(?:₹|rs\.?|inr|\$|usd|£|€)\s*\d[\d,]*(?:\s*k|\s*lakh|\s*lac)?|"
            r"\d[\d,]*(?:\s*k|\s*lakh|\s*lac)?\s*(?:rupees|rs\.?|inr|dollars|usd))\s*"
            r"(?:per\s+day|daily|a\s+day|per\s+week|weekly|a\s+week)\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Promising high daily or weekly earnings may be too good to be true—verify independently.",
    },
    {
        "category": "Unrealistic offer",
        "severity": SEVERITY_CAUTION,
        "pattern": re.compile(
            r"\b(?:paid\s+(?:to\s+)?(?:like|rate|review|subscribe|follow)|"
            r"like\s+and\s+subscribe\s+(?:to\s+earn|for\s+money)|"
            r"rate\s+(?:hotels?|restaurants?|places?|apps?)\s+(?:on\s+google|for\s+(?:money|cash|rs|₹))|"
            r"google\s+(?:maps?\s+)?reviews?\s+(?:job|task|for\s+money)|"
            r"youtube\s+(?:like|subscribe|review)\s+(?:job|task)|"
            r"part[\s-]time\s+task\s+job)\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Paid review, like, or subscribe task offers are a widespread scam that often leads to deposit demands.",
    },
    {
        "category": "Unrealistic offer",
        "severity": SEVERITY_CAUTION,
        "pattern": re.compile(
            r"\b(?:earn|make)\s+(?:unlimited|huge|massive|easy|fast|quick)\s+"
            r"(?:money|income|cash|salary)\b|"
            r"\b(?:get\s+rich\s+quick|easy\s+money|"
            r"high\s+pay(?:ing)?\s+(?:for\s+)?(?:little|no|simple|easy)\s+"
            r"(?:work|effort|experience))\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Unrealistic pay promises for little effort are a classic bait used in job scams.",
    },
    {
        "category": "Unrealistic offer",
        "severity": SEVERITY_CAUTION,
        "pattern": re.compile(
            r"\b(?:guaranteed\s+(?:job|income|earnings?|salary|placement|selection)|"
            r"(?:selection|job|placement)\s+is\s+guaranteed|"
            r"100%\s+job\s+guarantee|"
            r"no\s+experience\s+(?:needed|required|necessary)|"
            r"zero\s+experience\s+(?:needed|required)|"
            r"no\s+skills?\s+(?:needed|required)|"
            r"no\s+interview(?:\s+required|\s+needed)?|"
            r"without\s+(?:any\s+)?interview)\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Offers promising a guaranteed job, no interview, or no experience needed deserve extra checks.",
    },
    # ------------------------------------------------------------------
    # CAUTION: Pressure / urgency (SRS FR-16)
    # ------------------------------------------------------------------
    {
        "category": "Pressure",
        "severity": SEVERITY_CAUTION,
        "pattern": re.compile(
            r"\b(?:urgent(?:ly)?\s+(?:hiring|need|required|requirement|opening|vacancy)|"
            r"limited\s+(?:seats?|slots?|spots?|positions?|vacancies?|openings?)|"
            r"only\s+\d+\s+(?:seats?|slots?|spots?|positions?|vacancies?)\s+left)\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Scammers create urgency and scarcity so you apply before researching the company.",
    },
    {
        "category": "Pressure",
        "severity": SEVERITY_CAUTION,
        "pattern": re.compile(
            r"\b(?:apply\s+(?:today|immediately|asap|right\s+now)|"
            r"act\s+(?:now|fast|immediately)|"
            r"last\s+chance|hurry\s+up|"
            r"offer\s+expires?\s+(?:today|soon|in\s+\d+\s*(?:hours?|hrs?|minutes?|mins?))|"
            r"don'?t\s+miss\s+(?:out|this))\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Rushing you to respond right away leaves less time to verify whether the job is real.",
    },
    # ------------------------------------------------------------------
    # CAUTION: Suspicious contact channels (SRS FR-17)
    # ------------------------------------------------------------------
    {
        "category": "Suspicious contact",
        "severity": SEVERITY_CAUTION,
        "pattern": re.compile(
            r"\b[A-Za-z0-9._%+-]+@"
            r"(?:gmail|yahoo|hotmail|outlook|live|rediffmail|ymail|protonmail|aol|icloud)"
            r"\.(?:com|in|co\.in|co\.uk|net|org|me)\b",
            flags=re.IGNORECASE,
        ),
        "reason": "Recruiters using free personal email domains are harder to verify than official company addresses.",
    },
    {
        "category": "Suspicious contact",
        "severity": SEVERITY_CAUTION,
        "pattern": re.compile(
            r"\b(?:whatsapp|telegram)\s+only\b|"
            r"\bonly\s+(?:via|on|through)\s+(?:whatsapp|telegram)\b|"
            r"\b(?:contact|message|dm|chat|apply|send\s+(?:resume|cv|details))\s+"
            r"(?:only\s+)?(?:on|via|through)\s+(?:whatsapp|telegram)(?:\s+only)?\b|"
            r"\b(?:t\.me|wa\.me)/\S+",
            flags=re.IGNORECASE,
        ),
        "reason": "Hiring exclusively through WhatsApp or Telegram makes it harder to confirm who is contacting you.",
    },
]


def _strip_invisible_with_map(raw_text: str) -> tuple[str, list[int]]:
    """Strip zero-width evasion chars while mapping each index back to raw_text."""
    if not any(ch in INVISIBLE_CHARS for ch in raw_text):
        return raw_text, []
    chars: list[str] = []
    index_map: list[int] = []
    for idx, ch in enumerate(raw_text):
        if ch in INVISIBLE_CHARS:
            continue
        chars.append(ch)
        index_map.append(idx)
    return "".join(chars), index_map


def find_red_flags(raw_text: str) -> list[dict]:
    """Scan raw job posting text and return all matched red flags.

    Args:
        raw_text: The original text pasted by the user (before cleaning).

    Returns:
        A list of dicts sorted with Serious flags first, then by position.
        Each dict contains:
          - phrase   : exact text matched from raw_text
          - category : rule category name
          - severity : "Serious" or "Caution"
          - reason   : plain-English explanation
          - start    : starting character index in raw_text
          - end      : ending character index in raw_text
    """
    if not raw_text or not isinstance(raw_text, str):
        return []

    scan_text, index_map = _strip_invisible_with_map(raw_text)
    findings: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for rule in RED_FLAG_RULES:
        for match in rule["pattern"].finditer(scan_text):
            m_start, m_end = match.start(), match.end()
            while m_end > m_start and scan_text[m_end - 1].isspace():
                m_end -= 1
            while m_start < m_end and scan_text[m_start].isspace():
                m_start += 1
            # Trim trailing sentence punctuation on URL-like matches (e.g. t.me/abc).
            if rule["category"] == "Suspicious contact" and (
                "t.me/" in scan_text[m_start:m_end].lower()
                or "wa.me/" in scan_text[m_start:m_end].lower()
            ):
                while m_end > m_start and scan_text[m_end - 1] in TRAILING_PUNCT:
                    m_end -= 1
            if m_end <= m_start:
                continue

            norm_phrase = scan_text[m_start:m_end]
            dedupe_key = (norm_phrase.lower(), rule["category"])
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)

            if index_map:
                orig_start = index_map[m_start]
                orig_end = index_map[m_end - 1] + 1
            else:
                orig_start = m_start
                orig_end = m_end

            findings.append(
                {
                    "phrase": raw_text[orig_start:orig_end],
                    "category": rule["category"],
                    "severity": rule["severity"],
                    "reason": rule["reason"],
                    "start": orig_start,
                    "end": orig_end,
                }
            )

    # Sort Serious warnings before Caution warnings, then by appearance order.
    severity_rank = {SEVERITY_SERIOUS: 0, SEVERITY_CAUTION: 1}
    findings.sort(key=lambda item: (severity_rank.get(item["severity"], 9), item["start"]))
    return findings


def has_serious_flag(flags: list[dict]) -> bool:
    """Return True if at least one finding has Serious severity."""
    return any(flag.get("severity") == SEVERITY_SERIOUS for flag in flags)


def print_flags(flags: list[dict]) -> None:
    """Print detected red flags in a clean, readable format."""
    if not flags:
        print("No red flags detected.")
        return

    serious_count = sum(1 for f in flags if f["severity"] == SEVERITY_SERIOUS)
    caution_count = sum(1 for f in flags if f["severity"] == SEVERITY_CAUTION)
    print(f"Found {len(flags)} warning sign(s): {serious_count} Serious, {caution_count} Caution")
    print("-" * 68)
    for idx, flag in enumerate(flags, start=1):
        print(f"{idx}. [{flag['severity'].upper()}] {flag['category']} — \"{flag['phrase']}\"")
        print(f"   Reason: {flag['reason']}")
    print("-" * 68)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sample_text = " ".join(sys.argv[1:])
    else:
        sample_text = (
            "URGENT HIRING! Work from home and earn Rs 5000 per day with no experience needed. "
            "Only 5 seats left — apply today! Send your Aadhaar card, bank details and OTP "
            "along with a refundable registration fee of Rs 1500. "
            "Contact hr.careers99@gmail.com or message on WhatsApp only."
        )

    print("Scanning text:")
    print(f"  {sample_text}\n")
    detected = find_red_flags(sample_text)
    print_flags(detected)
