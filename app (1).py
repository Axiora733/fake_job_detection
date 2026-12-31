"""
Phase 4: Streamlit web interface for the AI-Based Fake Job Detection System.

Run locally with:
    streamlit run app.py

Design & Privacy (matched to JobShield Stitch design system):
- Typography: Source Sans 3 (headings/body/labels), Source Code Pro (metric values).
- Palette: Navy #1E3A5F, White #FFFFFF, Sidebar #F8FAFC, Borders #CBD5E1 / #E2E8F0,
  Genuine #2E7D32, Fake #C62828, Needs Verification #B26A00.
- Color is never the only signal: every verdict and warning pairs hue with an
  icon and plain-English label.
- Pasted text lives only in memory for the active session (never stored or logged).
- All pasted text is HTML-escaped inside highlight_text_html() before rendering.
"""

from html import escape
from pathlib import Path
import sys

import streamlit as st


# Ensure project root imports work smoothly under `streamlit run app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (
    METRICS_PATH,
    MIN_WORD_COUNT,
    MODEL_PATH,
    MSG_MODEL_MISSING,
    VERDICT_FAKE,
    VERDICT_GENUINE,
    VERDICT_VERIFY,
    count_words,
    load_metrics,
    load_model,
    predict_job,
)
from src.rules import SEVERITY_SERIOUS


# Demonstration samples from SRS Section 16 (invented for learning).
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

# Verdict visual styles matching Stitch design tokens (hue + soft container + dark text + icon).
VERDICT_STYLES = {
    VERDICT_GENUINE: {
        "color": "#2E7D32",
        "bg": "#E8F5E9",
        "text": "#1B5E20",
        "border": "#2E7D32",
        "badge_bg": "#2E7D32",
        "badge_text": "#FFFFFF",
        "badge_suffix": "Genuine Confidence",
        "icon_svg": (
            '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
            'stroke="#2E7D32" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="12" cy="12" r="9"/><path d="M8.5 12.5l2.5 2.5 4.5-5"/></svg>'
        ),
    },
    VERDICT_FAKE: {
        "color": "#C62828",
        "bg": "#FFEBEE",
        "text": "#8E0000",
        "border": "#C62828",
        "badge_bg": "#C62828",
        "badge_text": "#FFFFFF",
        "badge_suffix": "Fake Probability",
        "icon_svg": (
            '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
            'stroke="#C62828" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="12" cy="12" r="9"/><path d="M15 9l-6 6M9 9l6 6"/></svg>'
        ),
    },
    VERDICT_VERIFY: {
        "color": "#B26A00",
        "bg": "#FFF8E1",
        "text": "#5C3600",
        "border": "#B26A00",
        "badge_bg": "#B26A00",
        "badge_text": "#0E1011",
        "badge_suffix": "Fake Probability",
        "icon_svg": (
            '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
            'stroke="#B26A00" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M12 3l9.5 16.5H2.5L12 3z"/><path d="M12 10v4M12 17h.01"/></svg>'
        ),
    },
}

SAFETY_TIPS = [
    "Do not pay any fee or deposit to get a job.",
    "Never share an OTP, PIN or bank password.",
    "Check the vacancy on the company's official website.",
    "Confirm that the recruiter's email uses the company's domain.",
    "Do not send identity documents before verifying the employer.",
]

SHIELD_LOGO_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 2.5l7.5 3v6c0 4.8-3.2 9-7.5 10-4.3-1-7.5-5.2-7.5-10v-6l7.5-3z"/>'
    '<path d="M9 12l2 2 4-4"/></svg>'
)

WARNING_HEADER_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="#C62828" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="3" y="4" width="18" height="16" rx="3"/>'
    '<path d="M8 9h8M8 13h5M15 15l1.5 1.5L19 14"/></svg>'
)

SHIELD_CHECK_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="#1E3A5F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 2.5l7.5 3v6c0 4.8-3.2 9-7.5 10-4.3-1-7.5-5.2-7.5-10v-6l7.5-3z"/>'
    '<path d="M9 12l2 2 4-4"/></svg>'
)

TIP_CHECK_SVG = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="#2E7D32" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
    'style="flex-shrink:0; margin-top:2px;">'
    '<rect x="3" y="3" width="18" height="18" rx="4"/>'
    '<path d="M8 12.5l2.8 2.8L16.5 9.5"/></svg>'
)


def inject_custom_css() -> None:
    """Apply the JobShield Stitch design system on top of Streamlit components."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Source+Code+Pro:wght@500;600&family=Source+Sans+3:wght@400;600;700&display=swap');

            html, body, [class*="css"] {
                font-family: "Source Sans 3", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            }

            /* Page canvas and sidebar */
            .stApp {
                background-color: #FFFFFF;
                color: #1A1C1E;
            }
            section[data-testid="stSidebar"] {
                background-color: #F8FAFC;
                border-right: 1px solid #E2E8F0;
                width: 288px !important;
            }
            section[data-testid="stSidebar"] > div {
                padding-top: 1.5rem;
                padding-bottom: 1.5rem;
            }
            .block-container {
                max-width: 820px;
                padding-top: 2rem;
                padding-bottom: 3rem;
            }

            /* Brand block in sidebar */
            .brand-row {
                display: flex;
                align-items: center;
                gap: 0.75rem;
                padding-bottom: 1rem;
                margin-bottom: 1.15rem;
                border-bottom: 1px solid #E2E8F0;
            }
            .brand-icon {
                width: 38px;
                height: 38px;
                border-radius: 10px;
                background-color: #1E3A5F;
                display: flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
            }
            .brand-name {
                font-size: 1.05rem;
                font-weight: 700;
                color: #1E3A5F;
                line-height: 1.2;
                margin: 0;
            }
            .brand-sub {
                font-size: 0.78rem;
                color: #475569;
                margin: 0.1rem 0 0 0;
            }

            /* Sidebar sections & cards */
            .sidebar-heading {
                font-size: 0.95rem;
                font-weight: 700;
                color: #1A1C1E;
                margin: 0 0 0.65rem 0;
            }
            .sidebar-steps {
                padding-left: 1.1rem;
                margin: 0 0 1.25rem 0;
                font-size: 0.88rem;
                color: #475569;
                line-height: 1.5;
            }
            .sidebar-steps li {
                margin-bottom: 0.45rem;
            }
            .sidebar-card {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 12px;
                padding: 0.95rem 1rem;
                margin-bottom: 1rem;
            }
            .sidebar-card-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 0.45rem;
            }
            .sidebar-card-title {
                font-size: 0.92rem;
                font-weight: 700;
                color: #1E3A5F;
                margin: 0;
            }
            .pill-neutral {
                background-color: #F1F5F9;
                color: #475569;
                font-size: 0.7rem;
                font-weight: 600;
                padding: 2px 8px;
                border-radius: 9999px;
                border: 1px solid #E2E8F0;
            }
            .sidebar-card-note {
                font-size: 0.8rem;
                color: #475569;
                line-height: 1.4;
                margin: 0 0 0.65rem 0;
                padding-bottom: 0.65rem;
                border-bottom: 1px solid #E2E8F0;
            }
            .mono-code {
                font-family: "Source Code Pro", ui-monospace, SFMono-Regular, monospace;
                font-size: 0.78rem;
                color: #1E3A5F;
                font-weight: 500;
            }
            .metric-row {
                display: flex;
                justify-content: space-between;
                align-items: baseline;
                gap: 0.5rem;
                padding: 0.22rem 0;
                font-size: 0.83rem;
            }
            .metric-label {
                color: #475569;
            }
            .metric-value {
                font-family: "Source Code Pro", ui-monospace, SFMono-Regular, monospace;
                font-size: 0.8rem;
                font-weight: 600;
                color: #1A1C1E;
                text-align: right;
            }
            .cm-table {
                width: 100%;
                border-collapse: collapse;
                margin-top: 0.55rem;
                font-size: 0.76rem;
            }
            .cm-table th, .cm-table td {
                border: 1px solid #E2E8F0;
                padding: 0.25rem 0.35rem;
                text-align: center;
            }
            .cm-table th {
                background-color: #F8FAFC;
                color: #475569;
                font-weight: 600;
            }
            .cm-table td {
                font-family: "Source Code Pro", ui-monospace, SFMono-Regular, monospace;
                color: #1A1C1E;
            }
            .disclaimer-card {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 12px;
                padding: 0.85rem 0.95rem;
                margin-top: 1.5rem;
            }
            .disclaimer-title {
                font-size: 0.82rem;
                font-weight: 700;
                color: #1E3A5F;
                margin: 0 0 0.3rem 0;
            }
            .disclaimer-body {
                font-size: 0.8rem;
                color: #475569;
                line-height: 1.45;
                margin: 0;
            }

            /* Main page header */
            .page-title {
                color: #1E3A5F;
                font-size: 1.75rem;
                font-weight: 700;
                line-height: 2.25rem;
                letter-spacing: -0.3px;
                margin: 0 0 0.25rem 0;
            }
            .page-subtitle {
                color: #475569;
                font-size: 0.95rem;
                line-height: 1.45;
                margin: 0 0 1.25rem 0;
            }

            /* Bordered main workspace container for the input card */
            div[data-testid="stVerticalBlockBorderWrapper"] {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1 !important;
                border-radius: 12px !important;
                padding: 0.35rem 0.5rem 0.5rem 0.5rem !important;
            }
            .input-card-label {
                font-size: 0.95rem;
                font-weight: 700;
                color: #1A1C1E;
                margin: 0.35rem 0 0 0;
            }
            .word-count-right {
                text-align: right;
                font-size: 0.83rem;
                color: #475569;
                padding-top: 0.55rem;
            }

            /* Text area styling */
            div[data-testid="stTextArea"] textarea {
                border: 1px solid #CBD5E1;
                border-radius: 8px;
                background-color: #FFFFFF;
                color: #1A1C1E;
                font-size: 0.95rem;
                line-height: 1.5;
                padding: 0.85rem 1rem;
            }
            div[data-testid="stTextArea"] textarea:focus {
                border-color: #1E3A5F;
                box-shadow: 0 0 0 2px rgba(30, 58, 95, 0.16);
            }

            /* Buttons matching Stitch tokens */
            div.stButton > button[kind="primary"] {
                background-color: #1E3A5F;
                border: 1px solid #1E3A5F;
                color: #FFFFFF;
                font-weight: 600;
                font-size: 0.9rem;
                border-radius: 8px;
                padding: 0.45rem 1.15rem;
                transition: background-color 120ms ease-out;
            }
            div.stButton > button[kind="primary"]:hover {
                background-color: #152B47;
                border-color: #152B47;
            }
            div.stButton > button[kind="secondary"] {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                color: #1E3A5F;
                font-weight: 600;
                font-size: 0.84rem;
                border-radius: 8px;
                padding: 0.38rem 0.75rem;
                transition: background-color 120ms ease-out, border-color 120ms ease-out;
            }
            div.stButton > button[kind="secondary"]:hover {
                background-color: #F8FAFC;
                border-color: #94A3B8;
            }

            /* Verdict result card */
            .verdict-card {
                border-radius: 12px;
                padding: 1.25rem 1.4rem;
                margin: 1.25rem 0;
                border: 1px solid #CBD5E1;
            }
            .verdict-top {
                display: flex;
                align-items: flex-start;
                gap: 0.7rem;
                margin-bottom: 0.85rem;
            }
            .verdict-title {
                font-size: 1.3rem;
                font-weight: 700;
                margin: 0;
                line-height: 1.25;
            }
            .verdict-explanation {
                font-size: 0.93rem;
                margin: 0.25rem 0 0 0;
                line-height: 1.45;
            }
            .verdict-pill {
                display: inline-block;
                font-size: 0.8rem;
                font-weight: 700;
                padding: 0.25rem 0.8rem;
                border-radius: 9999px;
                margin: 0.15rem 0 0.85rem 0;
            }
            .confidence-label-row {
                display: flex;
                justify-content: space-between;
                font-size: 0.82rem;
                font-weight: 600;
                margin-bottom: 0.35rem;
            }
            .progress-track {
                width: 100%;
                height: 8px;
                background-color: rgba(255, 255, 255, 0.85);
                border: 1px solid rgba(0, 0, 0, 0.08);
                border-radius: 9999px;
                overflow: hidden;
            }
            .progress-fill {
                height: 100%;
                border-radius: 9999px;
            }

            /* White section cards (Warning signs & Safety tips) */
            .section-card {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 12px;
                padding: 1.25rem 1.4rem;
                margin: 1.25rem 0;
            }
            .section-card-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 0.5rem;
                padding-bottom: 0.85rem;
                margin-bottom: 0.95rem;
                border-bottom: 1px solid #E2E8F0;
            }
            .section-title-group {
                display: flex;
                align-items: center;
                gap: 0.55rem;
            }
            .section-title {
                font-size: 1.05rem;
                font-weight: 700;
                color: #1A1C1E;
                margin: 0;
            }
            .count-pill-fake {
                background-color: #FFEBEE;
                color: #8E0000;
                font-size: 0.76rem;
                font-weight: 700;
                padding: 0.22rem 0.7rem;
                border-radius: 9999px;
            }
            .count-pill-clean {
                background-color: #E8F5E9;
                color: #1B5E20;
                font-size: 0.76rem;
                font-weight: 700;
                padding: 0.22rem 0.7rem;
                border-radius: 9999px;
            }

            /* Highlighted pasted text box */
            .highlighted-intro {
                font-size: 0.88rem;
                color: #475569;
                margin: 0 0 0.5rem 0;
            }
            .highlighted-box {
                background-color: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 0.95rem 1.05rem;
                line-height: 1.75;
                font-size: 0.93rem;
                color: #1A1C1E;
                word-wrap: break-word;
                margin-bottom: 1rem;
            }
            mark.flag-serious {
                background-color: #FFEBEE;
                color: #8E0000;
                border-bottom: 2px solid #C62828;
                padding: 1px 4px;
                border-radius: 3px;
                font-weight: 600;
            }
            mark.flag-caution {
                background-color: #FFF8E1;
                color: #5C3600;
                border-bottom: 2px solid #B26A00;
                padding: 1px 4px;
                border-radius: 3px;
                font-weight: 600;
            }

            /* Individual warning sign row matching Stitch tinted cards */
            .flag-item {
                border-radius: 8px;
                padding: 0.85rem 1rem;
                margin-bottom: 0.6rem;
            }
            .flag-item:last-child {
                margin-bottom: 0;
            }
            .flag-item-serious {
                background-color: #FFEBEE;
                border: 1px solid rgba(198, 40, 40, 0.35);
            }
            .flag-item-caution {
                background-color: #FFF8E1;
                border: 1px solid rgba(178, 106, 0, 0.35);
            }
            .flag-item-top {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 0.75rem;
                margin-bottom: 0.25rem;
            }
            .flag-phrase {
                font-weight: 700;
                font-size: 0.95rem;
                color: #1A1C1E;
            }
            .flag-badges {
                display: flex;
                align-items: center;
                gap: 0.4rem;
                flex-shrink: 0;
            }
            .cat-pill {
                background-color: #FFFFFF;
                color: #475569;
                border: 1px solid #CBD5E1;
                font-size: 0.72rem;
                font-weight: 600;
                padding: 2px 8px;
                border-radius: 6px;
            }
            .sev-pill-serious {
                background-color: #C62828;
                color: #FFFFFF;
                font-size: 0.72rem;
                font-weight: 700;
                padding: 2px 9px;
                border-radius: 9999px;
            }
            .sev-pill-caution {
                background-color: #B26A00;
                color: #0E1011;
                font-size: 0.72rem;
                font-weight: 700;
                padding: 2px 9px;
                border-radius: 9999px;
            }
            .flag-reason {
                margin: 0;
                color: #475569;
                font-size: 0.88rem;
                line-height: 1.4;
            }

            /* Safety tips list */
            .tips-list {
                list-style: none;
                padding: 0;
                margin: 0;
            }
            .tips-list li {
                display: flex;
                align-items: flex-start;
                gap: 0.65rem;
                font-size: 0.92rem;
                color: #1A1C1E;
                line-height: 1.45;
                margin-bottom: 0.65rem;
            }
            .tips-list li:last-child {
                margin-bottom: 0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _load_cached_model(model_path_str: str):
    """Cache the loaded model pipeline once it exists on disk."""
    return load_model(model_path_str)


def get_cached_model():
    """Return the cached model pipeline; auto-download and train once if missing."""
    if not MODEL_PATH.is_file():
        try:
            with st.spinner(
                "First-time setup: downloading EMSCAD dataset and training model "
                "(this runs once and may take 1–2 minutes)..."
            ):
                from src.train import main as train_model

                train_model()
        except Exception as exc:
            st.error(f"Automatic model setup failed: {exc}")
            return None
    if not MODEL_PATH.is_file():
        return None
    return _load_cached_model(str(MODEL_PATH))


def render_sidebar() -> None:
    """Render the JobShield sidebar matching the Stitch design reference."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="brand-row">
                <div class="brand-icon">{SHIELD_LOGO_SVG}</div>
                <div>
                    <p class="brand-name">JobShield</p>
                    <p class="brand-sub">Scam Check Assistant</p>
                </div>
            </div>
            <p class="sidebar-heading">How it works</p>
            <ol class="sidebar-steps">
                <li>Paste the full job posting (at least {MIN_WORD_COUNT} words).</li>
                <li>Our text model compares it against known genuine and fake postings.</li>
                <li>Fixed scam rules highlight risky phrases and explain why in plain English.</li>
            </ol>
            """,
            unsafe_allow_html=True,
        )

        metrics = load_metrics(METRICS_PATH)
        if metrics is None:
            st.markdown(
                """
                <div class="sidebar-card">
                    <div class="sidebar-card-header">
                        <p class="sidebar-card-title">Model metrics</p>
                        <span class="pill-neutral">Test set</span>
                    </div>
                    <p class="sidebar-card-note">
                        Populated automatically from <span class="mono-code">models/metrics.joblib</span> after training.
                    </p>
                    <div class="metric-row">
                        <span class="metric-label">Selected model</span>
                        <span class="metric-value">Pending training</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Precision (Fake)</span>
                        <span class="metric-value">—</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Recall (Fake)</span>
                        <span class="metric-value">—</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">F1-score (Fake)</span>
                        <span class="metric-value">—</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Confusion matrix</span>
                        <span class="metric-value">Not yet run</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            cm = metrics.get("confusion_matrix")
            cm_html = ""
            if cm and len(cm) == 2:
                tn, fp = cm[0]
                fn, tp = cm[1]
                cm_html = (
                    '<table class="cm-table">'
                    "<thead><tr><th></th><th>Pred Real</th><th>Pred Fake</th></tr></thead>"
                    "<tbody>"
                    f"<tr><th>Actual Real</th><td>{tn:,}</td><td>{fp:,}</td></tr>"
                    f"<tr><th>Actual Fake</th><td>{fn:,}</td><td>{tp:,}</td></tr>"
                    "</tbody></table>"
                )
            st.markdown(
                f"""
                <div class="sidebar-card">
                    <div class="sidebar-card-header">
                        <p class="sidebar-card-title">Model metrics</p>
                        <span class="pill-neutral">Test set</span>
                    </div>
                    <p class="sidebar-card-note">
                        Measured on held-out test set (<span class="mono-code">{metrics.get('train_size', '—'):,}</span> train /
                        <span class="mono-code">{metrics.get('test_size', '—'):,}</span> test).
                    </p>
                    <div class="metric-row">
                        <span class="metric-label">Selected model</span>
                        <span class="metric-value">{escape(str(metrics['model_name']))}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Precision (Fake)</span>
                        <span class="metric-value">{metrics['precision']:.3f}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Recall (Fake)</span>
                        <span class="metric-value">{metrics['recall']:.3f}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">F1-score (Fake)</span>
                        <span class="metric-value">{metrics['f1']:.3f}</span>
                    </div>
                    {cm_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="disclaimer-card">
                <p class="disclaimer-title">ⓘ Disclaimer</p>
                <p class="disclaimer-body">
                    This tool gives an advisory second opinion. It does not verify employers or
                    replace your own checks. Pasted text is never saved or logged.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _set_job_text(text: str) -> None:
    """Button callback to update the text area safely before rerun."""
    st.session_state["job_text"] = text
    st.session_state["last_result"] = None


def _clear_all() -> None:
    """Button callback to clear pasted text and previous result."""
    st.session_state["job_text"] = ""
    st.session_state["last_result"] = None


def render_result(result: dict) -> None:
    """Display the verdict card, warning signs card, and safety tips card."""
    verdict = result["verdict"]
    style = VERDICT_STYLES[verdict]
    confidence_pct = int(round(result["confidence"] * 100))
    fake_pct = int(round(result["fake_probability"] * 100))

    if verdict == VERDICT_GENUINE:
        pill_text = f"{confidence_pct}% {style['badge_suffix']}"
    else:
        pill_text = f"{fake_pct}% {style['badge_suffix']}"

    st.markdown(
        f"""
        <div class="verdict-card" style="background-color:{style['bg']}; border-color:{style['border']};">
            <div class="verdict-top">
                <div style="flex-shrink:0; margin-top:2px;">{style['icon_svg']}</div>
                <div>
                    <p class="verdict-title" style="color:{style['text']};">{escape(verdict)}</p>
                    <p class="verdict-explanation" style="color:{style['text']};">{escape(result['explanation'])}</p>
                </div>
            </div>
            <span class="verdict-pill" style="background-color:{style['badge_bg']}; color:{style['badge_text']};">
                {escape(pill_text)}
            </span>
            <div class="confidence-label-row" style="color:{style['text']};">
                <span>Model confidence</span>
                <span>{confidence_pct}%</span>
            </div>
            <div class="progress-track">
                <div class="progress-fill" style="width:{confidence_pct}%; background-color:{style['color']};"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Warning signs card
    flags = result["flags"]
    if not flags:
        st.markdown(
            f"""
            <div class="section-card">
                <div class="section-card-header">
                    <div class="section-title-group">
                        {SHIELD_CHECK_SVG}
                        <p class="section-title">Warning signs found</p>
                    </div>
                    <span class="count-pill-clean">0 phrases flagged</span>
                </div>
                <p class="highlighted-intro" style="margin:0;">
                    No rule-based red flags were detected in the posting text.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        noun = "phrase" if len(flags) == 1 else "phrases"
        flag_items_html = []
        for flag in flags:
            is_serious = flag["severity"] == SEVERITY_SERIOUS
            item_cls = "flag-item-serious" if is_serious else "flag-item-caution"
            sev_cls = "sev-pill-serious" if is_serious else "sev-pill-caution"
            flag_items_html.append(
                f"""
                <div class="flag-item {item_cls}">
                    <div class="flag-item-top">
                        <span class="flag-phrase">"{escape(flag['phrase'])}"</span>
                        <div class="flag-badges">
                            <span class="cat-pill">{escape(flag['category'])}</span>
                            <span class="{sev_cls}">{escape(flag['severity'])}</span>
                        </div>
                    </div>
                    <p class="flag-reason">{escape(flag['reason'])}</p>
                </div>
                """
            )

        st.markdown(
            f"""
            <div class="section-card">
                <div class="section-card-header">
                    <div class="section-title-group">
                        {WARNING_HEADER_SVG}
                        <p class="section-title">Warning signs found</p>
                    </div>
                    <span class="count-pill-fake">{len(flags)} {noun} flagged</span>
                </div>
                <p class="highlighted-intro">Your posting with suspicious phrases highlighted:</p>
                <div class="highlighted-box">{result['highlighted_html']}</div>
                {"".join(flag_items_html)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Safety tips card
    tips_html = "".join(f"<li>{TIP_CHECK_SVG}<span>{escape(tip)}</span></li>" for tip in SAFETY_TIPS)
    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-card-header">
                <div class="section-title-group">
                    {SHIELD_CHECK_SVG}
                    <p class="section-title">Safety tips before you apply</p>
                </div>
            </div>
            <ul class="tips-list">{tips_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="JobShield — AI-Based Fake Job Detection System",
        page_icon="🛡️",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    cached_model = get_cached_model()
    render_sidebar()

    # Initialise session state keys once.
    st.session_state.setdefault("job_text", "")
    st.session_state.setdefault("last_result", None)

    # Page header
    st.markdown(
        """
        <h1 class="page-title">AI-Based Fake Job Detection System</h1>
        <p class="page-subtitle">
            Paste a job posting below to check for scam patterns, risky phrases, and warning signs in under five seconds.
        </p>
        """,
        unsafe_allow_html=True,
    )

    # Show clear upfront warning if the trained model file is still not ready.
    if cached_model is None:
        st.warning(
            f"{MSG_MODEL_MISSING} Run `python3 src/train.py` after placing "
            "`data/fake_job_postings.csv` in the `data/` folder."
        )

    # Input card matching Stitch layout
    with st.container(border=True):
        hdr_left, hdr_btn1, hdr_btn2 = st.columns([2.1, 1.15, 1.05])
        with hdr_left:
            st.markdown('<p class="input-card-label">Job posting text</p>', unsafe_allow_html=True)
        with hdr_btn1:
            st.button(
                "Try genuine sample",
                use_container_width=True,
                on_click=_set_job_text,
                args=(GENUINE_SAMPLE,),
            )
        with hdr_btn2:
            st.button(
                "Try fake sample",
                use_container_width=True,
                on_click=_set_job_text,
                args=(FAKE_SAMPLE,),
            )

        job_text = st.text_area(
            "Job posting text",
            key="job_text",
            height=190,
            label_visibility="collapsed",
            placeholder=(
                "Paste the full job title, company description, responsibilities, "
                f"requirements, and contact details here (minimum {MIN_WORD_COUNT} words)..."
            ),
        )

        words = count_words(job_text)
        btn_analyze, btn_clear, col_words = st.columns([1.15, 0.7, 2.35])
        with btn_analyze:
            analyze_clicked = st.button("Analyze Job", type="primary", use_container_width=True)
        with btn_clear:
            st.button("Clear", type="secondary", use_container_width=True, on_click=_clear_all)
        with col_words:
            word_label = f"{words} word" if words == 1 else f"{words} words"
            st.markdown(f'<p class="word-count-right">{word_label}</p>', unsafe_allow_html=True)

    # Run analysis when Analyze Job is clicked
    if analyze_clicked:
        with st.spinner("Analyzing job posting..."):
            result = predict_job(job_text, model=cached_model)
        st.session_state["last_result"] = result

    # Render latest result or friendly validation error
    last_result = st.session_state.get("last_result")
    if last_result is not None:
        if not last_result["ok"]:
            st.error(last_result["error"])
        else:
            render_result(last_result)


if __name__ == "__main__":
    main()
