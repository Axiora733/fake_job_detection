"""
Phase 4: Streamlit web interface for the AI-Based Fake Job Detection System.

Run locally with:
    streamlit run app.py

Design & Privacy:
- Palette: Navy #1E3A5F, White #FFFFFF, Green #2E7D32, Red #C62828, Amber #B26A00.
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
    MAX_CHAR_COUNT,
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

# Verdict visual styles (color + soft container + dark text + icon).
VERDICT_STYLES = {
    VERDICT_GENUINE: {
        "color": "#2E7D32",
        "bg": "#E8F5E9",
        "text": "#1B5E20",
        "icon": "✅",
    },
    VERDICT_FAKE: {
        "color": "#C62828",
        "bg": "#FFEBEE",
        "text": "#8E0000",
        "icon": "🚨",
    },
    VERDICT_VERIFY: {
        "color": "#B26A00",
        "bg": "#FFF8E1",
        "text": "#5C3600",
        "icon": "⚠️",
    },
}

SAFETY_TIPS = [
    "Never pay a registration fee, security deposit, or training charge for a job.",
    "Never share OTPs, bank details, ATM PINs, or ID copies before a verified offer.",
    "Check the company's official website and verify the listing on their careers page.",
    "Watch out for recruiters using only free email addresses, WhatsApp, or Telegram.",
    "Be cautious of unrealistic pay promises or pressure to decide immediately.",
    "If you suspect fraud, stop replying and report the posting on the job site or official cybercrime portal.",
]


def inject_custom_css() -> None:
    """Apply calm, trustworthy navy/white styling on top of Streamlit components."""
    st.markdown(
        """
        <style>
            /* Page background and calm readable width */
            .stApp {
                background-color: #FFFFFF;
                color: #1A1C1E;
            }
            section[data-testid="stSidebar"] {
                background-color: #F8FAFC;
                border-right: 1px solid #E2E8F0;
            }
            .block-container {
                max-width: 840px;
                padding-top: 2rem;
                padding-bottom: 3rem;
            }

            /* Header banner */
            .app-header {
                border-left: 5px solid #1E3A5F;
                padding: 0.25rem 0 0.25rem 1rem;
                margin-bottom: 1.25rem;
            }
            .app-title {
                color: #1E3A5F;
                font-size: 2rem;
                font-weight: 700;
                margin: 0;
                line-height: 1.2;
            }
            .app-subtitle {
                color: #475569;
                font-size: 1rem;
                margin: 0.35rem 0 0 0;
            }
            .privacy-note {
                font-size: 0.85rem;
                color: #475569;
                background-color: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 0.55rem 0.85rem;
                margin-bottom: 1rem;
            }

            /* Primary button in navy */
            div.stButton > button[kind="primary"] {
                background-color: #1E3A5F;
                border-color: #1E3A5F;
                color: #FFFFFF;
                font-weight: 600;
                border-radius: 8px;
            }
            div.stButton > button[kind="primary"]:hover {
                background-color: #152B47;
                border-color: #152B47;
            }
            div.stButton > button[kind="secondary"] {
                border-radius: 8px;
                border-color: #CBD5E1;
                color: #1E3A5F;
                font-weight: 600;
            }

            /* Result card */
            .verdict-card {
                border-radius: 12px;
                padding: 1.15rem 1.25rem;
                margin: 1rem 0;
                border: 1px solid #CBD5E1;
                border-left-width: 6px;
            }
            .verdict-title {
                font-size: 1.35rem;
                font-weight: 700;
                margin: 0;
            }
            .verdict-meta {
                font-size: 0.95rem;
                margin: 0.35rem 0 0.5rem 0;
                font-weight: 600;
            }
            .verdict-explanation {
                font-size: 0.95rem;
                margin: 0;
                line-height: 1.45;
            }

            /* Custom color-matched confidence bar */
            .progress-track {
                width: 100%;
                height: 10px;
                background-color: rgba(0, 0, 0, 0.08);
                border-radius: 9999px;
                overflow: hidden;
                margin: 0.5rem 0 0.65rem 0;
            }
            .progress-fill {
                height: 100%;
                border-radius: 9999px;
            }

            /* Highlighted pasted text box */
            .highlighted-box {
                background-color: #F8FAFC;
                border: 1px solid #CBD5E1;
                border-radius: 10px;
                padding: 1rem 1.1rem;
                line-height: 1.7;
                font-size: 0.95rem;
                color: #1A1C1E;
                word-wrap: break-word;
            }
            mark.flag-serious {
                background-color: #FFEBEE;
                color: #8E0000;
                border-bottom: 2px solid #C62828;
                padding: 1px 4px;
                border-radius: 4px;
                font-weight: 600;
            }
            mark.flag-caution {
                background-color: #FFF8E1;
                color: #5C3600;
                border-bottom: 2px solid #B26A00;
                padding: 1px 4px;
                border-radius: 4px;
                font-weight: 600;
            }

            /* Individual warning sign row */
            .flag-item {
                border: 1px solid #E2E8F0;
                border-left-width: 4px;
                border-radius: 8px;
                padding: 0.7rem 0.95rem;
                margin-bottom: 0.55rem;
                background-color: #FFFFFF;
            }
            .flag-badge {
                display: inline-block;
                font-size: 0.75rem;
                font-weight: 700;
                padding: 2px 8px;
                border-radius: 9999px;
                margin-right: 0.45rem;
                text-transform: uppercase;
                letter-spacing: 0.3px;
            }
            .badge-serious {
                background-color: #FFEBEE;
                color: #8E0000;
            }
            .badge-caution {
                background-color: #FFF8E1;
                color: #5C3600;
            }
            .flag-phrase {
                font-weight: 700;
                color: #1A1C1E;
            }
            .flag-reason {
                margin: 0.25rem 0 0 0;
                color: #475569;
                font-size: 0.9rem;
            }

            /* Sidebar metric card */
            .metric-note {
                font-size: 0.85rem;
                color: #475569;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _load_cached_model(model_path_str: str, mtime_ns: int, file_size: int):
    """Cache the loaded model pipeline keyed by path, modification time, and size."""
    return load_model(model_path_str)


def get_cached_model() -> tuple[object | None, str | None]:
    """Return (model, error_message) without crashing on missing or corrupt files."""
    if not MODEL_PATH.is_file():
        return None, None
    try:
        stat = MODEL_PATH.stat()
        return _load_cached_model(str(MODEL_PATH), stat.st_mtime_ns, stat.st_size), None
    except Exception:
        return (
            None,
            "The saved model file could not be loaded (it may be corrupted or incompatible "
            "with the installed library versions). Please re-run `python3 src/train.py`.",
        )


def _format_count(value) -> str:
    """Safely format an integer count for display in the sidebar."""
    if isinstance(value, bool) or not isinstance(value, int):
        return "—"
    return f"{value:,}"


def render_sidebar() -> None:
    """Render sidebar with How It Works, real model metrics, and disclaimer."""
    with st.sidebar:
        st.markdown("### How It Works")
        st.markdown(
            "1. **Check & Clean:** Requires at least 30 words, removes HTML and extra spaces.\n"
            "2. **ML Classifier:** Uses TF-IDF (unigrams + bigrams) with a calibrated model.\n"
            "3. **Red Flag Rules:** Scans original text for fees, OTP/ID requests, pressure, and suspicious contacts.\n"
            "4. **Verdict:** Combines both signals—a serious red flag prevents a *Likely Genuine* label."
        )

        st.divider()
        st.markdown("### Model Metrics")
        metrics = load_metrics(METRICS_PATH)

        if metrics is None:
            st.info(
                "Pending training. Run `python3 src/train.py` after placing "
                "`data/fake_job_postings.csv` to view measured test metrics."
            )
            col1, col2, col3 = st.columns(3)
            col1.metric("Precision", "—")
            col2.metric("Recall", "—")
            col3.metric("F1-Score", "—")
        else:
            safe_model_name = escape(str(metrics["model_name"]))
            st.caption(f"Selected model: **{safe_model_name}**")
            st.caption("Measured on held-out test set (Fake class = 1):")
            col1, col2, col3 = st.columns(3)
            col1.metric("Precision", f"{float(metrics['precision']):.3f}")
            col2.metric("Recall", f"{float(metrics['recall']):.3f}")
            col3.metric("F1-Score", f"{float(metrics['f1']):.3f}")

            cm = metrics.get("confusion_matrix")
            if (
                isinstance(cm, list)
                and len(cm) == 2
                and all(isinstance(row, list) and len(row) == 2 for row in cm)
            ):
                tn, fp = cm[0]
                fn, tp = cm[1]
                st.markdown("**Confusion Matrix** *(Actual vs Predicted)*")
                st.markdown(
                    f"""
| | Pred Genuine | Pred Fake |
| :--- | :---: | :---: |
| **Actual Genuine** | {_format_count(tn)} | {_format_count(fp)} |
| **Actual Fake** | {_format_count(fn)} | {_format_count(tp)} |
                    """
                )
            safe_cal = escape(str(metrics.get("calibration_method", "—")))
            st.caption(
                f"Train / Test: {_format_count(metrics.get('train_size'))} / "
                f"{_format_count(metrics.get('test_size'))}  \n"
                f"Calibration: {safe_cal}"
            )

        st.divider()
        st.markdown("### Disclaimer")
        st.markdown(
            "<p class='metric-note'>"
            "This tool gives a quick second opinion only. It does <strong>not</strong> "
            "verify employers or provide legal advice. Because it is trained on the older, "
            "English-language EMSCAD dataset, new or regional scams may be missed. Always "
            "double-check directly on a company's official website."
            "</p>",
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
    """Display the verdict card, confidence bar, highlighted text, and warnings."""
    verdict = result["verdict"]
    style = VERDICT_STYLES[verdict]
    confidence_pct = int(round(result["confidence"] * 100))
    fake_pct = int(round(result["fake_probability"] * 100))

    st.markdown(
        f"""
        <div class="verdict-card" style="background-color:{style['bg']}; border-left-color:{style['color']};">
            <p class="verdict-title" style="color:{style['text']};">
                {style['icon']} {escape(verdict)}
            </p>
            <p class="verdict-meta" style="color:{style['text']};">
                {escape(result['confidence_label'])}: {confidence_pct}%
                &nbsp;·&nbsp; Probability of Fake: {fake_pct}%
            </p>
            <div class="progress-track">
                <div class="progress-fill" style="width:{confidence_pct}%; background-color:{style['color']};"></div>
            </div>
            <p class="verdict-explanation" style="color:{style['text']};">
                {escape(result['explanation'])}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Warning signs section
    flags = result["flags"]
    st.subheader("Warning Signs Found")
    if not flags:
        st.success("No rule-based red flags were detected in the text.")
    else:
        serious_count = sum(1 for f in flags if f["severity"] == SEVERITY_SERIOUS)
        caution_count = len(flags) - serious_count
        st.caption(
            f"{len(flags)} phrase(s) flagged — "
            f"**{serious_count} Serious**, **{caution_count} Caution**. "
            "Hover over a highlighted phrase to see the reason."
        )

        # Highlighted text box (already HTML-escaped by highlight_text_html)
        st.markdown(
            f"<div class='highlighted-box'>{result['highlighted_html']}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("")

        # Plain-English breakdown of each warning sign
        for flag in flags:
            is_serious = flag["severity"] == SEVERITY_SERIOUS
            border_color = "#C62828" if is_serious else "#B26A00"
            badge_class = "badge-serious" if is_serious else "badge-caution"
            severity_label = escape(flag["severity"])
            category_label = escape(flag["category"])
            phrase_label = escape(flag["phrase"])
            reason_label = escape(flag["reason"])

            st.markdown(
                f"""
                <div class="flag-item" style="border-left-color:{border_color};">
                    <span class="flag-badge {badge_class}">{severity_label}</span>
                    <span style="color:#475569; font-size:0.85rem; font-weight:600;">{category_label}</span>
                    &nbsp;—&nbsp;
                    <span class="flag-phrase">"{phrase_label}"</span>
                    <p class="flag-reason">{reason_label}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Safety tips shown on every result (SRS Risk table)
    st.subheader("Safety Tips Before You Apply")
    tips_markdown = "\n".join(f"- {tip}" for tip in SAFETY_TIPS)
    st.markdown(tips_markdown)


def main() -> None:
    st.set_page_config(
        page_title="AI-Based Fake Job Detection System",
        page_icon="🛡️",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    render_sidebar()

    # Initialise session state keys once.
    st.session_state.setdefault("job_text", "")
    st.session_state.setdefault("last_result", None)

    # Header
    st.markdown(
        """
        <div class="app-header">
            <h1 class="app-title">🛡️ Fake Job Detection System</h1>
            <p class="app-subtitle">
                Paste a job posting below to get a quick second opinion and spot common scam warning signs.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='privacy-note'>"
        "<strong>Privacy:</strong> Nothing you paste is stored, saved to disk, or logged. "
        "It stays only in this active session."
        "</div>",
        unsafe_allow_html=True,
    )

    # Show clear upfront warning if the trained model file is missing or corrupt.
    cached_model, model_error = get_cached_model()
    if model_error is not None:
        st.error(model_error)
    elif cached_model is None:
        st.warning(
            f"{MSG_MODEL_MISSING} Run `python3 src/train.py` after placing "
            "`data/fake_job_postings.csv` in the `data/` folder."
        )

    # Input area
    job_text = st.text_area(
        "Job posting text",
        key="job_text",
        height=240,
        max_chars=MAX_CHAR_COUNT,
        placeholder=(
            "Paste the full job title, company description, responsibilities, "
            f"requirements, and contact details here (minimum {MIN_WORD_COUNT} words)..."
        ),
    )

    words = count_words(job_text)
    if words == 0:
        st.caption(f"Minimum {MIN_WORD_COUNT} words required for analysis.")
    elif words < MIN_WORD_COUNT:
        st.caption(f"Word count: {words} / {MIN_WORD_COUNT} (paste a bit more for a reliable check).")
    else:
        st.caption(f"Word count: {words} words — ready to analyze.")

    # Action buttons row
    col_analyze, col_clear, col_spacer = st.columns([2, 1, 2])
    with col_analyze:
        analyze_clicked = st.button("Analyze Job", type="primary", use_container_width=True)
    with col_clear:
        st.button("Clear", type="secondary", use_container_width=True, on_click=_clear_all)
    with col_spacer:
        st.empty()

    # Sample buttons row
    st.caption("Want to try it out? Load a demonstration posting:")
    sample_col1, sample_col2 = st.columns(2)
    with sample_col1:
        st.button(
            "Load Genuine Sample",
            use_container_width=True,
            on_click=_set_job_text,
            args=(GENUINE_SAMPLE,),
        )
    with sample_col2:
        st.button(
            "Load Fake Sample",
            use_container_width=True,
            on_click=_set_job_text,
            args=(FAKE_SAMPLE,),
        )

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
