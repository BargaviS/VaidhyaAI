"""
VaidhyaAI — Main Streamlit Application
========================================
Connects all pipeline components into one clean UI.
Anyone with a phone or laptop can use this via the public URL.

Flow:
User uploads report → validate → extract text → explain → display
"""

import streamlit as st
from src.vaidhyaai.config.settings import config
from src.vaidhyaai.utils.validator import validate_file, validate_question
from src.vaidhyaai.utils.rate_limiter import is_allowed, get_usage_stats
from src.vaidhyaai.core.extractor import extract
from src.vaidhyaai.core.chunker import chunk_text, get_chunk_stats
from src.vaidhyaai.core.explainer import explain

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="VaidhyaAI",
    page_icon="🏥",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ───────────────────────────────────────────
st.markdown("""
<style>
    .main { max-width: 720px; margin: auto; }
    .stButton > button {
        width: 100%;
        background-color: #1a7f5a;
        color: white;
        font-size: 1.1rem;
        padding: 0.6rem;
        border-radius: 8px;
        border: none;
    }
    .stButton > button:hover { background-color: #155f44; }
    .disclaimer-box {
        background: #fff8e1;
        border-left: 4px solid #f59e0b;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 12px 0;
        font-size: 0.9rem;
    }
    .success-box {
        background: #f0fdf4;
        border-left: 4px solid #22c55e;
        padding: 12px 16px;
        border-radius: 6px;
    }
</style>
""", unsafe_allow_html=True)


def get_user_ip() -> str:
    """Get user IP for rate limiting."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        ctx = get_script_run_ctx()
        if ctx:
            from streamlit.runtime import get_instance
            client = get_instance().get_client(ctx.session_id)
            if client:
                return client.request.remote_ip
    except Exception:
        pass
    return "unknown"


def main():
    # ── Header ───────────────────────────────────────────
    st.title("🏥 VaidhyaAI")
    st.markdown(
        "#### உங்கள் மருத்துவ அறிக்கையை புரிந்துகொள்ளுங்கள்\n"
        "*Understand your medical report in Tamil or English — instantly*"
    )

    # ── Disclaimer ────────────────────────────────────────
    st.markdown("""
    <div class="disclaimer-box">
    ⚠️ <strong>Important:</strong> VaidhyaAI explains medical terms in simple language.
    It does <strong>NOT</strong> diagnose diseases or recommend treatment.
    Always consult a qualified doctor for medical decisions.<br>
    <strong>தமிழ்:</strong> இது மருத்துவ ஆலோசனை அல்ல. மருத்துவரை அணுகவும்.
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Step 1: File upload ───────────────────────────────
    st.markdown("### 📄 Step 1 — Upload your medical report")
    uploaded_file = st.file_uploader(
        "Blood test, X-ray report, discharge summary — any report works",
        type=["pdf", "png", "jpg", "jpeg"],
        help="Maximum file size: 5MB"
    )

    # ── Step 2: Question ──────────────────────────────────
    st.markdown("### ❓ Step 2 — Ask your question")
    user_question = st.text_area(
        "Type in Tamil or English",
        placeholder=(
            "Examples:\n"
            "• What does my haemoglobin level mean?\n"
            "• என் இரத்த சர்க்கரை அளவு சரியாக உள்ளதா?\n"
            "• Which values are abnormal in my report?"
        ),
        height=120
    )

    # ── Step 3: Language ──────────────────────────────────
    st.markdown("### 🌐 Step 3 — Choose response language")
    language = st.radio(
        "Explain the report in:",
        ["English", "Tamil (தமிழ்)"],
        horizontal=True
    )
    response_lang = "Tamil" if "Tamil" in language else "English"

    st.divider()

    # ── Submit ────────────────────────────────────────────
    if st.button("🔍 Explain My Report", type="primary"):

        # Validate file
        file_check = validate_file(uploaded_file)
        if not file_check.is_valid:
            st.error(f"❌ {file_check.error}")
            return

        # Validate question
        q_check = validate_question(user_question)
        if not q_check.is_valid:
            st.error(f"❌ {q_check.error}")
            return

        # Rate limit check
        user_ip = get_user_ip()
        allowed, rate_msg = is_allowed(user_ip)
        if not allowed:
            st.error(f"🚫 {rate_msg}")
            return

        # ── Pipeline ──────────────────────────────────────
        with st.spinner("Reading your report..."):
            extraction = extract(uploaded_file)

        if not extraction.success:
            st.error(f"❌ Could not read file: {extraction.error}")
            return

        st.caption(
            f"✅ Report read — {extraction.char_count} characters extracted"
        )

        with st.spinner("Preparing AI explanation..."):
            result = explain(
                report_text=extraction.text,
                user_question=user_question,
                language=response_lang,
            )

        if not result["success"]:
            st.error(f"❌ {result['error']}")
            return

        # ── Display results ───────────────────────────────
        st.success("✅ Explanation ready!")

        if result.get("cached"):
            st.caption("⚡ Instant response from cache")

        st.markdown("---")
        st.markdown("### 📋 Your Explanation")
        st.markdown(
            f'<div class="success-box">{result["explanation"]}</div>',
            unsafe_allow_html=True
        )

        st.markdown("---")
        st.markdown("### 💬 Questions to Ask Your Doctor")
        st.info(
            "Based on your report, consider asking:\n\n"
            "1. Is this value a concern for my age and health history?\n"
            "2. Do I need to repeat this test? When?\n"
            "3. Should I change my diet or lifestyle?\n"
            "4. Do I need any medication or further tests?"
        )

        st.markdown("---")
        st.markdown(
            f'<div class="disclaimer-box">{result["disclaimer"]}</div>',
            unsafe_allow_html=True
        )
        st.caption(f"ℹ️ {rate_msg}")

    # ── Sidebar: monitoring ───────────────────────────────
    with st.sidebar:
        st.markdown("### 📊 Usage Today")
        stats = get_usage_stats()
        st.metric("Users Today", stats["total_users_today"])
        st.metric("Requests Today", stats["total_requests_today"])
        st.caption(f"Date: {stats['date']}")
        st.divider()
        st.markdown(
            "**VaidhyaAI v1.0**\n\n"
            "Built by Bargavi S\n"
            "B.Tech AI & DS '26\n\n"
            "[GitHub](https://github.com/BargaviS/VaidhyaAI)"
        )


if __name__ == "__main__":
    main()
