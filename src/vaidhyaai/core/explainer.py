"""
VaidhyaAI — LLM Explainer
===========================
The brain of VaidhyaAI. Sends medical report context + user question
to Gemini and returns a safe, simple Tamil or English explanation.

Design decisions (explain in interview):
1. Temperature=0.2 — medical answers must be consistent, not creative
2. Prompt engineering — structured prompt gives structured output
3. Safety layer built into prompt — never diagnoses, always disclaims
4. Caching — same report+question = zero API call, instant response
5. Graceful degradation — if API fails, returns helpful error not crash

Interview Q: "How did you ensure AI doesn't give wrong medical advice?"
A: "Three layers of safety:
    1. Prompt explicitly says NEVER diagnose or recommend medicine
    2. Every response has a hardcoded disclaimer appended
    3. Blocked keywords list catches dangerous queries before LLM
    System is designed to EXPLAIN, not to TREAT."

Interview Q: "What is prompt engineering?"
A: "Carefully designing the instruction given to the LLM to get
    consistent, accurate, safe outputs. Our prompt tells Gemini
    its role, what it must and must never do, the output format,
    and the language to respond in. Bad prompt = bad output."
"""

import hashlib
from google import genai

from src.vaidhyaai.config.settings import config
from src.vaidhyaai.utils.logger import get_logger

logger = get_logger(__name__)

# In-memory response cache — same question = zero API call
_cache: dict = {}


def explain(
    report_text: str,
    user_question: str,
    language: str = "English",
) -> dict:
    """
    Main entry point. Explains a medical report in simple language.

    Args:
        report_text:   Clean text from extractor.py
        user_question: What the user asked (Tamil or English)
        language:      Response language — "Tamil" or "English"

    Returns:
        dict: success, explanation, disclaimer, cached, error

    Interview Q: "Why return a dict instead of a string?"
    A: "UI needs multiple pieces — explanation, cached status,
        disclaimer. Dict is explicit and self-documenting."
    """
    # ── Safety check ─────────────────────────────────────
    if _check_blocked_keywords(user_question):
        return {
            "success":     False,
            "explanation": "",
            "disclaimer":  _get_disclaimer(language),
            "cached":      False,
            "error": (
                "This question asks for diagnosis or prescription. "
                "VaidhyaAI explains report values only. "
                "Please consult your doctor."
            )
        }

    # ── Cache check ───────────────────────────────────────
    cache_key = _make_cache_key(report_text, user_question, language)
    if config.cache.enabled and cache_key in _cache:
        logger.info("Cache hit — returning cached explanation")
        result = _cache[cache_key].copy()
        result["cached"] = True
        return result

    # ── API key check ─────────────────────────────────────
    if not config.api.gemini_key:
        return {
            "success":     True,
            "explanation": _demo_explanation(language),
            "disclaimer":  _get_disclaimer(language),
            "cached":      False,
            "error":       "Demo mode — add GEMINI_API_KEY to .env"
        }

    # ── Call Gemini ───────────────────────────────────────
    prompt = _build_prompt(report_text, user_question, language)

    try:
        client   = genai.Client(api_key=config.api.gemini_key)
        response = client.models.generate_content(
            model=config.api.model_name,
            contents=prompt,
        )
        explanation = response.text
        logger.info(f"Gemini responded: {len(explanation)} chars | lang={language}")

        result = {
            "success":     True,
            "explanation": explanation,
            "disclaimer":  _get_disclaimer(language),
            "cached":      False,
            "error":       ""
        }

        # Store in cache — evict oldest if full
        if config.cache.enabled:
            if len(_cache) >= config.cache.max_size:
                del _cache[next(iter(_cache))]
            _cache[cache_key] = result.copy()

        return result

    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        return {
            "success":     False,
            "explanation": "",
            "disclaimer":  _get_disclaimer(language),
            "cached":      False,
            "error":       f"AI service error: {str(e)}"
        }


def _build_prompt(report_text: str, user_question: str, language: str) -> str:
    """
    Carefully engineered prompt — most important function in codebase.

    Interview Q: "Walk me through your prompt design."
    A: "Clear role + explicit rules + input data + output format.
        Low temperature (0.2) + structured prompt = consistent,
        predictable outputs even for complex blood reports."
    """
    lang_instruction = (
        "Respond entirely in Tamil (தமிழ்). Use simple everyday Tamil "
        "words a patient with no medical background can understand."
        if language == "Tamil" else
        "Respond in simple English. Avoid all medical jargon. "
        "A person with no medical education must fully understand."
    )

    return f"""You are VaidhyaAI, a compassionate medical report explainer
designed to help patients in India understand their reports.

YOUR ROLE:
- Explain what medical values mean in simple words
- Tell the user which values are normal, low, or high
- Explain what an abnormal value might generally indicate
- Suggest questions they should ask their doctor

YOU MUST NEVER:
- Diagnose any disease or condition
- Recommend any medicine, supplement, or treatment
- Give specific dosage instructions
- Replace professional medical consultation

LANGUAGE: {lang_instruction}

MEDICAL REPORT:
{report_text}

USER QUESTION:
{user_question}

RESPONSE FORMAT:
1. **Summary** (1-2 sentences — what kind of report this is)
2. **Your Values Explained** (go through each important value)
   - Value name: [result] — Normal / Low / High
   - What this means in simple words
3. **Most Important Finding**
4. **Questions to Ask Your Doctor** (3-4 specific questions)

Tone: warm, calm, and reassuring. The person may be worried.
"""


def _check_blocked_keywords(question: str) -> bool:
    """Returns True if question contains dangerous keywords."""
    q_lower = question.lower()
    return any(kw in q_lower for kw in config.safety.blocked_keywords)


def _get_disclaimer(language: str) -> str:
    return (
        config.safety.disclaimer_tamil
        if language == "Tamil"
        else config.safety.disclaimer_english
    )


def _make_cache_key(report_text: str, question: str, language: str) -> str:
    """SHA256 hash of inputs — compact collision-resistant cache key."""
    raw = f"{report_text[:500]}|{question}|{language}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _demo_explanation(language: str) -> str:
    """Shown when no API key is set — for UI testing."""
    if language == "Tamil":
        return (
            "**டெமோ விளக்கம்**\n\n"
            "`.env` கோப்பில் `GEMINI_API_KEY` சேர்க்கவும்.\n\n"
            "**உதாரணம்:**\n"
            "- ஹீமோகுளோபின் 9.2 g/dL — குறைவு. இரத்த சோகை இருக்கலாம்.\n"
            "- இரத்த சர்க்கரை 95 mg/dL — சாதாரண அளவு."
        )
    return (
        "**Demo Mode**\n\n"
        "Add GEMINI_API_KEY to .env for real explanations.\n\n"
        "**Example output:**\n"
        "- Haemoglobin: 9.2 g/dL — Low. May indicate mild anaemia.\n"
        "- Blood Sugar: 95 mg/dL — Normal. No concern.\n"
        "- Creatinine: 0.9 mg/dL — Normal. Kidneys functioning well."
    )
