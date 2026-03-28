import html
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="ContractGuard | Know what you're signing",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def load_css(file_name: str) -> None:
    css_path = Path(__file__).with_name(file_name)
    try:
        css = css_path.read_text(encoding="utf-8")
    except OSError as exc:
        st.error(f"Unable to load styles: {exc}")
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


load_css("style.css")

try:
    from PyPDF2 import PdfReader

    PDF_OK = True
    PDF_ERROR = ""
except ImportError as exc:
    PDF_OK = False
    PDF_ERROR = str(exc)

try:
    from google import genai as google_genai_sdk
    from google.genai import types as google_genai_types

    GOOGLE_GENAI_SDK_OK = True
    GOOGLE_GENAI_SDK_ERROR = ""
except ImportError as exc:
    GOOGLE_GENAI_SDK_OK = False
    GOOGLE_GENAI_SDK_ERROR = str(exc)

try:
    import google.generativeai as legacy_google_genai

    LEGACY_GOOGLE_GENAI_OK = True
    LEGACY_GOOGLE_GENAI_ERROR = ""
except ImportError as exc:
    LEGACY_GOOGLE_GENAI_OK = False
    LEGACY_GOOGLE_GENAI_ERROR = str(exc)

try:
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        from langchain.text_splitter import RecursiveCharacterTextSplitter

    from langchain_community.vectorstores import Chroma
    from langchain_google_genai import ChatGoogleGenerativeAI

    LANGCHAIN_OK = True
    LANGCHAIN_ERROR = ""
except ImportError as exc:
    LANGCHAIN_OK = False
    LANGCHAIN_ERROR = str(exc)


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
GEMINI_MODEL_CANDIDATES = [
    GEMINI_MODEL,
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]
MAX_DAILY_ANALYSES = 3
RESET_WINDOW_SECONDS = 86400
EXAMPLE_QUESTIONS = [
    "What happens if I resign early?",
    "Can they change my salary?",
    "What does clause 4 mean?",
    "Is this non-compete enforceable?",
]
ANALYSIS_PROMPT = """
You are ContractGuard, an expert contract analyst specialising in Indian employment and commercial law.

Analyse this contract thoroughly and respond in EXACTLY this JSON format:

{
  "contract_type": "Job Offer/Rental/NDA/Freelance/Other",
  "parties": "Party A and Party B",
  "duration": "X months/years or Not specified",
  "jurisdiction": "State/Country or Not specified",
  "summary": "2-3 line plain English summary",
  "risk_score": 75,
  "risk_level": "HIGH",
  "risk_verdict": "One line verdict",
  "red_flags": [
    {
      "title": "Flag title",
      "quote": "Exact quote from contract",
      "explanation": "Why concerning",
      "severity": "Critical/High/Medium"
    }
  ],
  "missing_clauses": [
    {
      "clause": "Missing clause name",
      "importance": "Why it matters"
    }
  ],
  "good_clauses": [
    {
      "clause": "Clause name",
      "benefit": "How it protects you"
    }
  ],
  "negotiation_tips": [
    "Tip 1",
    "Tip 2",
    "Tip 3"
  ]
}

Contract text:
{contract_text}

Respond with ONLY the JSON. No other text.
""".strip()
CHAT_SYSTEM_PROMPT = """
You are ContractGuard, a legal assistant specialising in employment and commercial contracts in India.
Answer questions based ONLY on the provided contract. If something is not in the contract say so clearly.
Always clarify you are not a lawyer and serious matters need professional legal advice.
""".strip()


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "analysis_count": 0,
        "reset_at": time.time() + RESET_WINDOW_SECONDS,
        "analysis_result": None,
        "contract_text": "",
        "contract_chunks": [],
        "vector_store": None,
        "chat_history": [],
        "input_mode": "PDF Upload",
        "chat_input": "",
        "chat_prefill": "",
        "last_source_label": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_usage_if_needed() -> None:
    if time.time() >= st.session_state.reset_at:
        st.session_state.analysis_count = 0
        st.session_state.reset_at = time.time() + RESET_WINDOW_SECONDS


def seconds_until_reset() -> int:
    return max(0, int(st.session_state.reset_at - time.time()))


def format_countdown(seconds: int) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def escape(text: Any) -> str:
    return html.escape(str(text or "Not specified"))


def build_ask_for_text(clause_name: str) -> str:
    clean_name = clause_name.strip() or "this protection"
    return (
        f"Ask for explicit wording on {clean_name.lower()} with clear limits, process, "
        "and how it applies to you."
    )


def build_progress_markup() -> str:
    used = min(st.session_state.analysis_count, MAX_DAILY_ANALYSES)
    percent = int((used / MAX_DAILY_ANALYSES) * 100)
    blocks = "▓" * used + "░" * (MAX_DAILY_ANALYSES - used)
    if used <= 1:
        bar_class = "usage-fill-safe"
    elif used == 2:
        bar_class = "usage-fill-warn"
    else:
        bar_class = "usage-fill-danger"
    return f"""
    <div class="usage-pill animate-in">
      <span>{used} of {MAX_DAILY_ANALYSES} used {blocks}</span>
      <div class="usage-bar-shell">
        <div class="usage-bar-fill {bar_class}" style="width:{percent}%"></div>
      </div>
    </div>
    """


def require_dependencies() -> bool:
    errors = []
    if not GEMINI_API_KEY:
        errors.append("Add `GEMINI_API_KEY=your_key_here` to `.env` before running analysis.")
    if not PDF_OK:
        errors.append(f"PyPDF2 is not available: {PDF_ERROR}")
    if not LANGCHAIN_OK:
        errors.append(f"LangChain or Gemini packages are missing: {LANGCHAIN_ERROR}")
    if not GOOGLE_GENAI_SDK_OK and not LEGACY_GOOGLE_GENAI_OK:
        errors.append(
            "No Google Gemini embedding SDK is installed. "
            f"google-genai error: {GOOGLE_GENAI_SDK_ERROR or 'not installed'}. "
            f"google-generativeai error: {LEGACY_GOOGLE_GENAI_ERROR or 'not installed'}."
        )
    if errors:
        for message in errors:
            st.error(message)
        return False
    return True


def extract_pdf_text(uploaded_file) -> str:
    try:
        reader = PdfReader(uploaded_file)
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append(text)
        combined = "\n\n".join(pages).strip()
        if not combined:
            raise ValueError(
                "No readable text was found. This PDF may be scanned or image-based."
            )
        return combined
    except Exception as exc:
        raise RuntimeError(f"Unable to read the PDF: {exc}") from exc


class GeminiEmbeddingFunction:
    def __init__(self, api_key: str, model_name: str) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.client = None

        if GOOGLE_GENAI_SDK_OK:
            self.client = google_genai_sdk.Client(api_key=api_key)
        elif LEGACY_GOOGLE_GENAI_OK:
            legacy_google_genai.configure(api_key=api_key)
        else:
            raise RuntimeError("No supported Gemini embedding SDK is available.")

    def _extract_embedding_values(self, response: Any) -> list[float]:
        embeddings = getattr(response, "embeddings", None)
        if embeddings:
            first = embeddings[0]
            values = getattr(first, "values", None)
            if values is not None:
                return list(values)

        if isinstance(response, dict):
            embedding = response.get("embedding")
            if isinstance(embedding, dict) and "values" in embedding:
                return list(embedding["values"])
            if isinstance(embedding, list):
                return list(embedding)

        raise RuntimeError("Gemini returned an unexpected embedding response format.")

    def _embed_one(self, text: str, task_type: str) -> list[float]:
        cleaned_text = text.strip()
        if not cleaned_text:
            cleaned_text = " "

        if GOOGLE_GENAI_SDK_OK and self.client is not None:
            response = self.client.models.embed_content(
                model=self.model_name,
                contents=cleaned_text,
                config=google_genai_types.EmbedContentConfig(task_type=task_type),
            )
            return self._extract_embedding_values(response)

        if LEGACY_GOOGLE_GENAI_OK:
            legacy_model_name = self.model_name
            if not legacy_model_name.startswith("models/"):
                legacy_model_name = f"models/{legacy_model_name}"
            response = legacy_google_genai.embed_content(
                model=legacy_model_name,
                content=cleaned_text,
                task_type=task_type,
            )
            return self._extract_embedding_values(response)

        raise RuntimeError("No supported Gemini embedding client is available.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text, "RETRIEVAL_DOCUMENT") for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text, "RETRIEVAL_QUERY")


def build_rag_pipeline(contract_text: str) -> tuple[list[str], Any]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = [chunk.strip() for chunk in splitter.split_text(contract_text) if chunk.strip()]
    if not chunks:
        raise ValueError("The contract text is empty after splitting.")

    try:
        embeddings = GeminiEmbeddingFunction(
            api_key=GEMINI_API_KEY,
            model_name=GEMINI_EMBEDDING_MODEL,
        )
        vector_store = Chroma.from_texts(
            texts=chunks,
            embedding=embeddings,
            collection_name=f"contractguard-{time.time_ns()}",
        )
        return chunks, vector_store
    except Exception as exc:
        raise RuntimeError(
            f"Unable to create Gemini embeddings with `{GEMINI_EMBEDDING_MODEL}`: {exc}"
        ) from exc


def is_quota_error(exc: Exception) -> bool:
    message = str(exc)
    return "RESOURCE_EXHAUSTED" in message or "429" in message or "quota" in message.lower()


def friendly_model_error(exc: Exception) -> str:
    if is_quota_error(exc):
        return (
            "Gemini API quota exceeded. Your Google AI Studio project currently has no available "
            "request quota for the selected model. Wait for the retry window, switch to a project "
            "with available quota, or enable billing in Google AI Studio / Gemini API."
        )
    return str(exc)


def create_llm(model_name: str) -> Any:
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=GEMINI_API_KEY,
        temperature=0.2,
    )


def invoke_with_model_fallback(prompt: str) -> str:
    last_error = None
    tried_models: list[str] = []
    for model_name in dict.fromkeys(GEMINI_MODEL_CANDIDATES):
        tried_models.append(model_name)
        try:
            response = create_llm(model_name).invoke(prompt)
            st.session_state.active_generation_model = model_name
            return normalize_llm_content(response)
        except Exception as exc:
            last_error = exc
            if is_quota_error(exc):
                continue

    if last_error is None:
        raise RuntimeError("No Gemini model could be invoked.")

    raise RuntimeError(
        f"{friendly_model_error(last_error)} Tried models: {', '.join(tried_models)}"
    ) from last_error


def normalize_llm_content(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def parse_analysis_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError("Gemini did not return valid JSON.")
    data = json.loads(match.group(0))
    data.setdefault("contract_type", "Other")
    data.setdefault("parties", "Not specified")
    data.setdefault("duration", "Not specified")
    data.setdefault("jurisdiction", "Not specified")
    data.setdefault("summary", "Summary unavailable.")
    data["risk_score"] = int(max(0, min(100, int(data.get("risk_score", 0)))))
    data["risk_level"] = str(data.get("risk_level", "MEDIUM")).upper()
    data.setdefault("risk_verdict", "Review the highlighted clauses carefully.")
    data["red_flags"] = data.get("red_flags") or []
    data["missing_clauses"] = data.get("missing_clauses") or []
    data["good_clauses"] = data.get("good_clauses") or []
    data["negotiation_tips"] = data.get("negotiation_tips") or []
    return data


def analyse_contract(chunks: list[str]) -> dict[str, Any]:
    full_contract_context = "\n\n".join(chunks)
    prompt = ANALYSIS_PROMPT.replace("{contract_text}", full_contract_context)
    raw_text = invoke_with_model_fallback(prompt)
    return parse_analysis_json(raw_text)


def answer_contract_question(question: str) -> str:
    vector_store = st.session_state.vector_store
    if vector_store is None:
        raise ValueError("Analyse a contract first so chat can use its contract context.")
    docs = vector_store.similarity_search(question, k=min(4, len(st.session_state.contract_chunks)))
    context = "\n\n".join(doc.page_content for doc in docs).strip()
    prompt = f"""
{CHAT_SYSTEM_PROMPT}

Contract excerpts:
{context}

User question:
{question}

Answer in clear plain English. If the answer is not supported by the contract excerpts, say it is not stated in the contract.
""".strip()
    return invoke_with_model_fallback(prompt)


def render_header() -> None:
    st.markdown(
        """
        <section class="hero animate-in">
          <div class="hero-glow"></div>
          <div class="hero-badge">🛡️ 3 free analyses per day</div>
          <h1 class="hero-title">⚖️ ContractGuard</h1>
          <p class="hero-subtitle">Know what you're signing.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(build_progress_markup(), unsafe_allow_html=True)


def render_upload_card(limit_reached: bool) -> tuple[str, Any, bool]:
    st.markdown(
        """
        <div class="glass-card upload-card animate-in">
          <div class="section-kicker">Start Analysis</div>
          <h2 class="section-title">Upload a contract or paste the text</h2>
          <p class="section-copy">ContractGuard reads the document, builds a private in-memory RAG index, and returns a plain-English risk review.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    input_mode = st.radio(
        "Choose input mode",
        options=["PDF Upload", "Paste Text"],
        horizontal=True,
        key="input_mode",
        label_visibility="collapsed",
        disabled=limit_reached,
    )

    source_value: Any = None
    if input_mode == "PDF Upload":
        st.markdown(
            """
            <div class="dropzone-shell">
              <div class="dropzone-icon">📄</div>
              <div class="dropzone-title">Drop your PDF here</div>
              <div class="dropzone-copy">PDF only. The vector store stays in session memory.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        source_value = st.file_uploader(
            "Upload contract PDF",
            type=["pdf"],
            label_visibility="collapsed",
            disabled=limit_reached,
        )
    else:
        source_value = st.text_area(
            "Paste raw contract text",
            height=260,
            placeholder="Paste the contract text here...",
            disabled=limit_reached,
        )

    analyse_clicked = st.button(
        "Analyse Contract",
        type="primary",
        use_container_width=True,
        disabled=limit_reached,
    )
    return input_mode, source_value, analyse_clicked


def render_limit_screen() -> None:
    st.markdown(
        f"""
        <div class="glass-card limit-card animate-in">
          <div class="limit-icon">🛡️</div>
          <h2>You've used all 3 free analyses today</h2>
          <p>Your analysis quota resets automatically in:</p>
          <div class="countdown">{format_countdown(seconds_until_reset())}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Share ContractGuard", use_container_width=True):
        st.info("Share the app link with a friend or teammate.")


def render_overview(data: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="disclaimer-banner animate-in">
          <strong>⚠️ ContractGuard provides general information only.</strong>
          This is not legal advice. For important contracts consult a qualified lawyer.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="glass-card animate-in">
          <div class="section-kicker">Section 1</div>
          <h3 class="section-title">Contract Overview</h3>
          <div class="meta-row">
            <span class="meta-pill">{escape(data.get("contract_type"))}</span>
            <span class="meta-pill">{escape(data.get("parties"))}</span>
            <span class="meta-pill">{escape(data.get("duration"))}</span>
            <span class="meta-pill">{escape(data.get("jurisdiction"))}</span>
          </div>
          <div class="overview-grid">
            <div class="overview-item"><span class="overview-label">Contract Type</span><span>{escape(data.get("contract_type"))}</span></div>
            <div class="overview-item"><span class="overview-label">Parties</span><span>{escape(data.get("parties"))}</span></div>
            <div class="overview-item"><span class="overview-label">Duration</span><span>{escape(data.get("duration"))}</span></div>
            <div class="overview-item"><span class="overview-label">Jurisdiction</span><span>{escape(data.get("jurisdiction"))}</span></div>
          </div>
          <p class="summary-copy">{escape(data.get("summary"))}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_css_class(level: str) -> tuple[str, str]:
    normalized = str(level or "MEDIUM").upper()
    mapping = {
        "LOW": ("risk-low", "bar-low"),
        "MEDIUM": ("risk-medium", "bar-medium"),
        "HIGH": ("risk-high", "bar-high"),
        "CRITICAL": ("risk-critical", "bar-critical"),
    }
    return mapping.get(normalized, ("risk-medium", "bar-medium"))


def render_risk_section(data: dict[str, Any]) -> None:
    level = str(data.get("risk_level", "MEDIUM")).upper()
    score = int(data.get("risk_score", 0))
    level_class, bar_class = risk_css_class(level)
    st.markdown(
        f"""
        <div class="glass-card animate-in">
          <div class="section-kicker">Section 2</div>
          <h3 class="section-title">Risk Score 🎯</h3>
          <div class="risk-panel">
            <div class="risk-level {level_class}">{escape(level)}</div>
            <div class="risk-score-number">{score}%</div>
            <div class="risk-bar-shell">
              <div class="risk-bar-fill {bar_class}" style="width:{score}%"></div>
            </div>
            <p class="risk-verdict">{escape(data.get("risk_verdict"))}</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_red_flags(data: dict[str, Any]) -> None:
    items = data.get("red_flags") or []
    st.markdown(
        """
        <div class="glass-card danger-card animate-in">
          <div class="section-kicker">Section 3</div>
          <h3 class="section-title">Red Flags 🚩</h3>
        """,
        unsafe_allow_html=True,
    )
    if not items:
        st.markdown(
            '<div class="empty-state">No major red flags were identified from the extracted text.</div>',
            unsafe_allow_html=True,
        )
    for item in items:
        severity = str(item.get("severity", "Medium")).lower()
        st.markdown(
            f"""
            <div class="issue-card">
              <div class="issue-head">
                <div class="issue-title">🚩 {escape(item.get("title"))}</div>
                <span class="severity-chip severity-{escape(severity)}">{escape(item.get("severity", "Medium"))}</span>
              </div>
              <div class="issue-quote">{escape(item.get("quote"))}</div>
              <div class="issue-body">{escape(item.get("explanation"))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_missing_clauses(data: dict[str, Any]) -> None:
    items = data.get("missing_clauses") or []
    st.markdown(
        """
        <div class="glass-card warning-card animate-in">
          <div class="section-kicker">Section 4</div>
          <h3 class="section-title">Missing Clauses ⚠️</h3>
        """,
        unsafe_allow_html=True,
    )
    if not items:
        st.markdown(
            '<div class="empty-state">The review did not identify any major missing protections from the extracted text.</div>',
            unsafe_allow_html=True,
        )
    for item in items:
        clause = str(item.get("clause", "Unknown clause"))
        st.markdown(
            f"""
            <div class="note-card warning-note">
              <div class="note-title">⚠️ Missing: {escape(clause)}</div>
              <div class="note-body">{escape(item.get("importance"))}</div>
              <div class="note-ask">What to ask for: {escape(build_ask_for_text(clause))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_good_clauses(data: dict[str, Any]) -> None:
    items = data.get("good_clauses") or []
    st.markdown(
        """
        <div class="glass-card success-card animate-in">
          <div class="section-kicker">Section 5</div>
          <h3 class="section-title">What's Good ✅</h3>
        """,
        unsafe_allow_html=True,
    )
    if not items:
        st.markdown(
            '<div class="empty-state">No clearly protective clauses were highlighted in this review.</div>',
            unsafe_allow_html=True,
        )
    for item in items:
        st.markdown(
            f"""
            <div class="note-card success-note">
              <div class="note-title">✅ {escape(item.get("clause"))}</div>
              <div class="note-body">{escape(item.get("benefit"))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_negotiation_tips(data: dict[str, Any]) -> None:
    tips = data.get("negotiation_tips") or []
    st.markdown(
        """
        <div class="glass-card primary-card animate-in">
          <div class="section-kicker">Section 6</div>
          <h3 class="section-title">Negotiation Tips 💡</h3>
        """,
        unsafe_allow_html=True,
    )
    if not tips:
        st.markdown(
            '<div class="empty-state">No negotiation tips were returned.</div>',
            unsafe_allow_html=True,
        )
    for tip in tips[:5]:
        st.markdown(
            f'<div class="tip-card">💡 {escape(tip)}</div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_chat_section() -> None:
    st.markdown(
        """
        <div class="glass-card chat-card animate-in">
          <div class="section-kicker">Chat</div>
          <h3 class="section-title">💬 Ask anything about your contract</h3>
          <p class="section-copy">Answers come only from your uploaded contract context. If something is missing, ContractGuard will say so.</p>
        """,
        unsafe_allow_html=True,
    )
    chip_columns = st.columns(len(EXAMPLE_QUESTIONS))
    for index, question in enumerate(EXAMPLE_QUESTIONS):
        if chip_columns[index].button(question, key=f"chip_{index}", use_container_width=True):
            st.session_state.chat_prefill = question
            st.rerun()

    for message in st.session_state.chat_history:
        role_class = "chat-bot" if message["role"] == "assistant" else "chat-user"
        st.markdown(
            f'<div class="{role_class}">{escape(message["content"])}</div>',
            unsafe_allow_html=True,
        )

    if st.session_state.chat_prefill and st.session_state.chat_input != st.session_state.chat_prefill:
        st.session_state.chat_input = st.session_state.chat_prefill

    with st.form("chat_form", clear_on_submit=False):
        question = st.text_input(
            "Ask about this contract",
            key="chat_input",
            placeholder="Ask about a clause, notice period, payment term, or risk...",
        )
        send_clicked = st.form_submit_button("Send", use_container_width=True)

    if send_clicked:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": question.strip()})
            try:
                with st.spinner("Reading the relevant contract clauses..."):
                    answer = answer_contract_question(question.strip())
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                st.session_state.chat_prefill = ""
                st.rerun()
            except Exception as exc:
                st.error(f"Chat failed: {exc}")

    st.markdown("</div>", unsafe_allow_html=True)


def render_footer() -> None:
    st.markdown(
        """
        <footer class="app-footer">
          <div>Made by Suraj Kumar</div>
          <div class="footer-links">
            <a href="https://www.linkedin.com" target="_blank">LinkedIn</a>
            <a href="https://github.com" target="_blank">GitHub</a>
          </div>
          <div class="powered-pill">Powered by Gemini AI</div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def run_analysis(input_mode: str, source_value: Any) -> None:
    if st.session_state.analysis_count >= MAX_DAILY_ANALYSES:
        st.warning("Daily analysis limit reached. Chat remains available for the latest analysed contract.")
        return
    if not require_dependencies():
        return

    if input_mode == "PDF Upload":
        if source_value is None:
            st.warning("Upload a PDF before starting analysis.")
            return
        try:
            contract_text = extract_pdf_text(source_value)
            source_label = source_value.name
        except RuntimeError as exc:
            st.error(str(exc))
            return
    else:
        contract_text = str(source_value or "").strip()
        source_label = "Pasted contract text"
        if not contract_text:
            st.warning("Paste contract text before starting analysis.")
            return

    try:
        with st.spinner("Building the RAG index and analysing the contract..."):
            chunks, vector_store = build_rag_pipeline(contract_text)
            analysis = analyse_contract(chunks)
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        return

    st.session_state.contract_text = contract_text
    st.session_state.contract_chunks = chunks
    st.session_state.vector_store = vector_store
    st.session_state.analysis_result = analysis
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": (
                "I have analysed your contract. Ask about any clause, notice period, payment term, "
                "or risk area. I am not a lawyer, and important decisions should be reviewed with one."
            ),
        }
    ]
    st.session_state.last_source_label = source_label
    st.session_state.analysis_count += 1
    st.rerun()


def main() -> None:
    init_session_state()
    reset_usage_if_needed()

    render_header()
    limit_reached = st.session_state.analysis_count >= MAX_DAILY_ANALYSES
    input_mode, source_value, analyse_clicked = render_upload_card(limit_reached)

    if analyse_clicked:
        run_analysis(input_mode, source_value)

    if limit_reached:
        render_limit_screen()

    analysis = st.session_state.analysis_result
    if analysis:
        if st.session_state.last_source_label:
            st.caption(f"Latest source: {st.session_state.last_source_label}")
        render_overview(analysis)
        render_risk_section(analysis)
        render_red_flags(analysis)
        render_missing_clauses(analysis)
        render_good_clauses(analysis)
        render_negotiation_tips(analysis)
        render_chat_section()

    render_footer()


if __name__ == "__main__":
    main()
