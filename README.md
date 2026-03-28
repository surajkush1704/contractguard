# ⚖️ ContractGuard

> Know what you're signing. AI-powered legal contract analyser.

ContractGuard analyses employment contracts, NDAs, rental agreements, and freelance contracts using RAG + Google Gemini 2.0 Flash. It surfaces red flags, missing clauses, risk scores, negotiation tips, and includes a chat interface to ask questions about your specific contract.

---

## Features

- 📄 **PDF upload** or paste raw text
- 🎯 **Risk score** — Low / Medium / High / Critical with visual bar
- 🚩 **Red flags** — detected concerning clauses with exact quotes
- ⚠️ **Missing clauses** — what a good contract should include
- ✅ **Good clauses** — fair terms that protect you
- 💡 **Negotiation tips** — actionable advice
- 💬 **RAG chat** — ask anything about your contract, grounded in the actual text
- 🛡️ **3 free analyses/day** limit with 24-hour reset

---

## Tech Stack

| Layer | Tool |
|-------|------|
| UI | Streamlit |
| Orchestration | LangChain |
| Vector Store | ChromaDB (in-memory) |
| LLM | Google Gemini 2.0 Flash |
| PDF | PyPDF2 |
| Secrets | python-dotenv |

---

## Setup

### 1. Clone & install dependencies

```bash
cd contractguard
pip install -r requirements.txt
```

### 2. Add your Gemini API key

Edit `.env`:
```
GEMINI_API_KEY=your_gemini_api_key_here
```

Get a free key at [Google AI Studio](https://aistudio.google.com/app/apikey).

### 3. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Usage

1. Upload a PDF contract OR paste text
2. Click **Analyse Contract**
3. View the 6-section analysis report
4. Use the chat to ask specific questions

---

## Disclaimer

ContractGuard provides general information only. This is **not legal advice**. For important contracts, consult a qualified lawyer.

---

*Made by Suraj Kumar · Powered by Gemini AI*
