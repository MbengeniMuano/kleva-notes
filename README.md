# KlevaNotes

**KlevaNotes** is an AI-powered organiser web application built in Python that turns messy meeting notes, rough scratchpads, and rambling voice transcripts into structured executive summaries and a centralised, trustworthy task hub.

Built with **Python 3.10+**, **Streamlit**, **SQLite (`sqlite3`)**, **Pydantic v2**, and the official **`google-genai`** SDK (`gemini-3.5-flash-lite` free tier by default, configurable via `GEMINI_MODEL`), styled with minimalist open-source **Lucide** (MIT) and **Google Material Symbols** (Apache 2.0) icons.

### Contents
1. [How to Run It](#1-how-to-run-it)
2. [Key Decisions I Made and Why](#2-key-decisions-i-made-and-why)
3. [How I Used AI to Build It](#3-how-i-used-ai-to-build-it)
4. [One Place the AI Got It Wrong and What I Did About It](#4-one-place-the-ai-got-it-wrong-and-what-i-did-about-it)
5. [What I Would Improve With More Time](#5-what-i-would-improve-with-more-time)

---

## Project Structure

```text
klevanotes/
├── app.py                  # Streamlit UI, 4-tab layout, inline callbacks, exports, and state
├── ai_service.py           # Gemini client, prompts, Pydantic v2 schemas, and AI workflows
├── database.py             # SQLite initialization, FK cascade, CRUD, filters, smart sorting
├── samples/                # 3 realistic test notes for evaluation & one-click demo loading
│   ├── 01_team_standup.txt
│   ├── 02_messy_voice_transcript.txt
│   └── 03_ambiguous_client_notes.txt
├── tests/
│   └── test_core.py        # Pytest suite for DB CRUD, filters, sorting, Pydantic & UI flows
├── .streamlit/
│   └── config.toml         # Clean, consistent UI theme configuration
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 1. How to Run It

### Local Setup

**Prerequisites:** Python 3.10+ and a free Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
# 1. Clone the repository
git clone https://github.com/MbengeniMuano/kleva-notes.git
cd kleva-notes

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your Gemini API key
cp .env.example .env
# Open .env and set GEMINI_API_KEY=your_actual_key_here
# (Or skip editing .env and paste your key directly into the Streamlit sidebar input at runtime.)

# 5. Run the automated test suite (optional verification)
pytest -v tests/test_core.py

# 6. Launch the application
streamlit run app.py
```

Once running, open **Tab 1 (Capture Note)** and click **Load Sample Note** to test structured standups, messy voice transcripts with mid-sentence date self-corrections, or ambiguous client call notes—or upload a `.mp3` / `.wav` / `.m4a` voice memo directly.

### Deploying to Streamlit Community Cloud

1. Push the repository to GitHub (`.gitignore` excludes `.env`, `*.db`, and `.venv/`).
2. Visit [share.streamlit.io](https://share.streamlit.io), click **Create app**, and select **`MbengeniMuano/kleva-notes`**, branch **`main`**, main file **`app.py`**.
3. Open **Advanced settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
4. Click **Deploy**. `ai_service.py` automatically falls back to `st.secrets` when no `.env` file is present.

---

## 2. Key Decisions I Made and Why

- **Human-in-the-Loop Staging Before Persistence (`st.data_editor`):**
  Raw transcripts and scratchpad notes are inherently messy. Rather than writing LLM output straight into the database, extracted action items are staged in an editable `st.data_editor` preview table where the user can fix owners, pick exact deadlines, or remove false positives before clicking **Save to KlevaNotes**. This keeps the central Action Hub accurate and trusted.
- **Anti-Hallucination Prompting + Pydantic v2 Defense-in-Depth:**
  Prompt rules explicitly forbid guessing missing or vague owners/deadlines (*"somebody"*, *"soon"*, *"ASAP"*). However, prompts alone are not a guarantee—an LLM constrained by `Optional[str]` in JSON schema mode can still emit literal strings like `"somebody"` or `"ASAP"` instead of `null`, which would corrupt SQLite date comparisons. Pairing `response_mime_type="application/json"` and `response_schema=NoteAnalysis` (`temperature=0.1`) with Pydantic v2 `@field_validator` and `@model_validator` hooks deterministically strips placeholder tokens and non-ISO dates back to `None` and forces `needs_clarification=True` with an explanation.
- **Deterministic Python Calendar Injection Over LLM Date Arithmetic:**
  Asking an LLM to resolve *"Wednesday—actually make that Thursday"* or *"end of week"* from a bare ISO date (`2026-12-22`) invites off-by-one weekday errors. `_build_date_reference()` precomputes an exact 14-day `Weekday -> YYYY-MM-DD` lookup table in Python and injects it into the system prompt so relative dates resolve reliably.
- **SQLite (`sqlite3` stdlib) With Per-Connection Foreign Keys & Multi-Bucket Urgency Sort:**
  Using stdlib `sqlite3` (`organiser.db`) requires zero external database setup for local evaluation while still giving full relational guarantees (`notes` 1-to-many `tasks`). Because SQLite disables foreign key enforcement on new connections by default, `get_connection()` explicitly executes `PRAGMA foreign_keys = ON;` on every connection so `ON DELETE CASCADE` always cleans up child tasks. Storing dates as strict `YYYY-MM-DD` lets SQLite sort tasks into five urgency buckets (`Overdue` → `Due Soon ≤3d` → `High Priority` → `Scheduled` → `No Due Date`) in a single SQL query.
- **Three-Tier Secret Resolution & Graceful Error Boundaries (`AIServiceError`):**
  `resolve_api_key()` checks the optional sidebar password override → `.env` / environment variables → `st.secrets` (guarded so running `pytest` outside Streamlit never fails). All SDK, quota (HTTP 429), auth (401/403), and validation errors translate into `AIServiceError` so Streamlit displays clear guidance instead of raw Python tracebacks.

---

## 3. How I Used AI to Build It

I used AI as an interactive engineering pair-programmer across a disciplined, phased workflow rather than asking it to generate the entire app in one shot:

1. **Architecture & Contract Alignment First:** Before writing code, I used AI to draft and review the implementation plan—locking down the two-table SQLite schema, foreign-key cascade behavior, multi-bucket urgency sorting rules, and strict Pydantic v2 contracts (`ActionItem`, `NoteAnalysis`).
2. **Backend & Test Harness Before UI (Phase 1):** I directed AI to implement `database.py`, `ai_service.py`, the three edge-case `samples/` notes, and `tests/test_core.py` first. Running `pytest` independently on CRUD operations, cascade deletes, urgency sorting, and Pydantic edge cases caught data-layer assumptions early before introducing Streamlit state complexity.
3. **UI State & End-to-End Integration (Phases 2–4):** Built `app.py` with careful attention to Streamlit widget lifecycle rules (mutating `st.session_state["capture_raw_text"]` *before* instantiating `st.text_area` to prevent post-render widget exceptions), added multimodal audio transcription and RFC-5545 `.ics` calendar export, and verified UI interactions both programmatically via `streamlit.testing.v1.AppTest` and live against the Gemini API.

---

## 4. One Place the AI Got It Wrong and What I Did About It

- **What went wrong:** The AI initially configured `DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"` in `ai_service.py` and `.env.example` based on older Gemini model documentation. Because all unit tests in `tests/test_core.py` mocked the `google-genai` client offline, every test passed—creating false confidence that the integration was ready. The moment I tested **Analyse Note** live with a newly created Google AI Studio API key, the call failed with:
  > `404 NOT_FOUND: This model models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite.`
- **What I did about it:**
  1. **Diagnosed why mocks missed it:** Offline mocks validate prompt assembly and Pydantic parsing, not live provider model lifecycle availability—which proved why live end-to-end smoke testing is essential. (Fortunately, our `_translate_genai_error()` boundary caught the `APIError` cleanly and surfaced the exact message in the UI instead of crashing.)
  2. **Hardened beyond a one-line string swap:** Simply changing the default string wouldn't protect users or cloud deployments that still had `GEMINI_MODEL=gemini-2.5-flash` cached in an existing `.env` or `st.secrets`. I updated `DEFAULT_GEMINI_MODEL` and `.env.example` to `gemini-3.5-flash-lite`, implemented `_generate_content_with_fallback()` in `ai_service.py` to detect HTTP `404 NOT_FOUND` model-deprecation errors and automatically retry against active fallback models, added a dedicated regression test (`test_automatic_404_deprecated_model_fallback`), and verified extraction end-to-end against the live Gemini endpoint.

---

## 5. What I Would Improve With More Time

1. **Persistent Cloud Database & Multi-User Auth (Postgres / Supabase):**
   SQLite is fast and friction-free for local single-user workflows, but Streamlit Community Cloud runs on an ephemeral container filesystem that resets on sleep/redeploy. Backing `database.py` with Postgres/Supabase and user authentication would provide durable cloud storage and multi-device access.
2. **Vector Embeddings & Hybrid Retrieval for Large Note Archives:**
   `ask_my_notes()` currently grounds answers by passing all saved notes and tasks in Gemini's context window. While accurate for dozens of notes, scaling to thousands of meetings would benefit from chunking notes with `gemini-embedding-001` + `pgvector` / `sqlite-vec` hybrid keyword-and-semantic search so latency and token cost stay constant.
3. **Live Browser Microphone Dictation With Speaker Diarization:**
   Building on the `.mp3`/`.wav`/`.m4a` voice-note uploader in Tab 1, adding direct browser microphone recording (`st.audio_input` / WebRTC) with speaker attribution would let teams capture live meetings hands-free and automatically map action items to speakers.
4. **Two-Way OAuth Sync & Automated Extraction Eval Suite:**
   Building on the one-click `.ics` export, adding two-way OAuth sync with Google Calendar, Linear, Jira, and Slack—paired with an automated LLM evaluation suite scoring extraction precision/recall across a golden dataset of messy notes—would make KlevaNotes ready for team-wide production rollout.
