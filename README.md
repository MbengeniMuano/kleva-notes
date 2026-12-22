# KlevaNotes

**KlevaNotes** is an AI-powered Python + Streamlit organiser web application that turns messy meeting notes, scratchpads, and rambling voice-note transcripts into structured executive summaries and a centralised, trustworthy task hub.

Built with **Python 3.10+**, **Streamlit**, **SQLite (`sqlite3`)**, **Pydantic v2**, and the official **`google-genai`** SDK (`gemini-3.5-flash-lite` free tier by default, configurable via `GEMINI_MODEL` with automatic 404 model fallback). Uses minimalist open-source **Lucide** (MIT) and **Google Material Symbols** (Apache 2.0) iconography throughout the UI.

---

## Key Capabilities

1. **Capture & Human-in-the-Loop Review (`Tab 1`)**
   - One-click demo loader for 3 realistic edge-case notes in `samples/`, plus direct **Audio Voice-Note Upload** (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.webm`) using Gemini multimodal transcription.
   - Deterministic Gemini extraction (`temperature=0.1`) resolving relative dates (*"tomorrow"*, *"Thursday instead of Wednesday"*, *"end of week"*) against a computed 14-day calendar table.
   - Anti-hallucination rules: vague or missing owners/deadlines (*"somebody"*, *"soon"*, *"ASAP"*) are never guessed—they are set to `NULL`, flagged `needs_clarification=True`, and surfaced in an editable preview table (`st.data_editor`) before anything touches SQLite.
2. **Central Action Hub (`Tab 2`)**
   - Filter by **Status**, **Priority**, **Project Tag**, keyword search, **Overdue Only**, and **Needs Clarification**.
   - **Smart Urgency Sorting:** `Overdue` → `Due Soon (≤3 days)` → `High Priority` → `Scheduled` → `No Due Date`.
   - Inline check-off, task wording edit popover, owner editing (`"Unassigned"` placeholder when `NULL`), date picker, priority selector, project tag editor, and source-note attribution—automatically clearing `needs_clarification` once both owner and due date are filled.
3. **Plan My Day & Grounded Ask My Notes (`Tab 3`)**
   - **Plan My Day:** Synthesizes open tasks into *Top 3 Priorities for Today*, *Overdue / Urgent Risks*, and *Items Blocked on Clarification*.
   - **Ask My Notes:** Strictly grounded Q&A across saved notes and tasks that cites exact `[Note Title]`s and explicitly states when an answer is not in the saved notes.
4. **Saved Notes Archive & Exports (`Tab 4` & Sidebar)**
   - Expandable note archive cards showing summary, task counts, raw source text, and cascade deletion.
   - One-click **CSV**, **Markdown Checklist**, and **RFC-5545 `.ics` Calendar** exports in the sidebar.

---

## Project Structure

```text
klevanotes/
├── app.py                  # Streamlit UI, tabs, inline callbacks, and session state
├── ai_service.py           # google-genai client, prompts, Pydantic v2 schemas, AI workflows
├── database.py             # SQLite initialization, FK cascade, CRUD, filters, smart sorting
├── samples/                # 3 realistic test notes for evaluation & one-click demo loading
│   ├── 01_team_standup.txt
│   ├── 02_messy_voice_transcript.txt
│   └── 03_ambiguous_client_notes.txt
├── tests/
│   └── test_core.py        # Pytest suite for DB CRUD, filters, sorting, Pydantic & AI errors
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Setup & Run Instructions

### 1. Local Development

**Prerequisites:** Python 3.10+ and a free Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Open .env and set GEMINI_API_KEY=your_actual_key_here
# (Alternatively, paste your API key directly into the Streamlit sidebar input at runtime.)

# 4. Run unit tests
pytest -v tests/test_core.py

# 5. Launch the Streamlit app
streamlit run app.py
```

### 2. Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (`.gitignore` already excludes `.env`, `*.db`, and `.venv/`).
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, select your repository, and set the main file path to `app.py`.
3. Open **Advanced settings → Secrets** and add your Gemini key in TOML format:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
4. Click **Deploy**. `ai_service.py` automatically falls back to `st.secrets` when `.env` is absent.

---

## Architecture & Key Design Decisions

- **Why SQLite (`sqlite3` stdlib)?**
  Zero external infrastructure makes local setup and review instantaneous while providing full relational integrity (`notes` 1-to-many `tasks` with `PRAGMA foreign_keys = ON` and `ON DELETE CASCADE`) and expressive SQL `CASE` expressions for multi-bucket urgency sorting.
- **Why Pydantic v2 + Native Structured Outputs?**
  Free-form LLM markdown parsing is brittle in production. Passing `response_mime_type="application/json"` with `response_schema=NoteAnalysis` constrains Gemini's token decoding to our schema, while Pydantic v2 `@field_validator` and `@model_validator` provide defense-in-depth—normalizing vague tokens (`"somebody"`, `"ASAP"`, `"later"`) to `None` and guaranteeing `needs_clarification=True` whenever owner or due date is missing.
- **Why Human-in-the-Loop Review Before Saving?**
  Voice transcripts and scratchpad notes are inherently ambiguous. Staging extracted tasks in an interactive `st.data_editor` table before writing to SQLite lets the user correct mistakes, assign owners, or drop irrelevant items so the central Action Hub stays clean and trusted.
- **Graceful Reliability (`AIServiceError` & Automatic Model Fallback):**
  Missing API keys, retired model IDs (HTTP 404), HTTP 429 free-tier rate limits, auth failures, and empty inputs are caught in `ai_service.py` and surfaced cleanly—never raw Python tracebacks.

---

## AI Collaboration Reflection

### How I used AI to build this
I used AI as a structured pair-programming partner across a gated two-phase workflow rather than generating a monolithic script in one pass:
1. **Upfront Architecture & Schema Design:** Before writing code, I aligned on table relationships (`notes` 1-to-many `tasks` with `ON DELETE CASCADE`), multi-bucket SQLite urgency sorting, and strict Pydantic v2 contracts (`NoteAnalysis` / `ActionItem`).
2. **Phase 1 (Core Data + AI Workflows + Unit Tests):** Built `database.py`, `ai_service.py`, realistic edge-case `samples/`, and `tests/test_core.py` first—verifying foreign-key cascades, smart sorting, and mocked `google-genai` calls via `pytest` before touching UI code.
3. **Phase 2 & 3 (Human-in-the-Loop UI & End-to-End Verification):** Built the 4-tab Streamlit dashboard (`app.py`) with `st.data_editor` review staging and inline Action Hub callbacks, then verified interactive flows with Streamlit's `AppTest` harness and live local testing.

### One place the AI got it wrong and what I did about it
During live testing and edge-case validation, two concrete issues surfaced:
1. **Stale model ID (`gemini-2.5-flash` returning HTTP 404 for new API keys):** Initial configuration defaulted to `gemini-2.5-flash`, which passes offline mocked tests—but live testing against Google AI Studio immediately returned `404 NOT_FOUND: models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite`. Because our `_translate_genai_error()` boundary caught the `APIError` cleanly, the UI displayed the exact error instead of crashing. **Fix:** Updated `DEFAULT_GEMINI_MODEL` and `.env.example` to `gemini-3.5-flash-lite`, added `_generate_content_with_fallback()` in `ai_service.py` so stale `GEMINI_MODEL` env vars automatically retry on `gemini-3.5-flash-lite` upon HTTP 404, and added a regression test in `tests/test_core.py`.
2. **Placeholder strings bypassing `Optional[str]` JSON schemas:** Even with `response_schema=NoteAnalysis`, an LLM faced with ambiguous notes (*"somebody fix the login bug ASAP"*) can emit literal strings like `"somebody"` or `"ASAP"` instead of JSON `null`, which would break SQLite's lexical ISO date comparisons (`due_date < :today`). **Fix:** Added Pydantic v2 `@field_validator` and `@model_validator` hooks on `ActionItem` that strip vague tokens and non-ISO dates back to `None` and enforce `needs_clarification=True`.

---

## What I Would Improve With More Time

1. **Persistent Cloud Database & Multi-User Auth (Postgres / Supabase):**
   SQLite is ideal for local single-user execution, but Streamlit Community Cloud uses an ephemeral filesystem that resets on container restarts. Migrating `database.py` to Postgres/Supabase with per-user authentication would preserve data permanently in cloud deployments.
2. **Vector Embeddings & Hybrid Retrieval for Q&A:**
   `ask_my_notes()` currently passes all saved notes and tasks directly in Gemini's context window. As an archive grows to thousands of notes, indexing chunks with `gemini-embedding-001` + `pgvector` / SQLite-vec hybrid search would keep latency and token usage low.
3. **Live Browser Microphone Recording (WebRTC Streaming):**
   Building on the audio file uploader in Tab 1, adding in-browser microphone recording (`st.audio_input` / WebRTC) with speaker diarization would let users dictate voice notes hands-free without uploading a file first.
4. **Two-Way OAuth Calendar & Issue Tracker Sync:**
   Building on the one-click `.ics` export, adding OAuth integrations for Google Calendar, Linear, Jira, and Slack reminders would keep task statuses synchronized bidirectionally.
