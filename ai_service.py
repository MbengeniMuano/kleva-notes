"""Gemini AI workflows, Pydantic v2 schemas, and error handling for KlevaNotes.

Implements three grounded workflows using the official ``google-genai`` SDK:
1. ``analyze_note`` — structured JSON extraction with anti-hallucination rules
2. ``plan_my_day`` — prioritized daily focus plan over open tasks
3. ``ask_my_notes`` — cited Q&A strictly grounded in saved notes and tasks
"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from typing import Any, Literal, Optional

from dotenv import dotenv_values, load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

load_dotenv(override=True)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash")

MAX_AUDIO_BYTES = 20 * 1024 * 1024  # 20 MB inline limit for multimodal Part.from_bytes
AUDIO_EXTENSION_MIMES: dict[str, str] = {
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".webm": "audio/webm",
}

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_api_key_here",
    "changeme",
}

_VAGUE_OWNERS = {
    "",
    "none",
    "null",
    "n/a",
    "na",
    "tbd",
    "unknown",
    "unassigned",
    "unspecified",
    "someone",
    "somebody",
    "anyone",
    "anybody",
    "whoever",
}


class AIServiceError(Exception):
    """User-friendly exception raised when an AI workflow cannot complete."""


class ActionItem(BaseModel):
    """Single atomic action item extracted from a note."""

    task: str = Field(
        description="Clear, atomic action item starting with an action verb."
    )
    owner: Optional[str] = Field(
        default=None,
        description="Explicitly named person/team responsible, or null if unspecified/vague.",
    )
    due_date: Optional[str] = Field(
        default=None,
        description="Resolved deadline in strict YYYY-MM-DD format, or null if missing/vague.",
    )
    priority: Literal["High", "Medium", "Low"] = Field(
        default="Medium",
        description="Task urgency: High, Medium, or Low.",
    )
    project_tag: str = Field(
        default="General",
        description="Short project or workstream label (e.g. 'Auth', 'Billing', 'General').",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True when owner, due_date, or scope is missing, vague, or ambiguous.",
    )
    clarification_note: Optional[str] = Field(
        default=None,
        description="Short note explaining what needs confirmation when needs_clarification is True.",
    )

    @field_validator("task", mode="before")
    @classmethod
    def _validate_task(cls, value: Any) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("Action item task text cannot be empty.")
        return cleaned

    @field_validator("owner", mode="before")
    @classmethod
    def _normalize_owner(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip()
        if cleaned.lower() in _VAGUE_OWNERS:
            return None
        return cleaned

    @field_validator("due_date", mode="before")
    @classmethod
    def _normalize_due_date(cls, value: Any) -> Optional[str]:
        """Keep only valid ISO YYYY-MM-DD dates; convert vague text ('soon', 'ASAP') to None."""
        if value is None:
            return None
        cleaned = str(value).strip()
        if not cleaned:
            return None
        try:
            return date.fromisoformat(cleaned).isoformat()
        except ValueError:
            return None

    @field_validator("project_tag", mode="before")
    @classmethod
    def _normalize_project_tag(cls, value: Any) -> str:
        cleaned = str(value or "").strip()
        return cleaned if cleaned else "General"

    @field_validator("clarification_note", mode="before")
    @classmethod
    def _normalize_clarification_note(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned else None

    @model_validator(mode="after")
    def _enforce_clarification_rules(self) -> "ActionItem":
        """Guarantee missing owner/deadline always sets needs_clarification and a note."""
        missing_owner = self.owner is None
        missing_due = self.due_date is None

        if missing_owner or missing_due:
            self.needs_clarification = True
            if not self.clarification_note:
                if missing_owner and missing_due:
                    self.clarification_note = "Confirm owner and exact deadline."
                elif missing_owner:
                    self.clarification_note = "Confirm task owner."
                else:
                    self.clarification_note = "Confirm exact due date."
        elif self.needs_clarification and not self.clarification_note:
            self.clarification_note = "Clarify task requirements before starting."
        elif not self.needs_clarification:
            self.clarification_note = None

        return self


class NoteAnalysis(BaseModel):
    """Structured output returned by Gemini when analysing a raw note."""

    title: str = Field(
        description="Concise, descriptive title for the note (4-10 words)."
    )
    summary: str = Field(
        description="2-3 concise sentences summarizing key takeaways and decisions."
    )
    action_items: list[ActionItem] = Field(
        default_factory=list,
        description="Atomic action items extracted from the note.",
    )

    @field_validator("title", "summary", mode="before")
    @classmethod
    def _require_non_empty_text(cls, value: Any) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("Title and summary must be non-empty.")
        return cleaned


def _read_streamlit_secret(key: str) -> Optional[str]:
    """Safely read a key from st.secrets without failing outside Streamlit."""
    try:
        import streamlit as st

        val = st.secrets.get(key)
        if val is not None:
            cleaned = str(val).strip()
            if cleaned and cleaned.lower() not in _PLACEHOLDER_KEYS:
                return cleaned
    except Exception:
        # Expected locally when .streamlit/secrets.toml does not exist
        return None
    return None


def _read_live_dotenv_value(key: str) -> Optional[str]:
    """Read freshly saved .env values at runtime without leaking into pytest unit tests."""
    if "PYTEST_CURRENT_TEST" in os.environ:
        return None
    try:
        raw = dotenv_values(".env").get(key)
        if raw is not None:
            cleaned = str(raw).strip()
            if cleaned and cleaned.lower() not in _PLACEHOLDER_KEYS:
                return cleaned
    except Exception:
        return None
    return None


def resolve_api_key(override_key: Optional[str] = None) -> Optional[str]:
    """Resolve GEMINI_API_KEY from runtime override -> .env/environment -> st.secrets."""
    if override_key is not None:
        cleaned = override_key.strip()
        if cleaned and cleaned.lower() not in _PLACEHOLDER_KEYS:
            return cleaned

    live_dotenv_key = _read_live_dotenv_value("GEMINI_API_KEY")
    if live_dotenv_key:
        return live_dotenv_key

    env_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if env_key and env_key.lower() not in _PLACEHOLDER_KEYS:
        return env_key

    return _read_streamlit_secret("GEMINI_API_KEY")


def get_model_name() -> str:
    """Resolve Gemini model name from GEMINI_MODEL env var, st.secrets, or default."""
    live_dotenv_model = _read_live_dotenv_value("GEMINI_MODEL")
    if live_dotenv_model:
        return live_dotenv_model
    env_model = (os.getenv("GEMINI_MODEL") or "").strip()
    if env_model:
        return env_model
    secret_model = _read_streamlit_secret("GEMINI_MODEL")
    if secret_model:
        return secret_model
    return DEFAULT_GEMINI_MODEL


def _get_client(api_key: Optional[str] = None) -> genai.Client:
    """Instantiate a google-genai Client or raise a clear AIServiceError."""
    resolved_key = resolve_api_key(api_key)
    if not resolved_key:
        raise AIServiceError(
            "Missing Gemini API key. Set GEMINI_API_KEY in your .env file, "
            "configure Streamlit secrets, or paste a key in the sidebar."
        )
    return genai.Client(api_key=resolved_key)


def _build_date_reference(today_iso: str) -> str:
    """Build a deterministic 14-day calendar table so relative dates resolve accurately."""
    try:
        base = date.fromisoformat(today_iso)
    except ValueError as exc:
        raise AIServiceError(
            f"Invalid today_iso date '{today_iso}'. Expected YYYY-MM-DD."
        ) from exc

    upcoming = [
        f"  - {(base + timedelta(days=offset)).strftime('%A')}: "
        f"{(base + timedelta(days=offset)).isoformat()}"
        + (" (TODAY)" if offset == 0 else (" (TOMORROW)" if offset == 1 else ""))
        for offset in range(15)
    ]
    return "\n".join(upcoming)


def _translate_genai_error(exc: Exception) -> AIServiceError:
    """Convert SDK, quota, auth, or schema exceptions into clear user messages."""
    if isinstance(exc, AIServiceError):
        return exc

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        msg = str(exc)
        lower_msg = msg.lower()
        if code == 429 or "resource_exhausted" in lower_msg or "quota" in lower_msg:
            return AIServiceError(
                "Gemini API rate limit or free-tier quota reached (HTTP 429). "
                "Please wait 30-60 seconds and try again."
            )
        if code in (400, 401, 403) and (
            "api_key" in lower_msg or "api key" in lower_msg or "permission" in lower_msg
        ):
            return AIServiceError(
                "Invalid or unauthorized Gemini API key. Please double-check your "
                "GEMINI_API_KEY in .env, st.secrets, or the sidebar input."
            )
        return AIServiceError(f"Gemini API error (code {code or 'unknown'}): {msg}")

    if isinstance(exc, (ValidationError, json.JSONDecodeError)):
        return AIServiceError(
            "Gemini returned a malformed structured response that failed schema validation. "
            "Please try running the analysis again."
        )

    return AIServiceError(f"Unexpected error communicating with Gemini: {exc}")


def _is_model_not_found_error(exc: Exception) -> bool:
    """Return True when Gemini responds with 404 NOT_FOUND for a retired/unavailable model."""
    code = getattr(exc, "code", None)
    lower_msg = str(exc).lower()
    return code == 404 or "not_found" in lower_msg or "no longer available" in lower_msg


def _generate_content_with_fallback(
    client: genai.Client,
    *,
    model: str,
    contents: str,
    config: types.GenerateContentConfig,
) -> Any:
    """Call generate_content and automatically retry with active fallback models on HTTP 404."""
    clean_primary = model.removeprefix("models/")
    candidates = [clean_primary] + [
        m for m in FALLBACK_GEMINI_MODELS if m != clean_primary
    ]

    last_exc: Optional[Exception] = None
    for idx, candidate in enumerate(candidates):
        try:
            return client.models.generate_content(
                model=candidate,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_exc = exc
            has_more = idx < len(candidates) - 1
            if has_more and _is_model_not_found_error(exc):
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise AIServiceError("No Gemini model candidates configured.")


def analyze_note(
    raw_text: str,
    today_iso: str,
    api_key: Optional[str] = None,
) -> NoteAnalysis:
    """Extract a structured title, summary, and atomic action items from raw notes."""
    cleaned_text = (raw_text or "").strip()
    if not cleaned_text:
        raise AIServiceError("Please paste or load a note before clicking Analyse Note.")

    calendar_ref = _build_date_reference(today_iso)
    client = _get_client(api_key)
    model_name = get_model_name()

    system_instruction = (
        "You are a precise executive assistant turning messy meeting notes and voice "
        "transcripts into clean summaries and atomic, trustworthy action items.\n\n"
        "STRICT EXTRACTION RULES:\n"
        f"1. Reference date today_iso = {today_iso}. Use this 14-day calendar to resolve "
        "relative dates ('tomorrow', 'this Thursday', 'end of week', 'next Monday') into "
        "exact YYYY-MM-DD dates ('end of week' = upcoming Friday):\n"
        f"{calendar_ref}\n"
        "2. Handle self-corrections in speech carefully (e.g., 'Wednesday, actually make "
        "that Thursday' -> use Thursday's date).\n"
        "3. NEVER invent or guess an owner or due_date. If missing, unnamed, or vague "
        "('someone', 'somebody', 'team?', 'soon', 'ASAP', 'later'), set owner=null and/or "
        "due_date=null, set needs_clarification=true, and write a short clarification_note "
        "(e.g., 'Confirm owner and exact deadline').\n"
        "4. Split bundled obligations (e.g. 'Alice will update the docs and deploy staging') "
        "into separate atomic action items.\n"
        "5. Do NOT turn background facts or completed past decisions into action items; "
        "capture decisions in the summary instead."
    )

    try:
        response = _generate_content_with_fallback(
            client,
            model=model_name,
            contents=f"Analyse the following note:\n\n{cleaned_text}",
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=NoteAnalysis,
            ),
        )
        if not response.text:
            raise AIServiceError(
                "Gemini returned an empty response. Try rephrasing or shortening the note."
            )
        return NoteAnalysis.model_validate_json(response.text)
    except Exception as exc:
        raise _translate_genai_error(exc) from exc


def plan_my_day(
    open_tasks: list[dict[str, Any]],
    today_iso: str,
    api_key: Optional[str] = None,
) -> str:
    """Generate a concise Markdown daily focus plan from open tasks."""
    _build_date_reference(today_iso)  # Validate today_iso format up front

    if not open_tasks:
        return (
            "### No Open Tasks\n"
            "You have zero open tasks right now. Capture a new note or enjoy a clear schedule!"
        )

    client = _get_client(api_key)
    model_name = get_model_name()

    compact_tasks = [
        {
            "id": t.get("id"),
            "task": t.get("task"),
            "owner": t.get("owner") or "Unassigned",
            "due_date": t.get("due_date"),
            "priority": t.get("priority"),
            "project_tag": t.get("project_tag"),
            "needs_clarification": bool(t.get("needs_clarification")),
            "clarification_note": t.get("clarification_note"),
            "source_note": t.get("note_title"),
        }
        for t in open_tasks
    ]

    prompt = (
        f"Today's date is {today_iso}.\n"
        "Create a concise, practical daily focus plan in clean Markdown based ONLY on "
        "the open tasks JSON below. Do not invent extra tasks.\n\n"
        "Structure your response with these exact three sections:\n"
        "1. **Top 3 Priorities for Today** (explain briefly why each comes first)\n"
        "2. **Overdue / Urgent Risks** (highlight anything past due or due very soon; "
        "say 'None' if nothing is overdue/urgent)\n"
        "3. **Items Blocked on Clarification** (list tasks needing owner/deadline "
        "confirmation and what to ask; say 'None' if all tasks are clear)\n\n"
        f"Open Tasks JSON:\n{json.dumps(compact_tasks, indent=2)}"
    )

    try:
        response = _generate_content_with_fallback(
            client,
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        if not response.text:
            raise AIServiceError("Gemini returned an empty daily plan. Please try again.")
        return response.text.strip()
    except Exception as exc:
        raise _translate_genai_error(exc) from exc


def ask_my_notes(
    question: str,
    notes: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    api_key: Optional[str] = None,
) -> str:
    """Answer user questions strictly grounded in saved notes and tasks, citing titles."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise AIServiceError("Please enter a question to ask your notes.")

    if not notes and not tasks:
        return (
            "There are no saved notes or tasks in your organiser yet. "
            "Capture and save a note first, then ask questions here."
        )

    client = _get_client(api_key)
    model_name = get_model_name()

    notes_context = [
        {
            "title": n.get("title"),
            "created_at": n.get("created_at"),
            "summary": n.get("summary"),
            "raw_text": n.get("raw_text"),
        }
        for n in notes
    ]
    tasks_context = [
        {
            "task": t.get("task"),
            "owner": t.get("owner") or "Unassigned",
            "due_date": t.get("due_date"),
            "priority": t.get("priority"),
            "project_tag": t.get("project_tag"),
            "status": t.get("status"),
            "needs_clarification": bool(t.get("needs_clarification")),
            "source_note_title": t.get("note_title"),
        }
        for t in tasks
    ]

    system_instruction = (
        "You are a grounded Q&A assistant over the user's saved notes and action items.\n"
        "STRICT GROUNDING RULES:\n"
        "1. Answer ONLY using facts explicitly stated in the provided Saved Notes and Tasks.\n"
        "2. Always cite the exact note title(s) in square brackets, e.g. [Sprint 14 Standup].\n"
        "3. If the answer is NOT present in the saved notes or tasks, explicitly state that "
        "the information is not in the saved notes rather than guessing or assuming."
    )

    prompt = (
        f"Saved Notes:\n{json.dumps(notes_context, indent=2)}\n\n"
        f"Saved Tasks:\n{json.dumps(tasks_context, indent=2)}\n\n"
        f"User Question: {cleaned_question}"
    )

    try:
        response = _generate_content_with_fallback(
            client,
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
            ),
        )
        if not response.text:
            raise AIServiceError("Gemini returned an empty answer. Please try again.")
        return response.text.strip()
    except Exception as exc:
        raise _translate_genai_error(exc) from exc


def transcribe_audio_note(
    audio_bytes: bytes,
    filename: str = "voice_note.mp3",
    api_key: Optional[str] = None,
) -> str:
    """Transcribe an uploaded voice memo (.mp3, .wav, .m4a, .ogg, .webm) via Gemini."""
    if not audio_bytes:
        raise AIServiceError("Uploaded audio file is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise AIServiceError("Audio file exceeds the 20 MB inline limit. Please upload a shorter clip.")

    ext = os.path.splitext(filename.lower())[1]
    mime_type = AUDIO_EXTENSION_MIMES.get(ext, "audio/mp3")

    client = _get_client(api_key)
    model_name = get_model_name()

    prompt = (
        "Transcribe this spoken voice note accurately into clean, readable text. "
        "Preserve all speaker names, project names, dates, deadlines, and self-corrections "
        "faithfully without inventing details. Return ONLY the transcript text."
    )

    try:
        audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
        response = _generate_content_with_fallback(
            client,
            model=model_name,
            contents=[audio_part, prompt],  # type: ignore[arg-type]
            config=types.GenerateContentConfig(temperature=0.1),
        )
        if not response.text:
            raise AIServiceError("Gemini returned an empty audio transcript. Please try a clearer clip.")
        return response.text.strip()
    except Exception as exc:
        raise _translate_genai_error(exc) from exc

