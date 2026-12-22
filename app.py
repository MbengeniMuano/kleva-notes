"""Streamlit user interface and session state orchestration for KlevaNotes."""

from __future__ import annotations

import csv
import io
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

import streamlit as st

import ai_service
import database
from ai_service import AIServiceError, NoteAnalysis

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

SAMPLE_LABELS: dict[str, str] = {
    "01_team_standup.txt": "01 — Structured Sprint Standup (Clear owners & dates)",
    "02_messy_voice_transcript.txt": "02 — Messy Voice Transcript (Fillers & date self-correction)",
    "03_ambiguous_client_notes.txt": "03 — Ambiguous Client Call (Vague owners & decisions)",
}

STARTER_QUESTIONS: list[str] = [
    "Which tasks are overdue or due within the next few days?",
    "Which items still need clarification on owner or deadline?",
    "What key product or client decisions were agreed upon?",
]


# ---------------------------------------------------------------------------
# Export & Formatting Helpers
# ---------------------------------------------------------------------------


def _tasks_to_csv(tasks: list[dict[str, Any]]) -> str:
    """Serialize tasks list to an RFC-4180 CSV string for sidebar download."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "ID",
            "Status",
            "Task",
            "Owner",
            "Due Date",
            "Priority",
            "Project",
            "Needs Clarification",
            "Clarification Note",
            "Source Note",
        ]
    )
    for t in tasks:
        writer.writerow(
            [
                t["id"],
                t["status"],
                t["task"],
                t["owner"] or "Unassigned",
                t["due_date"] or "",
                t["priority"],
                t["project_tag"],
                "Yes" if t["needs_clarification"] else "No",
                t["clarification_note"] or "",
                t["note_title"],
            ]
        )
    return buffer.getvalue()


def _tasks_to_markdown(tasks: list[dict[str, Any]], today_iso: str) -> str:
    """Serialize tasks list into a readable Markdown checklist."""
    lines = [f"# KlevaNotes — Task Checklist ({today_iso})", ""]
    if not tasks:
        lines.append("_No tasks saved yet._")
        return "\n".join(lines)

    for t in tasks:
        checkbox = "x" if t["status"] == "Done" else " "
        owner = t["owner"] or "Unassigned"
        due = t["due_date"] or "No due date"
        flag = (
            f" — *Needs clarification: {t['clarification_note'] or 'Review details'}*"
            if t["needs_clarification"]
            else ""
        )
        lines.append(
            f"- [{checkbox}] **{t['task']}** — Owner: `{owner}` | Due: `{due}` | "
            f"Priority: `{t['priority']}` | Project: `{t['project_tag']}` "
            f"*(Source: {t['note_title']})*{flag}"
        )
    return "\n".join(lines)


def _escape_ics_text(text: str) -> str:
    """Escape special characters per RFC-5545 iCalendar specification."""
    return (
        str(text or "")
        .replace("\\", "\\\\")
        .replace(";", r"\;")
        .replace(",", r"\,")
        .replace("\r\n", r"\n")
        .replace("\n", r"\n")
    )


def _tasks_to_ics(tasks: list[dict[str, Any]], today_iso: str) -> str:
    """Serialize open tasks with valid due dates into an RFC-5545 .ics calendar file."""
    dtstamp = f"{today_iso.replace('-', '')}T090000Z"
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//KlevaNotes//Task Hub//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
    ]

    for t in tasks:
        if t.get("status") != "Open":
            continue
        due = _parse_iso_date_or_none(t.get("due_date"))
        if due is None:
            continue

        start_str = due.strftime("%Y%m%d")
        end_str = (due + timedelta(days=1)).strftime("%Y%m%d")
        owner = t.get("owner") or "Unassigned"
        summary = _escape_ics_text(f"[{t['priority']}] {t['task']}")
        desc_parts = [
            f"Owner: {owner}",
            f"Project: {t.get('project_tag') or 'General'}",
            f"Priority: {t.get('priority') or 'Medium'}",
            f"Source Note: {t.get('note_title') or 'Unknown'}",
        ]
        if t.get("needs_clarification") and t.get("clarification_note"):
            desc_parts.append(f"Clarification Needed: {t['clarification_note']}")
        description = _escape_ics_text("\n".join(desc_parts))

        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:klevanotes-task-{t['id']}@local",
                f"DTSTAMP:{dtstamp}",
                f"DTSTART;VALUE=DATE:{start_str}",
                f"DTEND;VALUE=DATE:{end_str}",
                f"SUMMARY:{summary}",
                f"DESCRIPTION:{description}",
                "STATUS:CONFIRMED",
                "END:VEVENT",
            ]
        )

    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def _parse_iso_date_or_none(val: Any) -> Optional[date]:
    """Convert YYYY-MM-DD string or date object into datetime.date, else None."""
    if val is None:
        return None
    if isinstance(val, date):
        return val
    cleaned = str(val).strip()
    if not cleaned:
        return None
    try:
        return date.fromisoformat(cleaned)
    except ValueError:
        return None


def _urgency_badge(task: dict[str, Any], today: date) -> str:
    """Return a minimalist Material Symbols badge matching the smart sort buckets."""
    if task["status"] == "Done":
        return ":green-badge[:material/check_circle: Done]"
    due = _parse_iso_date_or_none(task.get("due_date"))
    if due is not None and due < today:
        return ":red-badge[:material/warning: Overdue]"
    if due is not None and due <= today + timedelta(days=3):
        return ":orange-badge[:material/schedule: Due Soon]"
    if task.get("priority") == "High":
        return ":blue-badge[:material/priority_high: High Priority]"
    if due is not None:
        return ":gray-badge[:material/event: Scheduled]"
    return ":gray-badge[:material/horizontal_rule: No Due Date]"


# Minimalist open-source Lucide 'layers' SVG icon (MIT License, https://lucide.dev)
LUCIDE_LAYERS_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24"
     fill="none" stroke="#2563EB" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"
     style="flex-shrink:0;">
  <path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>
  <path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>
  <path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>
</svg>
""".strip()


def _inject_custom_styles() -> None:
    """Apply responsive layout rules, touch-friendly tabs, and card polish across screen sizes."""
    st.markdown(
        """
        <style>
        /* Fluid main container — keep >= 4.5rem top padding so content always clears fixed stHeader */
        .block-container {
            max-width: 1380px;
            padding-top: 4.5rem !important;
            padding-bottom: 2.5rem;
            padding-left: clamp(0.85rem, 2.5vw, 2.5rem);
            padding-right: clamp(0.85rem, 2.5vw, 2.5rem);
        }

        /* Brand header in sidebar & compact mobile top banner */
        .brand-header {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.35rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            margin-bottom: 0.2rem;
        }
        .mobile-top-brand {
            display: none;
            align-items: center;
            gap: 8px;
            font-size: 1.15rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.6rem;
        }

        /* Crisp, non-truncating sidebar metric cards */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 10px 12px;
            min-width: 0;
        }
        div[data-testid="stMetricValue"] {
            font-size: clamp(1.2rem, 2vw, 1.65rem);
        }
        div[data-testid="stMetricLabel"] p {
            white-space: normal !important;
            line-height: 1.25;
        }

        /* Prevent long task titles, notes, or button labels from truncating or overflowing */
        div[data-testid="stColumn"] {
            min-width: 0;
            overflow-wrap: break-word;
        }
        div[data-testid="stButton"] > button,
        div[data-testid="stDownloadButton"] > button,
        div[data-testid="stPopover"] > div > button {
            height: auto !important;
            min-height: 2.55rem !important;
            white-space: normal !important;
            overflow-wrap: anywhere !important;
            word-break: break-word !important;
            padding: 0.45rem 0.85rem !important;
            line-height: 1.3 !important;
        }
        div[data-testid="stButton"] > button div[data-testid="stMarkdownContainer"],
        div[data-testid="stButton"] > button p,
        div[data-testid="stButton"] > button span,
        div[data-testid="stDownloadButton"] > button div[data-testid="stMarkdownContainer"],
        div[data-testid="stDownloadButton"] > button p,
        div[data-testid="stPopover"] > div > button div[data-testid="stMarkdownContainer"],
        div[data-testid="stPopover"] > div > button p {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            overflow-wrap: anywhere !important;
            word-break: break-word !important;
            line-height: 1.3 !important;
        }

        /* Desktop & tablet tab bar */
        div[data-testid="stTabs"] [role="tablist"] {
            overflow-x: auto;
            flex-wrap: nowrap;
            -webkit-overflow-scrolling: touch;
            gap: 0.4rem;
        }
        div[data-testid="stTabs"] [role="tab"] {
            white-space: nowrap;
            flex-shrink: 0;
        }
        div[data-testid="stDataEditor"],
        div[data-testid="stDataFrame"] {
            width: 100%;
            overflow-x: auto;
        }

        /* Tablet breakpoint (769px - 1024px): wrap multi-column rows cleanly into 2-up grids */
        @media (max-width: 1024px) {
            .mobile-top-brand {
                display: flex;
            }
            section[data-testid="stMain"] div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: 0.65rem !important;
            }
            section[data-testid="stMain"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                flex: 1 1 calc(50% - 0.65rem) !important;
                min-width: min(100%, 240px) !important;
            }
            section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                flex: 1 1 calc(50% - 0.5rem) !important;
                min-width: 105px !important;
            }
        }

        /* Mobile & small-tablet breakpoint (<= 768px): full-width stacked columns, full button text & 2x2 pill tabs */
        @media (max-width: 768px) {
            .block-container {
                padding-top: 4.25rem !important;
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
                padding-bottom: 2rem !important;
            }
            div[data-testid="stTabs"] [role="tablist"] {
                display: flex !important;
                flex-wrap: wrap !important;
                overflow: visible !important;
                gap: 6px !important;
                padding-bottom: 4px !important;
            }
            div[data-testid="stTabs"] div[data-baseweb="tab-highlight"],
            div[data-testid="stTabs"] div[data-baseweb="tab-border"] {
                display: none !important;
            }
            div[data-testid="stTabs"] [role="tab"] {
                flex: 1 1 calc(50% - 6px) !important;
                max-width: calc(50% - 3px) !important;
                justify-content: center !important;
                text-align: center !important;
                white-space: normal !important;
                height: auto !important;
                min-height: 2.5rem !important;
                padding: 6px 8px !important;
                font-size: 0.84rem !important;
                line-height: 1.2 !important;
                border: 1px solid #CBD5E1 !important;
                border-radius: 8px !important;
                background-color: #F8FAFC !important;
                margin: 0 !important;
            }
            div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
                background-color: #EFF6FF !important;
                border-color: #2563EB !important;
                color: #1D4ED8 !important;
                font-weight: 600 !important;
            }
            section[data-testid="stMain"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                flex: 1 1 100% !important;
                width: 100% !important;
                min-width: 100% !important;
            }
            div[data-testid="stButton"] > button,
            div[data-testid="stDownloadButton"] > button,
            div[data-testid="stPopover"] > div > button {
                width: 100% !important;
                height: auto !important;
                min-height: 2.75rem !important;
            }
            /* Preserve compact 2x2 quick-status metric tiles & clean drawer width on mobile */
            section[data-testid="stSidebar"][aria-expanded="true"] {
                max-width: 85vw !important;
                box-shadow: 4px 0 20px rgba(15, 23, 42, 0.12);
            }
            section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
            }
            section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                flex: 1 1 calc(50% - 0.5rem) !important;
                min-width: 110px !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    """Initialize Streamlit session state defaults once per user session."""
    defaults: dict[str, Any] = {
        "capture_raw_text": "",
        "draft_analysis": None,
        "draft_raw_text": "",
        "daily_plan_md": None,
        "qa_history": [],
        "qa_input": "",
        "flash_success": None,
    }
    for key, default_val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_val


# ---------------------------------------------------------------------------
# Action Hub Inline Update Callbacks
# ---------------------------------------------------------------------------


def _on_toggle_status(task_id: int, checkbox_key: str) -> None:
    is_done = bool(st.session_state.get(checkbox_key, False))
    database.update_task(task_id, status="Done" if is_done else "Open")


def _on_change_owner(task_id: int, owner_key: str) -> None:
    raw_owner = st.session_state.get(owner_key, "")
    database.update_task(task_id, owner=raw_owner)


def _on_change_due_date(task_id: int, due_key: str) -> None:
    new_due = st.session_state.get(due_key)
    database.update_task(task_id, due_date=new_due)


def _on_change_priority(task_id: int, prio_key: str) -> None:
    new_prio = st.session_state.get(prio_key, "Medium")
    database.update_task(task_id, priority=new_prio)


def _on_change_project_tag(task_id: int, proj_key: str) -> None:
    new_proj = st.session_state.get(proj_key, "General")
    database.update_task(task_id, project_tag=new_proj)


# ---------------------------------------------------------------------------
# Sidebar & 4 Main Tabs
# ---------------------------------------------------------------------------


def _render_sidebar(today_iso: str) -> Optional[str]:
    """Render sidebar metrics, API key status/override, and task exports.

    Returns the effective API key override (if entered in sidebar).
    """
    with st.sidebar:
        st.markdown(
            f'<div class="brand-header">{LUCIDE_LAYERS_SVG}<span>KlevaNotes</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("Turn messy notes & voice transcripts into reliable action items.")

        st.divider()
        st.subheader("Quick Status")
        metrics = database.get_task_metrics(today_iso=today_iso)
        c1, c2 = st.columns(2)
        c1.metric("Open Tasks", metrics["open_tasks"])
        c2.metric("Overdue", metrics["overdue_tasks"])
        c3, c4 = st.columns(2)
        c3.metric("Needs Review", metrics["needs_review"])
        c4.metric("Completed", metrics["completed_tasks"])

        st.divider()
        st.subheader("Gemini API Status")
        env_or_secret_key = ai_service.resolve_api_key()
        sidebar_key = st.text_input(
            "API Key Override (optional)",
            type="password",
            placeholder="Paste GEMINI_API_KEY for local testing...",
            help="Reads from .env or st.secrets automatically. Paste a key here to test without editing .env.",
        ).strip()

        active_key = sidebar_key or env_or_secret_key
        if sidebar_key:
            st.success("API key active (sidebar override)", icon=":material/check_circle:")
        elif env_or_secret_key:
            st.success("API key active (.env / st.secrets)", icon=":material/check_circle:")
        else:
            st.warning(
                "No API key found. Add GEMINI_API_KEY to .env or paste above.",
                icon=":material/key_off:",
            )

        st.caption(f"Model: `{ai_service.get_model_name()}`")

        st.divider()
        st.subheader("Export Tasks")
        all_tasks = database.fetch_tasks(today_iso=today_iso)
        st.download_button(
            label="Download CSV",
            icon=":material/download:",
            data=_tasks_to_csv(all_tasks),
            file_name=f"klevanotes_tasks_{today_iso}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            label="Download Markdown Checklist",
            icon=":material/checklist:",
            data=_tasks_to_markdown(all_tasks, today_iso),
            file_name=f"klevanotes_checklist_{today_iso}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.download_button(
            label="Download Calendar (.ics)",
            icon=":material/calendar_month:",
            data=_tasks_to_ics(all_tasks, today_iso),
            file_name=f"klevanotes_deadlines_{today_iso}.ics",
            mime="text/calendar",
            help="Exports all open tasks that have a resolved due date.",
            use_container_width=True,
        )

    return active_key


def _render_capture_tab(today_iso: str, active_key: Optional[str]) -> None:
    """Tab 1: Load sample or paste note, run AI extraction, review & edit before saving."""
    st.subheader("Capture & Structure a Note")
    st.caption(
        "Paste raw meeting notes or voice transcripts below, upload an audio voice memo, "
        "or load a sample note to test edge cases."
    )

    if st.session_state.get("flash_success"):
        st.success(st.session_state["flash_success"], icon=":material/check_circle:")
        st.session_state["flash_success"] = None

    # Sample note loader (updates session state prior to st.text_area instantiation)
    sample_files = sorted(p.name for p in SAMPLES_DIR.glob("*.txt")) if SAMPLES_DIR.exists() else []
    if sample_files:
        col_select, col_btn = st.columns([2.5, 1.15], vertical_alignment="bottom")
        with col_select:
            selected_sample = st.selectbox(
                "Demo Sample Notes",
                options=sample_files,
                format_func=lambda name: SAMPLE_LABELS.get(name, name),
            )
        with col_btn:
            if st.button(
                "Load Sample Note",
                icon=":material/folder_open:",
                use_container_width=True,
            ):
                sample_path = SAMPLES_DIR / selected_sample
                st.session_state["capture_raw_text"] = sample_path.read_text(encoding="utf-8")
                st.session_state["draft_analysis"] = None

    # Optional multimodal voice-note uploader (transcribes directly into raw_text before widget renders)
    with st.expander(
        "Upload Audio Voice Note (.mp3, .wav, .m4a, .ogg, .webm)",
        icon=":material/mic:",
    ):
        uploaded_audio = st.file_uploader(
            "Choose an audio voice memo (up to 20 MB)",
            type=["mp3", "wav", "m4a", "ogg", "webm"],
            key="audio_voice_uploader",
        )
        if uploaded_audio is not None:
            st.audio(uploaded_audio)
            if st.button(
                "Transcribe Voice Note into Editor",
                icon=":material/graphic_eq:",
                use_container_width=True,
            ):
                with st.spinner("Transcribing audio voice note with Gemini..."):
                    try:
                        transcript = ai_service.transcribe_audio_note(
                            audio_bytes=uploaded_audio.getvalue(),
                            filename=uploaded_audio.name,
                            api_key=active_key,
                        )
                        st.session_state["capture_raw_text"] = transcript
                        st.session_state["draft_analysis"] = None
                        st.toast(
                            "Audio transcribed! Review the text below and click Analyse Note.",
                            icon=":material/check:",
                        )
                    except AIServiceError as err:
                        st.error(str(err), icon=":material/error:")

    raw_text = st.text_area(
        "Raw Note / Voice Transcript",
        key="capture_raw_text",
        height=200,
        placeholder="Paste meeting notes, voice-to-text transcript, or rough bullet points here...",
    )

    if st.session_state.get("draft_analysis") is not None:
        col_analyse, col_clear, _ = st.columns([1.4, 1.1, 2.5])
        with col_analyse:
            analyse_clicked = st.button(
                "Analyse Note",
                icon=":material/auto_awesome:",
                type="primary",
                use_container_width=True,
            )
        with col_clear:
            if st.button("Discard Draft", use_container_width=True):
                st.session_state["draft_analysis"] = None
                st.rerun()
    else:
        col_analyse, _ = st.columns([1.4, 3.6])
        with col_analyse:
            analyse_clicked = st.button(
                "Analyse Note",
                icon=":material/auto_awesome:",
                type="primary",
                use_container_width=True,
            )

    if analyse_clicked:
        with st.spinner("Extracting summary and atomic action items with Gemini..."):
            try:
                analysis = ai_service.analyze_note(
                    raw_text=raw_text,
                    today_iso=today_iso,
                    api_key=active_key,
                )
                st.session_state["draft_analysis"] = analysis
                st.session_state["draft_raw_text"] = raw_text
            except AIServiceError as err:
                st.error(str(err), icon=":material/error:")

    # Human-in-the-loop review & edit panel before saving to SQLite
    draft: Optional[NoteAnalysis] = st.session_state.get("draft_analysis")
    if draft is not None:
        st.divider()
        st.markdown("### Review & Edit Before Saving")
        st.caption(
            "Verify AI-extracted fields below. You can fix owners, pick exact deadlines, "
            "or add/delete rows before saving to your organiser."
        )

        edited_title = st.text_input("Extracted Title", value=draft.title)
        edited_summary = st.text_area("Executive Summary", value=draft.summary, height=90)

        flagged_items = [item for item in draft.action_items if item.needs_clarification]
        if flagged_items:
            reasons = "\n".join(
                f"- **{item.task}** — _{item.clarification_note or 'Needs review'}_"
                for item in flagged_items
            )
            st.warning(
                f"**{len(flagged_items)} item(s) need clarification** (missing/vague owner or deadline):\n\n"
                f"{reasons}",
                icon=":material/warning:",
            )
        else:
            st.info(
                "All extracted action items have clear owners and deadlines.",
                icon=":material/check_circle:",
            )

        preview_rows: list[dict[str, Any]] = [
            {
                "flag": "Needs Review" if item.needs_clarification else "Ready",
                "task": item.task,
                "owner": item.owner or "",
                "due_date": _parse_iso_date_or_none(item.due_date),
                "priority": item.priority,
                "project_tag": item.project_tag,
                "needs_clarification": item.needs_clarification,
                "clarification_note": item.clarification_note or "",
            }
            for item in draft.action_items
        ]

        edited_rows = st.data_editor(
            preview_rows,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "flag": st.column_config.TextColumn("Review Status", disabled=True, width="small"),
                "task": st.column_config.TextColumn("Action Item", required=True, width="large"),
                "owner": st.column_config.TextColumn(
                    "Owner (blank = Unassigned)",
                    width="small",
                ),
                "due_date": st.column_config.DateColumn(
                    "Due Date",
                    format="YYYY-MM-DD",
                    width="small",
                ),
                "priority": st.column_config.SelectboxColumn(
                    "Priority",
                    options=list(database.VALID_PRIORITIES),
                    required=True,
                    default="Medium",
                    width="small",
                ),
                "project_tag": st.column_config.TextColumn(
                    "Project Tag",
                    default="General",
                    width="small",
                ),
                "needs_clarification": st.column_config.CheckboxColumn(
                    "Needs Clarification",
                    default=False,
                    width="small",
                ),
                "clarification_note": st.column_config.TextColumn(
                    "Clarification Note",
                    width="medium",
                ),
            },
            key="preview_data_editor",
        )

        if st.button("Save to KlevaNotes", icon=":material/save:", type="primary"):
            try:
                tasks_to_save: list[dict[str, Any]] = []
                for row in edited_rows:
                    owner_clean = (str(row.get("owner") or "").strip()) or None
                    due_clean = row.get("due_date")
                    has_both = (
                        owner_clean is not None
                        and owner_clean.lower() != "unassigned"
                        and due_clean is not None
                        and str(due_clean).strip() != ""
                    )
                    # Auto-clear clarification if user filled in both missing fields during review
                    needs_flag = False if has_both else bool(row.get("needs_clarification", False))
                    tasks_to_save.append(
                        {
                            "task": row.get("task"),
                            "owner": owner_clean,
                            "due_date": due_clean,
                            "priority": row.get("priority") or "Medium",
                            "project_tag": row.get("project_tag") or "General",
                            "needs_clarification": needs_flag,
                            "clarification_note": None
                            if not needs_flag
                            else row.get("clarification_note"),
                        }
                    )

                database.save_note_with_tasks(
                    title=edited_title,
                    raw_text=st.session_state.get("draft_raw_text") or raw_text,
                    summary=edited_summary,
                    tasks=tasks_to_save,
                )
                st.session_state["draft_analysis"] = None
                st.session_state["draft_raw_text"] = ""
                st.session_state["flash_success"] = (
                    f"Saved '{edited_title}' with {len(tasks_to_save)} task(s) to your Action Hub!"
                )
                st.rerun()
            except ValueError as err:
                st.error(f"Could not save note: {err}", icon=":material/error:")


def _render_action_hub_tab(today: date, today_iso: str) -> None:
    """Tab 2: Filterable, smart-sorted central task tracker with inline editing."""
    st.subheader("Action Hub — Central Task Tracker")

    project_options = ["All"] + database.fetch_project_tags()

    f1, f2, f3, f4 = st.columns([1.1, 1.1, 1.3, 2.2])
    with f1:
        status_filter = st.selectbox("Status", options=["Open", "Done", "All"], index=0)
    with f2:
        priority_filter = st.selectbox(
            "Priority", options=["All", "High", "Medium", "Low"], index=0
        )
    with f3:
        project_filter = st.selectbox("Project Tag", options=project_options, index=0)
    with f4:
        search_query = st.text_input(
            "Search Tasks",
            placeholder="Filter by keyword, owner, project, or source note...",
        )

    t1, t2, t3 = st.columns([1.2, 1.5, 3.3])
    with t1:
        overdue_only = st.toggle("Overdue Only", value=False)
    with t2:
        clarify_only = st.toggle("Needs Clarification", value=False)
    with t3:
        st.caption(
            "**Smart Sort:** `Overdue` → `Due Soon (≤3d)` → `High Priority` → `Scheduled` → `No Due Date`"
        )

    tasks = database.fetch_tasks(
        status=status_filter,
        priority=priority_filter,
        project_tag=project_filter,
        overdue_only=overdue_only,
        needs_clarification_only=clarify_only,
        search_query=search_query,
        today_iso=today_iso,
    )

    if not tasks:
        st.info(
            "No tasks match the current filters. Capture a note in Tab 1 or adjust filters.",
            icon=":material/task_alt:",
        )
        return

    st.caption(f"Showing **{len(tasks)}** task(s)")

    for t in tasks:
        tid = int(t["id"])
        is_done = t["status"] == "Done"
        badge = _urgency_badge(t, today)

        with st.container(border=True):
            top_check, top_main, top_edit, top_del = st.columns(
                [0.38, 5.4, 0.6, 0.6], vertical_alignment="center"
            )
            chk_key = f"chk_done_{tid}"
            with top_check:
                st.checkbox(
                    "Done",
                    value=is_done,
                    key=chk_key,
                    label_visibility="collapsed",
                    on_change=_on_toggle_status,
                    args=(tid, chk_key),
                )
            with top_main:
                title_md = f"~~{t['task']}~~" if is_done else f"**{t['task']}**"
                st.markdown(
                    f"{title_md} &nbsp; {badge} &nbsp; :gray-badge[:material/folder_open: {t['project_tag']}]"
                )
                st.caption(f":material/description: Source: **{t['note_title']}**")
            with top_edit:
                with st.popover(
                    "",
                    icon=":material/edit:",
                    help="Edit task wording",
                    use_container_width=True,
                ):
                    new_text = st.text_input(
                        "Task Description",
                        value=t["task"],
                        key=f"edit_task_txt_{tid}",
                    )
                    if st.button(
                        "Save Wording",
                        key=f"save_txt_{tid}",
                        type="primary",
                        use_container_width=True,
                    ):
                        try:
                            database.update_task(tid, task=new_text)
                            st.rerun()
                        except ValueError as err:
                            st.error(str(err), icon=":material/error:")
            with top_del:
                if st.button(
                    "",
                    icon=":material/delete:",
                    key=f"del_task_{tid}",
                    help="Delete this task",
                    use_container_width=True,
                ):
                    database.delete_task(tid)
                    st.rerun()

            if t["needs_clarification"]:
                warn_col, resolve_col = st.columns([4.3, 1.4], vertical_alignment="center")
                with warn_col:
                    note_msg = t["clarification_note"] or "Confirm owner and/or due date."
                    st.warning(
                        f"**Needs Clarification:** {note_msg}",
                        icon=":material/help:",
                    )
                with resolve_col:
                    if st.button(
                        "Clear Flag",
                        icon=":material/done:",
                        key=f"clr_flag_{tid}",
                        use_container_width=True,
                    ):
                        database.update_task(tid, clear_clarification=True)
                        st.rerun()

            # Inline editable fields (auto-clears needs_clarification once owner & due_date exist)
            e1, e2, e3, e4 = st.columns([1.8, 1.4, 1.2, 1.4])
            owner_key = f"owner_{tid}_{t['needs_clarification']}"
            due_key = f"due_{tid}_{t['needs_clarification']}"
            prio_key = f"prio_{tid}"
            proj_key = f"proj_{tid}"

            with e1:
                st.text_input(
                    "Owner",
                    value=t["owner"] or "",
                    placeholder="Unassigned",
                    key=owner_key,
                    on_change=_on_change_owner,
                    args=(tid, owner_key),
                )
            with e2:
                st.date_input(
                    "Due Date",
                    value=_parse_iso_date_or_none(t["due_date"]),
                    format="YYYY-MM-DD",
                    key=due_key,
                    on_change=_on_change_due_date,
                    args=(tid, due_key),
                )
            with e3:
                prio_idx = list(database.VALID_PRIORITIES).index(t["priority"])
                st.selectbox(
                    "Priority",
                    options=list(database.VALID_PRIORITIES),
                    index=prio_idx,
                    key=prio_key,
                    on_change=_on_change_priority,
                    args=(tid, prio_key),
                )
            with e4:
                st.text_input(
                    "Project Tag",
                    value=t["project_tag"],
                    key=proj_key,
                    on_change=_on_change_project_tag,
                    args=(tid, proj_key),
                )


def _render_plan_and_qa_tab(today_iso: str, active_key: Optional[str]) -> None:
    """Tab 3: Daily focus planner (left) and grounded Q&A over notes (right)."""
    col_plan, col_qa = st.columns(2, gap="large")

    with col_plan:
        st.subheader(":material/explore: Plan My Day")
        st.caption(
            "Synthesizes all open tasks into your Top 3 Priorities, Overdue Risks, "
            "and Items Blocked on Clarification."
        )
        if st.button(
            "Generate Today's Focus Plan",
            icon=":material/bolt:",
            type="primary",
            use_container_width=True,
        ):
            open_tasks = database.fetch_tasks(status="Open", today_iso=today_iso)
            with st.spinner("Building your daily focus plan..."):
                try:
                    st.session_state["daily_plan_md"] = ai_service.plan_my_day(
                        open_tasks=open_tasks,
                        today_iso=today_iso,
                        api_key=active_key,
                    )
                except AIServiceError as err:
                    st.error(str(err), icon=":material/error:")

        if st.session_state.get("daily_plan_md"):
            with st.container(border=True):
                st.markdown(st.session_state["daily_plan_md"])

    with col_qa:
        st.subheader(":material/forum: Ask My Notes")
        st.caption("Grounded answers citing exact saved note titles—never guesses.")

        st.markdown("**Suggested starter questions:**")
        selected_starter: Optional[str] = None
        for idx, starter in enumerate(STARTER_QUESTIONS):
            if st.button(
                starter,
                icon=":material/subdirectory_arrow_right:",
                key=f"starter_q_{idx}",
                use_container_width=True,
            ):
                selected_starter = starter
                st.session_state["qa_input"] = starter

        question = st.text_input(
            "Ask a question across your saved notes & tasks",
            key="qa_input",
            placeholder="e.g., Who owns the Stripe webhook retry and when is it due?",
        )

        ask_clicked = st.button("Ask Notes", icon=":material/search:", type="primary")
        query_to_run = selected_starter if selected_starter else (question if ask_clicked else None)

        if query_to_run is not None:
            notes, tasks = database.fetch_notes_and_tasks_for_qa()
            with st.spinner("Searching saved notes and grounding answer..."):
                try:
                    answer = ai_service.ask_my_notes(
                        question=query_to_run,
                        notes=notes,
                        tasks=tasks,
                        api_key=active_key,
                    )
                    st.session_state["qa_history"].insert(
                        0, {"question": query_to_run, "answer": answer}
                    )
                except AIServiceError as err:
                    st.error(str(err), icon=":material/error:")

        history: list[dict[str, str]] = st.session_state.get("qa_history", [])
        if history:
            if st.button("Clear Q&A History"):
                st.session_state["qa_history"] = []
                st.rerun()

            for entry in history:
                with st.container(border=True):
                    st.markdown(f"**Q:** {entry['question']}")
                    st.markdown(entry["answer"])


def _render_archive_tab() -> None:
    """Tab 4: Expandable cards for all saved notes with summary, raw text, and delete."""
    st.subheader("Saved Notes Archive")
    notes = database.fetch_all_notes()

    if not notes:
        st.info(
            "No notes saved yet. Head to **Capture Note** to analyse and save your first note!",
            icon=":material/inventory_2:",
        )
        return

    st.caption(f"**{len(notes)}** saved note(s)")

    for idx, note in enumerate(notes):
        nid = int(note["id"])
        created_display = str(note["created_at"])[:16].replace("T", " ")
        header = (
            f"{note['title']}  —  {created_display} UTC  "
            f"({note['task_count']} tasks, {note['open_task_count']} open)"
        )
        with st.expander(header, expanded=(idx == 0), icon=":material/article:"):
            st.markdown("**AI Summary**")
            st.write(note["summary"])

            with st.popover("View Raw Note Text", icon=":material/subject:"):
                st.text(note["raw_text"])

            if st.button(
                "Delete Note & Linked Tasks",
                icon=":material/delete:",
                key=f"del_note_{nid}",
            ):
                database.delete_note(nid)
                st.rerun()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="KlevaNotes",
        page_icon=":material/layers:",
        layout="wide",
    )
    _inject_custom_styles()
    database.init_db()
    _init_session_state()

    today = date.today()
    today_iso = today.isoformat()

    active_key = _render_sidebar(today_iso)

    st.markdown(
        f'<div class="mobile-top-brand">{LUCIDE_LAYERS_SVG}<span>KlevaNotes</span></div>',
        unsafe_allow_html=True,
    )

    tab_capture, tab_hub, tab_plan_qa, tab_archive = st.tabs(
        [
            ":material/edit_note: 1. Capture Note",
            ":material/task_alt: 2. Action Hub",
            ":material/psychology: 3. Plan My Day & Ask Notes",
            ":material/inventory_2: 4. Saved Notes Archive",
        ]
    )

    with tab_capture:
        _render_capture_tab(today_iso, active_key)

    with tab_hub:
        _render_action_hub_tab(today, today_iso)

    with tab_plan_qa:
        _render_plan_and_qa_tab(today_iso, active_key)

    with tab_archive:
        _render_archive_tab()


if __name__ == "__main__":
    main()
