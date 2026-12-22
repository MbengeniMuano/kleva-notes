"""Unit tests for database CRUD/filtering/sorting, Pydantic edge cases, and AI error handling."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

# Ensure project root is importable regardless of how pytest is invoked
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import ai_service
import database
from ai_service import AIServiceError, ActionItem, NoteAnalysis


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    """Provide a fresh, initialized temporary SQLite database per test."""
    db_file = tmp_path / "test_organiser.db"
    database.init_db(db_file)
    return db_file


# ---------------------------------------------------------------------------
# 1. Database CRUD, Foreign-Key Cascade & Metrics
# ---------------------------------------------------------------------------


def test_save_note_bulk_insert_and_owner_normalization(temp_db: Path) -> None:
    note_id = database.save_note_with_tasks(
        title="Sprint 24 Standup",
        raw_text="Priya handles Stripe retry; someone needs to check logs.",
        summary="Team reviewed billing tasks and log monitoring.",
        tasks=[
            {
                "task": "Finalize Stripe webhook retry",
                "owner": "Priya",
                "due_date": "2026-12-23",
                "priority": "High",
                "project_tag": "Billing",
                "needs_clarification": False,
                "clarification_note": None,
            },
            {
                "task": "Investigate staging gateway logs",
                "owner": "Unassigned",  # UI placeholder should be stored as NULL
                "due_date": "",
                "priority": "Medium",
                "project_tag": "",
                "needs_clarification": True,
                "clarification_note": "Confirm owner and exact deadline.",
            },
            {
                "task": "   ",  # Blank preview row should be skipped cleanly
            },
        ],
        db_path=temp_db,
    )

    assert note_id > 0

    notes = database.fetch_all_notes(db_path=temp_db)
    assert len(notes) == 1
    assert notes[0]["title"] == "Sprint 24 Standup"
    assert notes[0]["task_count"] == 2
    assert notes[0]["open_task_count"] == 2

    tasks = database.fetch_tasks(today_iso="2026-12-22", db_path=temp_db)
    assert len(tasks) == 2

    unassigned_task = next(t for t in tasks if "gateway logs" in t["task"])
    assert unassigned_task["owner"] is None
    assert unassigned_task["due_date"] is None
    assert unassigned_task["project_tag"] == "General"
    assert unassigned_task["needs_clarification"] == 1
    assert unassigned_task["note_title"] == "Sprint 24 Standup"


def test_foreign_key_cascade_on_note_delete(temp_db: Path) -> None:
    note_id = database.save_note_with_tasks(
        title="Temporary Note",
        raw_text="Raw content",
        summary="Short summary",
        tasks=[
            {"task": "Task A", "owner": "Maya", "due_date": "2026-12-25", "priority": "Low"},
            {"task": "Task B", "owner": "Liam", "due_date": "2026-12-26", "priority": "High"},
        ],
        db_path=temp_db,
    )

    assert len(database.fetch_tasks(db_path=temp_db)) == 2
    assert database.delete_note(note_id, db_path=temp_db) is True
    assert database.fetch_all_notes(db_path=temp_db) == []
    assert database.fetch_tasks(db_path=temp_db) == []


def test_filters_search_smart_sorting_and_metrics(temp_db: Path) -> None:
    today = "2026-12-22"
    database.save_note_with_tasks(
        title="Q4 Launch Checklist",
        raw_text="Mixed urgency items for launch.",
        summary="Checklist covering auth, docs, billing, and infra.",
        tasks=[
            {
                "task": "No-date low task",
                "owner": "Jordan",
                "due_date": None,
                "priority": "Low",
                "project_tag": "Docs",
                "needs_clarification": True,
                "clarification_note": "Confirm deadline",
            },
            {
                "task": "Future scheduled medium task",
                "owner": "Maya",
                "due_date": "2027-01-10",
                "priority": "Medium",
                "project_tag": "Analytics",
            },
            {
                "task": "High priority unscheduled task",
                "owner": None,
                "due_date": None,
                "priority": "High",
                "project_tag": "Security",
                "needs_clarification": True,
                "clarification_note": "Confirm owner and deadline",
            },
            {
                "task": "Due tomorrow task",
                "owner": "Priya",
                "due_date": "2026-12-23",
                "priority": "Medium",
                "project_tag": "Billing",
            },
            {
                "task": "Overdue task",
                "owner": "Liam",
                "due_date": "2026-12-19",
                "priority": "Low",
                "project_tag": "Auth",
            },
            {
                "task": "Completed historical task",
                "owner": "Sam",
                "due_date": "2026-12-15",
                "priority": "High",
                "project_tag": "Auth",
                "status": "Done",
            },
        ],
        db_path=temp_db,
    )

    # Verify smart sort order: Overdue -> Due Soon -> High Priority -> Future -> No Due Date -> Done
    ordered = database.fetch_tasks(today_iso=today, db_path=temp_db)
    assert [t["task"] for t in ordered] == [
        "Overdue task",
        "Due tomorrow task",
        "High priority unscheduled task",
        "Future scheduled medium task",
        "No-date low task",
        "Completed historical task",
    ]

    # Filter checks
    overdue = database.fetch_tasks(overdue_only=True, today_iso=today, db_path=temp_db)
    assert [t["task"] for t in overdue] == ["Overdue task"]

    clarify = database.fetch_tasks(needs_clarification_only=True, today_iso=today, db_path=temp_db)
    assert len(clarify) == 2

    auth_open = database.fetch_tasks(
        status="Open", project_tag="Auth", today_iso=today, db_path=temp_db
    )
    assert [t["task"] for t in auth_open] == ["Overdue task"]

    searched = database.fetch_tasks(search_query="Checklist", today_iso=today, db_path=temp_db)
    assert len(searched) == 6  # Matches parent note title

    # Sidebar metrics check
    metrics = database.get_task_metrics(today_iso=today, db_path=temp_db)
    assert metrics == {
        "open_tasks": 5,
        "overdue_tasks": 1,
        "needs_review": 2,
        "completed_tasks": 1,
    }


def test_inline_update_auto_clears_needs_clarification(temp_db: Path) -> None:
    database.save_note_with_tasks(
        title="Client Escalation",
        raw_text="Somebody fix login soon.",
        summary="Login bug raised by client.",
        tasks=[
            {
                "task": "Fix Safari SSO redirect loop",
                "owner": None,
                "due_date": None,
                "priority": "High",
                "project_tag": "Auth",
                "needs_clarification": True,
                "clarification_note": "Confirm owner and exact deadline.",
            }
        ],
        db_path=temp_db,
    )

    task_id = database.fetch_tasks(db_path=temp_db)[0]["id"]

    # Step 1: Assign owner only -> still missing due_date, so flag stays 1
    assert database.update_task(task_id, owner="Liam", db_path=temp_db) is True
    after_owner = database.fetch_tasks(db_path=temp_db)[0]
    assert after_owner["owner"] == "Liam"
    assert after_owner["needs_clarification"] == 1

    # Step 2: Fill in due_date -> both owner & due_date present, auto-clears flag & note
    assert database.update_task(task_id, due_date="2026-12-24", db_path=temp_db) is True
    after_both = database.fetch_tasks(db_path=temp_db)[0]
    assert after_both["due_date"] == "2026-12-24"
    assert after_both["needs_clarification"] == 0
    assert after_both["clarification_note"] is None

    # Step 3: Mark Done and then delete
    assert database.update_task(task_id, status="Done", db_path=temp_db) is True
    assert database.fetch_tasks(db_path=temp_db)[0]["status"] == "Done"
    assert database.delete_task(task_id, db_path=temp_db) is True
    assert database.fetch_tasks(db_path=temp_db) == []


# ---------------------------------------------------------------------------
# 2. Pydantic v2 Schema Validation & Edge Cases
# ---------------------------------------------------------------------------


def test_action_item_clean_and_vague_edge_cases() -> None:
    clean = ActionItem(
        task="Deploy invoice PDF hotfix",
        owner="Priya",
        due_date="2026-12-24",
        priority="High",
        project_tag="Billing",
        needs_clarification=False,
    )
    assert clean.owner == "Priya"
    assert clean.due_date == "2026-12-24"
    assert clean.needs_clarification is False
    assert clean.clarification_note is None

    # Vague owner ("somebody") and non-ISO deadline ("ASAP") must normalize to None
    # and enforce needs_clarification=True with a non-empty clarification_note.
    vague = ActionItem(
        task="Fix SSO login bug",
        owner="somebody",
        due_date="ASAP",
        priority="High",
        project_tag="   ",
        needs_clarification=False,
    )
    assert vague.owner is None
    assert vague.due_date is None
    assert vague.project_tag == "General"
    assert vague.needs_clarification is True
    assert vague.clarification_note == "Confirm owner and exact deadline."


def test_pydantic_rejects_invalid_priority_or_empty_fields() -> None:
    with pytest.raises(ValidationError):
        ActionItem(task="Valid task", priority="CRITICAL")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ActionItem(task="   ")

    with pytest.raises(ValidationError):
        NoteAnalysis(title="", summary="Valid summary", action_items=[])


# ---------------------------------------------------------------------------
# 3. AI Service Reliability, Error Handling & Sample Notes Check
# ---------------------------------------------------------------------------


def test_ai_service_missing_key_and_empty_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(ai_service, "_read_streamlit_secret", lambda _k: None)

    with pytest.raises(AIServiceError, match="Missing Gemini API key"):
        ai_service.analyze_note("Liam will rotate keys by 2026-12-24.", "2026-12-22")

    with pytest.raises(AIServiceError, match="paste or load a note"):
        ai_service.analyze_note("   ", "2026-12-22", api_key="test-key")

    with pytest.raises(AIServiceError, match="enter a question"):
        ai_service.ask_my_notes("  ", [], [], api_key="test-key")

    # Zero-state short-circuits require no API call
    assert "No Open Tasks" in ai_service.plan_my_day([], "2026-12-22")
    assert "no saved notes" in ai_service.ask_my_notes("What is overdue?", [], []).lower()


def test_analyze_note_structured_output_with_mock_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_call: dict = {}

    payload = {
        "title": "Mobile Launch Voice Sync",
        "summary": "Elena is sending iOS screenshots tomorrow. Sam owns support docs.",
        "action_items": [
            {
                "task": "Send final iOS App Store screenshots",
                "owner": "Elena",
                "due_date": "2026-12-23",
                "priority": "High",
                "project_tag": "Mobile-Release",
                "needs_clarification": False,
                "clarification_note": None,
            },
            {
                "task": "Check whether old Firebase test bucket is still needed",
                "owner": "Sam",
                "due_date": "later",
                "priority": "Low",
                "project_tag": "Infra",
                "needs_clarification": False,
                "clarification_note": None,
            },
        ],
    }

    class FakeModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> object:
            captured_call["model"] = model
            captured_call["contents"] = contents
            captured_call["config"] = config
            return SimpleNamespace(text=json.dumps(payload))

    monkeypatch.setattr(
        ai_service, "_get_client", lambda _api_key=None: SimpleNamespace(models=FakeModels())
    )

    result = ai_service.analyze_note(
        "Elena screenshots tomorrow; Sam check Firebase bucket later.",
        today_iso="2026-12-22",
        api_key="fake-key",
    )

    assert isinstance(result, NoteAnalysis)
    assert result.title == "Mobile Launch Voice Sync"
    assert len(result.action_items) == 2
    # Second item had vague date "later" -> normalized to None + needs_clarification=True
    assert result.action_items[1].due_date is None
    assert result.action_items[1].needs_clarification is True
    assert captured_call["config"].temperature == pytest.approx(0.1)
    assert captured_call["config"].response_mime_type == "application/json"
    assert captured_call["config"].response_schema is NoteAnalysis


def test_sample_notes_exist_and_non_empty() -> None:
    samples_dir = ROOT_DIR / "samples"
    expected = [
        "01_team_standup.txt",
        "02_messy_voice_transcript.txt",
        "03_ambiguous_client_notes.txt",
    ]
    for filename in expected:
        path = samples_dir / filename
        assert path.is_file(), f"Missing sample file: {filename}"
        assert len(path.read_text(encoding="utf-8").strip()) > 100


def test_plan_my_day_and_ask_my_notes_workflows(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    class FakeModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> object:
            calls.append({"model": model, "contents": contents, "config": config})
            if "daily focus plan" in contents:
                return SimpleNamespace(
                    text="1. **Top 3 Priorities for Today**\n- Rotate OAuth secret"
                )
            return SimpleNamespace(
                text="Liam owns rotating the OAuth secret [Sprint 24 Standup]."
            )

    monkeypatch.setattr(
        ai_service, "_get_client", lambda _api_key=None: SimpleNamespace(models=FakeModels())
    )

    plan = ai_service.plan_my_day(
        [{"id": 1, "task": "Rotate OAuth secret", "owner": "Liam", "due_date": "2026-12-19"}],
        today_iso="2026-12-22",
        api_key="fake-key",
    )
    assert "Top 3 Priorities" in plan

    answer = ai_service.ask_my_notes(
        "Who owns the OAuth secret rotation?",
        notes=[{"title": "Sprint 24 Standup", "summary": "Auth & billing", "raw_text": "Liam OAuth"}],
        tasks=[{"task": "Rotate OAuth secret", "owner": "Liam", "note_title": "Sprint 24 Standup"}],
        api_key="fake-key",
    )
    assert "[Sprint 24 Standup]" in answer
    assert len(calls) == 2


def test_csv_and_markdown_exports() -> None:
    import app

    sample_tasks = [
        {
            "id": 7,
            "status": "Open",
            "task": "Fix Safari SSO redirect loop",
            "owner": None,
            "due_date": None,
            "priority": "High",
            "project_tag": "Auth",
            "needs_clarification": 1,
            "clarification_note": "Confirm owner and exact deadline.",
            "note_title": "Northstar Health Call",
        }
    ]
    csv_out = app._tasks_to_csv(sample_tasks)
    assert "Unassigned" in csv_out
    assert "Fix Safari SSO redirect loop" in csv_out

    md_out = app._tasks_to_markdown(sample_tasks, "2026-12-22")
    assert "- [ ] **Fix Safari SSO redirect loop**" in md_out
    assert "`Unassigned`" in md_out
    assert "Needs clarification" in md_out


def test_streamlit_apptest_sample_load_and_graceful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    # Isolate relative organiser.db inside tmp_path and clear API key
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    at = AppTest.from_file(str(ROOT_DIR / "app.py")).run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 4

    # Click "Load Sample Note" and confirm text area populates without state errors
    load_btn = next(b for b in at.button if "Load Sample Note" in b.label)
    load_btn.click().run(timeout=15)
    assert not at.exception
    assert "Sprint 24 Engineering Standup" in at.session_state["capture_raw_text"]

    # Click "Analyse Note" without an API key -> must show st.error, never an unhandled traceback
    analyse_btn = next(b for b in at.button if "Analyse Note" in b.label)
    analyse_btn.click().run(timeout=15)
    assert not at.exception
    assert any("Missing Gemini API key" in err.value for err in at.error)


def test_automatic_404_deprecated_model_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    attempted_models: list[str] = []
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    payload = {
        "title": "Fallback Model Test",
        "summary": "Verified automatic fallback when a retired model returns 404.",
        "action_items": [],
    }

    class RetiredModelError(Exception):
        code = 404

    class FakeModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> object:
            attempted_models.append(model)
            if model == "gemini-2.5-flash":
                raise RetiredModelError(
                    "404 NOT_FOUND: models/gemini-2.5-flash is no longer available to new users."
                )
            return SimpleNamespace(text=json.dumps(payload))

    monkeypatch.setattr(
        ai_service, "_get_client", lambda _api_key=None: SimpleNamespace(models=FakeModels())
    )

    result = ai_service.analyze_note(
        "Quick status sync with no action items.",
        today_iso="2026-12-22",
        api_key="fake-key",
    )
    assert result.title == "Fallback Model Test"
    assert attempted_models == ["gemini-2.5-flash", "gemini-3.5-flash-lite"]


def test_transcribe_audio_note_validation_and_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(AIServiceError, match="empty"):
        ai_service.transcribe_audio_note(b"", "clip.mp3", api_key="fake-key")

    captured: dict = {}

    class FakeModels:
        def generate_content(self, *, model: str, contents: list, config: object) -> object:
            captured["contents"] = contents
            return SimpleNamespace(text="Elena will send iOS screenshots tomorrow morning.")

    monkeypatch.setattr(
        ai_service, "_get_client", lambda _api_key=None: SimpleNamespace(models=FakeModels())
    )

    transcript = ai_service.transcribe_audio_note(
        b"\x00\x01fake-m4a-bytes",
        filename="standup_memo.m4a",
        api_key="fake-key",
    )
    assert "Elena" in transcript
    assert captured["contents"][0].inline_data.mime_type == "audio/mp4"


def test_ics_calendar_export_and_inline_task_project_edits(temp_db: Path) -> None:
    import app

    database.save_note_with_tasks(
        title="Release Sync",
        raw_text="Priya ships webhook retry; Sam checks logs.",
        summary="Release sync tasks.",
        tasks=[
            {
                "task": "Ship webhook retry, v2",
                "owner": "Priya",
                "due_date": "2026-12-24",
                "priority": "High",
                "project_tag": "Billing",
            },
            {
                "task": "Unscheduled backlog cleanup",
                "owner": "Sam",
                "due_date": None,
                "priority": "Low",
                "project_tag": "Infra",
            },
            {
                "task": "Already done task",
                "owner": "Maya",
                "due_date": "2026-12-20",
                "priority": "Medium",
                "project_tag": "Analytics",
                "status": "Done",
            },
        ],
        db_path=temp_db,
    )

    tasks = database.fetch_tasks(today_iso="2026-12-22", db_path=temp_db)
    ics = app._tasks_to_ics(tasks, "2026-12-22")

    assert "BEGIN:VCALENDAR" in ics
    assert ics.count("BEGIN:VEVENT") == 1  # Only Open tasks with a due_date are exported
    assert "DTSTART;VALUE=DATE:20261224" in ics
    assert "DTEND;VALUE=DATE:20261225" in ics
    assert r"SUMMARY:[High] Ship webhook retry\, v2" in ics

    # Verify inline task wording & project_tag editing
    target_id = next(t["id"] for t in tasks if "webhook" in t["task"])
    assert (
        database.update_task(
            target_id,
            task="Ship Stripe webhook retry handler",
            project_tag="Payments-Core",
            db_path=temp_db,
        )
        is True
    )
    updated = next(t for t in database.fetch_tasks(db_path=temp_db) if t["id"] == target_id)
    assert updated["task"] == "Ship Stripe webhook retry handler"
    assert updated["project_tag"] == "Payments-Core"



