"""SQLite data access layer for the KlevaNotes AI Organiser application.

Uses Python's built-in ``sqlite3`` module with relational foreign keys enabled
so deleting a note automatically cascades to its extracted tasks.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

DEFAULT_DB_PATH = Path("organiser.db")

VALID_PRIORITIES = ("High", "Medium", "Low")
VALID_STATUSES = ("Open", "Done")

# Sentinel used in update_task() to distinguish omitted kwargs from explicit None
_UNSET: Any = object()


def _utc_now_iso() -> str:
    """Return current UTC timestamp in concise ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _today_iso(today_iso: Optional[str] = None) -> str:
    """Return validated YYYY-MM-DD date string, defaulting to local today."""
    if today_iso:
        date.fromisoformat(today_iso)
        return today_iso
    return date.today().isoformat()


def _normalize_owner(owner: Optional[str]) -> Optional[str]:
    """Normalize blank or UI placeholder owners to None (stored as SQL NULL)."""
    if owner is None:
        return None
    cleaned = str(owner).strip()
    if not cleaned or cleaned.lower() in {"unassigned", "none", "null", "n/a"}:
        return None
    return cleaned


def _normalize_due_date(due_date: Any) -> Optional[str]:
    """Normalize due_date to validated YYYY-MM-DD string or None."""
    if due_date is None:
        return None
    if isinstance(due_date, datetime):
        return due_date.date().isoformat()
    if isinstance(due_date, date):
        return due_date.isoformat()

    cleaned = str(due_date).strip()
    if not cleaned or cleaned.lower() in {"none", "null", "n/a", "nat", "tbd"}:
        return None
    # Validate strict ISO YYYY-MM-DD format so SQLite lexical comparisons are reliable
    return date.fromisoformat(cleaned).isoformat()


@contextmanager
def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with Row access, foreign keys, and transaction handling."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    # SQLite disables foreign key constraints per-connection by default
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create the notes and tasks tables (and indexes) if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                note_id INTEGER REFERENCES notes(id) ON DELETE CASCADE,
                task TEXT NOT NULL,
                owner TEXT NULL,
                due_date TEXT NULL,
                priority TEXT NOT NULL DEFAULT 'Medium'
                    CHECK (priority IN ('High', 'Medium', 'Low')),
                project_tag TEXT NOT NULL DEFAULT 'General',
                status TEXT NOT NULL DEFAULT 'Open'
                    CHECK (status IN ('Open', 'Done')),
                needs_clarification INTEGER NOT NULL DEFAULT 0
                    CHECK (needs_clarification IN (0, 1)),
                clarification_note TEXT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_tasks_note_id ON tasks(note_id);
            CREATE INDEX IF NOT EXISTS idx_tasks_status_due ON tasks(status, due_date);
            """
        )


def save_note_with_tasks(
    title: str,
    raw_text: str,
    summary: str,
    tasks: list[dict[str, Any]],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Persist a note and bulk-insert its extracted tasks in a single transaction.

    Returns the newly created ``note_id``.
    """
    clean_title = (title or "").strip()
    clean_raw = (raw_text or "").strip()
    clean_summary = (summary or "").strip()

    if not clean_title:
        raise ValueError("Note title cannot be empty.")
    if not clean_raw:
        raise ValueError("Note raw_text cannot be empty.")
    if not clean_summary:
        clean_summary = "No summary provided."

    timestamp = _utc_now_iso()

    prepared_tasks: list[tuple[Any, ...]] = []
    for item in tasks:
        task_text = str(item.get("task") or "").strip()
        if not task_text:
            continue  # Skip blank rows removed or emptied during user preview

        owner = _normalize_owner(item.get("owner"))
        due_date = _normalize_due_date(item.get("due_date"))

        priority = str(item.get("priority") or "Medium").strip()
        if priority not in VALID_PRIORITIES:
            raise ValueError(f"Invalid priority '{priority}'. Expected one of {VALID_PRIORITIES}.")

        project_tag = str(item.get("project_tag") or "General").strip() or "General"

        status = str(item.get("status") or "Open").strip()
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Expected one of {VALID_STATUSES}.")

        raw_flag = bool(item.get("needs_clarification", False))
        clarification_note = (str(item.get("clarification_note") or "").strip()) or None
        if not raw_flag:
            clarification_note = None

        prepared_tasks.append(
            (
                task_text,
                owner,
                due_date,
                priority,
                project_tag,
                status,
                int(raw_flag),
                clarification_note,
                timestamp,
            )
        )

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO notes (title, raw_text, summary, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (clean_title, clean_raw, clean_summary, timestamp),
        )
        note_id = int(cursor.lastrowid)

        if prepared_tasks:
            conn.executemany(
                """
                INSERT INTO tasks (
                    note_id, task, owner, due_date, priority,
                    project_tag, status, needs_clarification,
                    clarification_note, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(note_id, *row) for row in prepared_tasks],
            )

    return note_id


def fetch_tasks(
    *,
    status: Optional[str] = None,
    priority: Optional[str] = None,
    project_tag: Optional[str] = None,
    overdue_only: bool = False,
    needs_clarification_only: bool = False,
    search_query: Optional[str] = None,
    today_iso: Optional[str] = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch tasks with optional filters and smart urgency sorting.

    Smart sort order (Open tasks ahead of Done tasks):
      0. Overdue (due_date < today)
      1. Due Soon (today <= due_date <= today + 3 days)
      2. High Priority
      3. Future Due Date (Medium/Low priority with due_date > today + 3 days)
      4. No Due Date (Medium/Low priority with NULL due_date)
    """
    ref_today = _today_iso(today_iso)

    where_clauses: list[str] = []
    params: dict[str, Any] = {"today": ref_today}

    if status and status != "All":
        where_clauses.append("t.status = :status")
        params["status"] = status

    if priority and priority != "All":
        where_clauses.append("t.priority = :priority")
        params["priority"] = priority

    if project_tag and project_tag != "All":
        where_clauses.append("t.project_tag = :project_tag")
        params["project_tag"] = project_tag

    if overdue_only:
        where_clauses.append(
            "t.status = 'Open' AND t.due_date IS NOT NULL AND t.due_date < :today"
        )

    if needs_clarification_only:
        where_clauses.append("t.needs_clarification = 1")

    if search_query and search_query.strip():
        params["search"] = f"%{search_query.strip()}%"
        where_clauses.append(
            """(
                t.task LIKE :search
                OR COALESCE(t.owner, '') LIKE :search
                OR t.project_tag LIKE :search
                OR COALESCE(t.clarification_note, '') LIKE :search
                OR COALESCE(n.title, '') LIKE :search
            )"""
        )

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    query = f"""
        SELECT
            t.id,
            t.note_id,
            COALESCE(n.title, 'Deleted Note') AS note_title,
            t.task,
            t.owner,
            t.due_date,
            t.priority,
            t.project_tag,
            t.status,
            t.needs_clarification,
            t.clarification_note,
            t.created_at
        FROM tasks t
        LEFT JOIN notes n ON t.note_id = n.id
        {where_sql}
        ORDER BY
            CASE WHEN t.status = 'Open' THEN 0 ELSE 1 END ASC,
            CASE
                WHEN t.due_date IS NOT NULL AND t.due_date < :today THEN 0
                WHEN t.due_date IS NOT NULL AND t.due_date <= date(:today, '+3 days') THEN 1
                WHEN t.priority = 'High' THEN 2
                WHEN t.due_date IS NOT NULL THEN 3
                ELSE 4
            END ASC,
            CASE WHEN t.due_date IS NULL THEN 1 ELSE 0 END ASC,
            t.due_date ASC,
            CASE t.priority
                WHEN 'High' THEN 0
                WHEN 'Medium' THEN 1
                ELSE 2
            END ASC,
            t.id DESC
    """

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def update_task(
    task_id: int,
    *,
    task: Optional[str] = None,
    owner: Any = _UNSET,
    due_date: Any = _UNSET,
    priority: Optional[str] = None,
    project_tag: Optional[str] = None,
    status: Optional[str] = None,
    clear_clarification: bool = False,
    needs_clarification: Optional[bool] = None,
    clarification_note: Any = _UNSET,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> bool:
    """Update fields on an existing task.

    Automatically clears ``needs_clarification`` and ``clarification_note``
    once both ``owner`` and ``due_date`` are present, or when
    ``clear_clarification=True`` is explicitly passed.
    """
    with get_connection(db_path) as conn:
        existing_row = conn.execute(
            "SELECT * FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
        if existing_row is None:
            return False

        current = dict(existing_row)

        new_task = current["task"] if task is None else task.strip()
        if not new_task:
            raise ValueError("Task description cannot be empty.")

        new_owner = (
            current["owner"] if owner is _UNSET else _normalize_owner(owner)
        )
        new_due_date = (
            current["due_date"]
            if due_date is _UNSET
            else _normalize_due_date(due_date)
        )

        new_priority = current["priority"] if priority is None else priority.strip()
        if new_priority not in VALID_PRIORITIES:
            raise ValueError(
                f"Invalid priority '{new_priority}'. Expected one of {VALID_PRIORITIES}."
            )

        new_project_tag = (
            current["project_tag"]
            if project_tag is None
            else (project_tag.strip() or "General")
        )

        new_status = current["status"] if status is None else status.strip()
        if new_status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{new_status}'. Expected one of {VALID_STATUSES}."
            )

        # Determine updated clarification state
        new_flag = int(current["needs_clarification"])
        new_clarification_note = (
            current["clarification_note"]
            if clarification_note is _UNSET
            else ((str(clarification_note).strip()) if clarification_note else None)
        )

        if needs_clarification is not None:
            new_flag = int(bool(needs_clarification))
            if not new_flag:
                new_clarification_note = None

        # Auto-clear clarification flag once both owner and due_date are filled,
        # unless the caller explicitly set needs_clarification=True in this call.
        both_resolved = new_owner is not None and new_due_date is not None
        if clear_clarification or (both_resolved and needs_clarification is not True):
            new_flag = 0
            new_clarification_note = None

        conn.execute(
            """
            UPDATE tasks
            SET task = ?,
                owner = ?,
                due_date = ?,
                priority = ?,
                project_tag = ?,
                status = ?,
                needs_clarification = ?,
                clarification_note = ?
            WHERE id = ?
            """,
            (
                new_task,
                new_owner,
                new_due_date,
                new_priority,
                new_project_tag,
                new_status,
                new_flag,
                new_clarification_note,
                task_id,
            ),
        )
        return True


def delete_task(task_id: int, db_path: str | Path = DEFAULT_DB_PATH) -> bool:
    """Delete a single task by ID. Returns True if a row was deleted."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        return cursor.rowcount > 0


def delete_note(note_id: int, db_path: str | Path = DEFAULT_DB_PATH) -> bool:
    """Delete a note by ID (linked tasks are removed via ON DELETE CASCADE)."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        return cursor.rowcount > 0


def fetch_all_notes(db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Fetch all saved notes (newest first) with total and open task counts."""
    query = """
        SELECT
            n.id,
            n.title,
            n.raw_text,
            n.summary,
            n.created_at,
            COUNT(t.id) AS task_count,
            COALESCE(SUM(CASE WHEN t.status = 'Open' THEN 1 ELSE 0 END), 0) AS open_task_count
        FROM notes n
        LEFT JOIN tasks t ON t.note_id = n.id
        GROUP BY n.id
        ORDER BY n.created_at DESC, n.id DESC
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query).fetchall()
        return [dict(row) for row in rows]


def fetch_notes_and_tasks_for_qa(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return all saved notes and tasks for grounded Q&A context."""
    notes = fetch_all_notes(db_path=db_path)
    tasks = fetch_tasks(db_path=db_path)
    return notes, tasks


def fetch_project_tags(db_path: str | Path = DEFAULT_DB_PATH) -> list[str]:
    """Return sorted distinct project tags across all saved tasks."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT DISTINCT project_tag FROM tasks ORDER BY project_tag ASC"
        ).fetchall()
        return [str(row["project_tag"]) for row in rows if row["project_tag"]]


def get_task_metrics(
    today_iso: Optional[str] = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Compute sidebar quick status counts: Open, Overdue, Needs Review, Completed."""
    ref_today = _today_iso(today_iso)
    query = """
        SELECT
            COALESCE(SUM(CASE WHEN status = 'Open' THEN 1 ELSE 0 END), 0) AS open_tasks,
            COALESCE(
                SUM(
                    CASE
                        WHEN status = 'Open' AND due_date IS NOT NULL AND due_date < ?
                        THEN 1 ELSE 0
                    END
                ),
                0
            ) AS overdue_tasks,
            COALESCE(
                SUM(
                    CASE
                        WHEN status = 'Open' AND needs_clarification = 1
                        THEN 1 ELSE 0
                    END
                ),
                0
            ) AS needs_review,
            COALESCE(SUM(CASE WHEN status = 'Done' THEN 1 ELSE 0 END), 0) AS completed_tasks
        FROM tasks
    """
    with get_connection(db_path) as conn:
        row = conn.execute(query, (ref_today,)).fetchone()
        if row is None:
            return {
                "open_tasks": 0,
                "overdue_tasks": 0,
                "needs_review": 0,
                "completed_tasks": 0,
            }
        return {
            "open_tasks": int(row["open_tasks"]),
            "overdue_tasks": int(row["overdue_tasks"]),
            "needs_review": int(row["needs_review"]),
            "completed_tasks": int(row["completed_tasks"]),
        }
