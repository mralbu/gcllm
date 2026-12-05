"""SQLite storage for commits, model runs, and grades."""

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS commits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    repo TEXT NOT NULL,
    sha TEXT,
    created_at TEXT NOT NULL,
    diff_stat TEXT NOT NULL,
    diff TEXT NOT NULL,
    human_message TEXT,
    UNIQUE(repo, sha)
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    commit_id INTEGER NOT NULL REFERENCES commits(id),
    model TEXT NOT NULL,
    prompt_name TEXT NOT NULL,
    prompt_sha TEXT NOT NULL,
    draft TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS grades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    grader TEXT NOT NULL,
    passed INTEGER NOT NULL,
    score REAL NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, grader)
);
"""


@dataclass(frozen=True)
class CommitRow:
    id: int
    source: str
    repo: str
    sha: str | None
    diff_stat: str
    diff: str
    human_message: str | None

    @property
    def prompt_input(self) -> str:
        return f"{self.diff_stat}\n\n{self.diff}" if self.diff_stat else self.diff


@dataclass(frozen=True)
class RunRow:
    id: int
    commit_id: int
    model: str
    prompt_name: str
    prompt_sha: str
    draft: str
    latency_ms: int
    outcome: str
    repo: str
    diff_stat: str
    diff: str
    human_message: str | None


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def default_db_path() -> Path:
    override = os.environ.get("GCLLM_DB")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "gcllm" / "gcllm.db"


class Database:
    """Thin wrapper around a single SQLite file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def insert_commit(
        self,
        *,
        source: str,
        repo: str,
        sha: str | None,
        diff_stat: str,
        diff: str,
        human_message: str | None,
        created_at: str | None = None,
    ) -> int | None:
        """Insert a commit; returns its row id or None if `(repo, sha)` already exists."""
        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO commits
                (source, repo, sha, created_at, diff_stat, diff, human_message)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (source, repo, sha, created_at or utc_now(), diff_stat, diff, human_message),
        )
        self.conn.commit()
        if cur.rowcount == 0:
            return None
        return cur.lastrowid

    def insert_run(
        self,
        *,
        commit_id: int,
        model: str,
        prompt_name: str,
        prompt_sha: str,
        draft: str,
        latency_ms: int,
        outcome: str,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO runs
                (commit_id, model, prompt_name, prompt_sha, draft, latency_ms, outcome, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (commit_id, model, prompt_name, prompt_sha, draft, latency_ms, outcome, utc_now()),
        )
        self.conn.commit()
        assert cur.lastrowid is not None
        return cur.lastrowid

    def upsert_grade(
        self,
        *,
        run_id: int,
        grader: str,
        passed: bool,
        score: float,
        details: dict[str, Any],
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO grades (run_id, grader, passed, score, details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, grader) DO UPDATE SET
                passed = excluded.passed,
                score = excluded.score,
                details_json = excluded.details_json,
                created_at = excluded.created_at
            """,
            (run_id, grader, int(passed), score, json.dumps(details), utc_now()),
        )
        self.conn.commit()

    def commits_pending_eval(
        self, model: str, prompt_sha: str, limit: int | None = None
    ) -> list[CommitRow]:
        """Return committed changes that do not yet have a run for `(model, prompt_sha)`."""
        sql = """
            SELECT c.id, c.source, c.repo, c.sha, c.diff_stat, c.diff, c.human_message
            FROM commits c
            WHERE c.human_message IS NOT NULL
              AND NOT EXISTS (
                  SELECT 1 FROM runs r
                  WHERE r.commit_id = c.id AND r.model = ? AND r.prompt_sha = ?
              )
            ORDER BY c.id ASC
        """
        params: list[Any] = [model, prompt_sha]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [CommitRow(**dict(row)) for row in rows]

    def runs_pending_grade(
        self, grader: str, model: str | None = None, limit: int | None = None
    ) -> list[RunRow]:
        """Return runs with a reference human message that lack a grade from `grader`."""
        sql = """
            SELECT r.id, r.commit_id, r.model, r.prompt_name, r.prompt_sha,
                   r.draft, r.latency_ms, r.outcome,
                   c.repo, c.diff_stat, c.diff, c.human_message
            FROM runs r
            JOIN commits c ON c.id = r.commit_id
            WHERE c.human_message IS NOT NULL
              AND NOT EXISTS (
                  SELECT 1 FROM grades g WHERE g.run_id = r.id AND g.grader = ?
              )
        """
        params: list[Any] = [grader]
        if model is not None:
            sql += " AND r.model = ?"
            params.append(model)
        sql += " ORDER BY r.id ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [RunRow(**dict(row)) for row in rows]

    def fetch_report_rows(self) -> list[dict[str, Any]]:
        """Fetch every run joined with its rule, human, and latest judge grades."""
        rows = self.conn.execute(
            """
            SELECT
                r.id AS run_id,
                r.model,
                r.prompt_name,
                r.prompt_sha,
                r.outcome,
                r.latency_ms,
                (SELECT passed FROM grades WHERE run_id = r.id AND grader = 'rule') AS rule_pass,
                (SELECT passed FROM grades WHERE run_id = r.id AND grader = 'human') AS human_pass,
                (SELECT score FROM grades
                 WHERE run_id = r.id AND grader LIKE 'judge:%'
                 ORDER BY id DESC LIMIT 1) AS judge_score
            FROM runs r
            ORDER BY r.model, r.prompt_name, r.id
            """
        ).fetchall()
        return [dict(row) for row in rows]

    def fetch_calibration_pairs(self, judge_grader: str) -> list[tuple[bool, bool]]:
        """Return `(human_passed, judge_passed)` pairs for runs graded by both."""
        rows = self.conn.execute(
            """
            SELECT h.passed AS human_passed, j.passed AS judge_passed
            FROM grades h
            JOIN grades j ON j.run_id = h.run_id
            WHERE h.grader = 'human' AND j.grader = ?
            """,
            (judge_grader,),
        ).fetchall()
        return [(bool(r["human_passed"]), bool(r["judge_passed"])) for r in rows]
