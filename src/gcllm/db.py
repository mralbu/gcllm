"""SQLite storage for commits, model runs, and grades."""

import json
import os
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class DatabaseError(Exception):
    """Database inspection or external tool launch failed."""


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

CREATE INDEX IF NOT EXISTS idx_runs_commit_id ON runs(commit_id);
CREATE INDEX IF NOT EXISTS idx_runs_model ON runs(model);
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


@dataclass(frozen=True)
class DbStats:
    path: Path
    exists: bool
    size_bytes: int
    commits: int
    runs: int
    grades: int
    runs_by_model: tuple[tuple[str, int], ...]
    grades_by_grader: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class ClearResult:
    commits: int = 0
    runs: int = 0
    grades: int = 0


@dataclass(frozen=True)
class CommitSummary:
    id: int
    source: str
    repo: str
    sha: str | None
    created_at: str
    human_message: str | None
    latest_draft: str | None
    latest_outcome: str | None
    run_count: int


@dataclass(frozen=True)
class GradeDetail:
    grader: str
    passed: bool
    score: float
    details: dict[str, Any]
    created_at: str


@dataclass(frozen=True)
class RunDetail:
    id: int
    model: str
    prompt_name: str
    prompt_sha: str
    draft: str
    latency_ms: int
    outcome: str
    created_at: str
    grades: tuple[GradeDetail, ...]


@dataclass(frozen=True)
class CommitDetail:
    id: int
    source: str
    repo: str
    sha: str | None
    created_at: str
    diff_stat: str
    diff: str
    human_message: str | None
    runs: tuple[RunDetail, ...]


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

    def stats(self) -> DbStats:
        """Return file size and row counts across commits, runs, and grades."""
        commits = int(self.conn.execute("SELECT COUNT(*) FROM commits").fetchone()[0])
        runs = int(self.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
        grades = int(self.conn.execute("SELECT COUNT(*) FROM grades").fetchone()[0])
        model_rows = self.conn.execute(
            "SELECT model, COUNT(*) AS n FROM runs GROUP BY model ORDER BY n DESC, model ASC"
        ).fetchall()
        grader_rows = self.conn.execute(
            "SELECT grader, COUNT(*) AS n FROM grades GROUP BY grader ORDER BY n DESC, grader ASC"
        ).fetchall()
        size_bytes = self.path.stat().st_size if self.path.is_file() else 0
        return DbStats(
            path=self.path,
            exists=self.path.is_file(),
            size_bytes=size_bytes,
            commits=commits,
            runs=runs,
            grades=grades,
            runs_by_model=tuple((str(r["model"]), int(r["n"])) for r in model_rows),
            grades_by_grader=tuple((str(r["grader"]), int(r["n"])) for r in grader_rows),
        )

    def clear_grades(self, grader: str) -> ClearResult:
        """Delete all grades recorded by `grader`."""
        grades = self.conn.execute("DELETE FROM grades WHERE grader = ?", (grader,)).rowcount
        self.conn.commit()
        return ClearResult(grades=grades)

    def clear_model(self, model: str) -> ClearResult:
        """Delete all runs for `model` along with their child grades."""
        grades = self.conn.execute(
            "DELETE FROM grades WHERE run_id IN (SELECT id FROM runs WHERE model = ?)",
            (model,),
        ).rowcount
        runs = self.conn.execute("DELETE FROM runs WHERE model = ?", (model,)).rowcount
        self.conn.commit()
        return ClearResult(runs=runs, grades=grades)

    def clear_all(self) -> ClearResult:
        """Delete all commits, runs, and grades and compact the database file."""
        grades = self.conn.execute("DELETE FROM grades").rowcount
        runs = self.conn.execute("DELETE FROM runs").rowcount
        commits = self.conn.execute("DELETE FROM commits").rowcount
        self.conn.commit()
        self.conn.execute("VACUUM")
        return ClearResult(commits=commits, runs=runs, grades=grades)

    def recent_commits(
        self,
        *,
        limit: int = 20,
        source: str | None = None,
        repo: str | None = None,
        model: str | None = None,
    ) -> list[CommitSummary]:
        """Return recent commits with their primary run summary, newest first."""
        sql = """
            SELECT
                c.id,
                c.source,
                c.repo,
                c.sha,
                c.created_at,
                c.human_message,
                (SELECT r.draft FROM runs r
                 WHERE r.commit_id = c.id
                 ORDER BY (r.outcome = 'eval') ASC, r.id DESC LIMIT 1) AS latest_draft,
                (SELECT r.outcome FROM runs r
                 WHERE r.commit_id = c.id
                 ORDER BY (r.outcome = 'eval') ASC, r.id DESC LIMIT 1) AS latest_outcome,
                (SELECT COUNT(*) FROM runs r WHERE r.commit_id = c.id) AS run_count
            FROM commits c
            WHERE 1 = 1
        """
        params: list[Any] = []
        if source is not None:
            sql += " AND c.source = ?"
            params.append(source)
        if repo is not None:
            sql += " AND c.repo = ?"
            params.append(repo)
        if model is not None:
            sql += " AND EXISTS (SELECT 1 FROM runs r WHERE r.commit_id = c.id AND r.model = ?)"
            params.append(model)
        sql += " ORDER BY c.created_at DESC, c.id DESC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [
            CommitSummary(
                id=int(r["id"]),
                source=str(r["source"]),
                repo=str(r["repo"]),
                sha=r["sha"],
                created_at=str(r["created_at"]),
                human_message=r["human_message"],
                latest_draft=r["latest_draft"],
                latest_outcome=r["latest_outcome"],
                run_count=int(r["run_count"]),
            )
            for r in rows
        ]

    def _grades_for_commit(self, commit_id: int) -> dict[int, tuple[GradeDetail, ...]]:
        rows = self.conn.execute(
            """
            SELECT g.run_id, g.grader, g.passed, g.score, g.details_json, g.created_at
            FROM grades g
            JOIN runs r ON r.id = g.run_id
            WHERE r.commit_id = ?
            ORDER BY g.id ASC
            """,
            (commit_id,),
        ).fetchall()
        grouped: dict[int, list[GradeDetail]] = {}
        for r in rows:
            parsed = json.loads(r["details_json"])
            details = parsed if isinstance(parsed, dict) else {}
            grouped.setdefault(int(r["run_id"]), []).append(
                GradeDetail(
                    grader=str(r["grader"]),
                    passed=bool(r["passed"]),
                    score=float(r["score"]),
                    details=details,
                    created_at=str(r["created_at"]),
                )
            )
        return {rid: tuple(items) for rid, items in grouped.items()}

    def commit_detail(self, commit_id: int | None = None) -> CommitDetail | None:
        """Return a single commit with all its runs and grades (latest if `commit_id` is None)."""
        if commit_id is None:
            row = self.conn.execute(
                "SELECT * FROM commits ORDER BY created_at DESC, id DESC LIMIT 1"
            ).fetchone()
        else:
            row = self.conn.execute("SELECT * FROM commits WHERE id = ?", (commit_id,)).fetchone()
        if row is None:
            return None

        cid = int(row["id"])
        run_rows = self.conn.execute(
            """
            SELECT id, model, prompt_name, prompt_sha, draft, latency_ms, outcome, created_at
            FROM runs
            WHERE commit_id = ?
            ORDER BY id ASC
            """,
            (cid,),
        ).fetchall()
        grades_map = self._grades_for_commit(cid)
        runs = tuple(
            RunDetail(
                id=int(r["id"]),
                model=str(r["model"]),
                prompt_name=str(r["prompt_name"]),
                prompt_sha=str(r["prompt_sha"]),
                draft=str(r["draft"]),
                latency_ms=int(r["latency_ms"]),
                outcome=str(r["outcome"]),
                created_at=str(r["created_at"]),
                grades=grades_map.get(int(r["id"]), ()),
            )
            for r in run_rows
        )
        return CommitDetail(
            id=cid,
            source=str(row["source"]),
            repo=str(row["repo"]),
            sha=row["sha"],
            created_at=str(row["created_at"]),
            diff_stat=str(row["diff_stat"]),
            diff=str(row["diff"]),
            human_message=row["human_message"],
            runs=runs,
        )


def inspect_stats(path: Path) -> DbStats:
    """Inspect database stats without creating the file if it does not exist."""
    if not path.is_file():
        return DbStats(
            path=path,
            exists=False,
            size_bytes=0,
            commits=0,
            runs=0,
            grades=0,
            runs_by_model=(),
            grades_by_grader=(),
        )
    with Database(path) as database:
        return database.stats()


def inspect_recent_commits(
    path: Path,
    *,
    limit: int = 20,
    source: str | None = None,
    repo: str | None = None,
    model: str | None = None,
) -> list[CommitSummary]:
    """Return recent commits without creating the database file if it does not exist."""
    if not path.is_file():
        return []
    with Database(path) as database:
        return database.recent_commits(limit=limit, source=source, repo=repo, model=model)


def inspect_commit_detail(path: Path, commit_id: int | None = None) -> CommitDetail | None:
    """Return a commit detail without creating the database file if it does not exist."""
    if not path.is_file():
        return None
    with Database(path) as database:
        return database.commit_detail(commit_id)


def datasette_command(path: Path, *, open_browser: bool = True) -> list[str]:
    """Build the command to launch Datasette on `path` (`datasette` or `uvx datasette`)."""
    if shutil.which("datasette"):
        cmd = ["datasette", str(path)]
    elif shutil.which("uvx"):
        cmd = ["uvx", "datasette", str(path)]
    else:
        raise DatabaseError("neither `datasette` nor `uvx` found on PATH")
    if open_browser:
        cmd.append("-o")
    return cmd


def open_datasette(path: Path, *, open_browser: bool = True) -> int:
    """Launch Datasette against `path` and return its exit code."""
    if not path.is_file():
        raise DatabaseError(f"database not found: {path}")
    cmd = datasette_command(path, open_browser=open_browser)
    try:
        return subprocess.run(cmd, check=False).returncode
    except KeyboardInterrupt:
        return 0


def open_shell(path: Path) -> int:
    """Open an interactive `sqlite3` shell on `path` with foreign keys enabled."""
    if not path.is_file():
        raise DatabaseError(f"database not found: {path}")
    if not shutil.which("sqlite3"):
        raise DatabaseError("`sqlite3` executable not found on PATH")
    return subprocess.run(
        ["sqlite3", "-cmd", "PRAGMA foreign_keys = ON;", str(path)],
        check=False,
    ).returncode
