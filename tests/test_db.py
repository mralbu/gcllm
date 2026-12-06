"""Tests for SQLite persistence and queries."""

import shutil
import tempfile
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gcllm import db
from gcllm.db import Database


def test_database_lifecycle_and_idempotent_import(tmp_path: Path) -> None:
    with Database(tmp_path / "test.db") as database:
        indexes = {
            row["name"]
            for row in database.conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        assert {"idx_runs_commit_id", "idx_runs_model"} <= indexes

        cid1 = database.insert_commit(
            source="import",
            repo="demo",
            sha="abc123",
            diff_stat="a.py | 1 +",
            diff="+x = 1",
            human_message="feat: add x",
        )
        assert cid1 is not None
        # Duplicate (repo, sha) is ignored.
        dup = database.insert_commit(
            source="import",
            repo="demo",
            sha="abc123",
            diff_stat="a.py | 1 +",
            diff="+x = 1",
            human_message="feat: add x",
        )
        assert dup is None

        pending = database.commits_pending_eval("m1", "sha1")
        assert len(pending) == 1

        run_id = database.insert_run(
            commit_id=cid1,
            model="m1",
            prompt_name="commit",
            prompt_sha="sha1",
            draft="feat: add x",
            latency_ms=250,
            outcome="eval",
        )
        assert database.commits_pending_eval("m1", "sha1") == []

        database.upsert_grade(run_id=run_id, grader="rule", passed=True, score=1.0, details={})
        database.upsert_grade(run_id=run_id, grader="human", passed=True, score=1.0, details={})
        database.upsert_grade(
            run_id=run_id, grader="judge:j1", passed=False, score=0.4, details={"reason": "no"}
        )

        pairs = database.fetch_calibration_pairs("judge:j1")
        assert pairs == [(True, False)]

        rows = database.fetch_report_rows()
        assert len(rows) == 1
        assert rows[0]["rule_pass"] == 1
        assert rows[0]["human_pass"] == 1
        assert rows[0]["judge_score"] == 0.4


def test_inspect_stats_missing_does_not_create_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.db"
    stats = db.inspect_stats(missing)
    assert stats.exists is False
    assert stats.size_bytes == 0
    assert stats.commits == 0
    assert stats.runs == 0
    assert stats.grades == 0
    assert not missing.exists()


def test_stats_and_scoped_clear(tmp_path: Path) -> None:
    path = tmp_path / "evals.db"
    with Database(path) as database:
        cid = database.insert_commit(
            source="import",
            repo="demo",
            sha="aaa",
            diff_stat="a.py | 1 +",
            diff="+x = 1",
            human_message="feat: add x",
        )
        assert cid is not None
        r1 = database.insert_run(
            commit_id=cid,
            model="m1",
            prompt_name="commit",
            prompt_sha="sha1",
            draft="feat: add x",
            latency_ms=100,
            outcome="eval",
        )
        r2 = database.insert_run(
            commit_id=cid,
            model="m2",
            prompt_name="commit",
            prompt_sha="sha1",
            draft="feat: add x",
            latency_ms=200,
            outcome="eval",
        )
        for run_id in (r1, r2):
            database.upsert_grade(run_id=run_id, grader="rule", passed=True, score=1.0, details={})
            database.upsert_grade(
                run_id=run_id, grader="judge:j1", passed=True, score=1.0, details={}
            )

        stats = database.stats()
        assert stats.exists is True
        assert stats.size_bytes > 0
        assert stats.commits == 1
        assert stats.runs == 2
        assert stats.grades == 4
        assert stats.runs_by_model == (("m1", 1), ("m2", 1))
        assert stats.grades_by_grader == (("judge:j1", 2), ("rule", 2))

        res = database.clear_grades("judge:j1")
        assert res == db.ClearResult(grades=2)
        assert database.stats().grades == 2

        res = database.clear_model("m1")
        assert res == db.ClearResult(runs=1, grades=1)
        after_model = database.stats()
        assert after_model.commits == 1
        assert after_model.runs == 1
        assert after_model.grades == 1
        assert after_model.runs_by_model == (("m2", 1),)

        res = database.clear_all()
        assert res == db.ClearResult(commits=1, runs=1, grades=1)
        after_all = database.stats()
        assert after_all.commits == 0
        assert after_all.runs == 0
        assert after_all.grades == 0


@given(
    models=st.lists(st.sampled_from(["m1", "m2", "m3"]), min_size=1, max_size=10),
    target=st.sampled_from(["m1", "m2", "m3"]),
)
def test_clear_model_preserves_other_models_invariants(models: list[str], target: str) -> None:
    with tempfile.TemporaryDirectory() as tmp, Database(Path(tmp) / "prop.db") as database:
        cid = database.insert_commit(
            source="import",
            repo="demo",
            sha="s1",
            diff_stat="a.py | 1 +",
            diff="+x = 1",
            human_message="feat: x",
        )
        assert cid is not None
        for idx, model in enumerate(models):
            run_id = database.insert_run(
                commit_id=cid,
                model=model,
                prompt_name="commit",
                prompt_sha=f"sha{idx}",
                draft="feat: x",
                latency_ms=50,
                outcome="eval",
            )
            database.upsert_grade(run_id=run_id, grader="rule", passed=True, score=1.0, details={})

        expected_removed = models.count(target)
        expected_kept = len(models) - expected_removed
        res = database.clear_model(target)
        assert res.runs == expected_removed
        assert res.grades == expected_removed
        stats = database.stats()
        assert stats.commits == 1
        assert stats.runs == expected_kept
        assert stats.grades == expected_kept


def test_datasette_command_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "gcllm.db"

    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/datasette" if name == "datasette" else None
    )
    assert db.datasette_command(db_file) == ["datasette", str(db_file), "-o"]
    assert db.datasette_command(db_file, open_browser=False) == ["datasette", str(db_file)]

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/uvx" if name == "uvx" else None)
    assert db.datasette_command(db_file) == ["uvx", "datasette", str(db_file), "-o"]

    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(db.DatabaseError, match="neither `datasette` nor `uvx`"):
        db.datasette_command(db_file)


def test_inspect_recent_and_detail_missing_does_not_create_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing.db"
    assert db.inspect_recent_commits(missing) == []
    assert db.inspect_commit_detail(missing) is None
    assert db.inspect_commit_detail(missing, 1) is None
    assert not missing.exists()


def test_recent_commits_and_detail_queries(tmp_path: Path) -> None:
    path = tmp_path / "inspect.db"
    with Database(path) as database:
        c1 = database.insert_commit(
            source="import",
            repo="alpha",
            sha="1111111",
            diff_stat="a.py | 1 +",
            diff="+a = 1",
            human_message="feat: add alpha",
            created_at="2026-01-01T10:00:00+00:00",
        )
        c2 = database.insert_commit(
            source="live",
            repo="beta",
            sha="2222222",
            diff_stat="b.py | 2 +-",
            diff="-b = 1\n+b = 2",
            human_message="fix: update beta",
            created_at="2026-01-02T10:00:00+00:00",
        )
        assert c1 is not None
        assert c2 is not None
        r1 = database.insert_run(
            commit_id=c2,
            model="m1",
            prompt_name="commit",
            prompt_sha="abcdef1234",
            draft="fix: tweak beta",
            latency_ms=110,
            outcome="edited",
        )
        # Adding a later eval run must not hide the live commit's edited outcome.
        r2 = database.insert_run(
            commit_id=c2,
            model="m2",
            prompt_name="commit",
            prompt_sha="abcdef1234",
            draft="fix: update beta",
            latency_ms=150,
            outcome="eval",
        )
        database.upsert_grade(
            run_id=r1, grader="rule", passed=True, score=1.0, details={"failures": []}
        )
        database.upsert_grade(
            run_id=r2, grader="human", passed=True, score=1.0, details={"note": "exact"}
        )

        recent = database.recent_commits()
        assert [c.id for c in recent] == [c2, c1]
        assert recent[0].latest_outcome == "edited"
        assert recent[0].run_count == 2
        assert recent[1].latest_outcome is None
        assert recent[1].run_count == 0

        assert [c.id for c in database.recent_commits(source="import")] == [c1]
        assert [c.id for c in database.recent_commits(repo="beta")] == [c2]
        assert [c.id for c in database.recent_commits(model="m2")] == [c2]
        assert database.recent_commits(model="unknown") == []

        latest = database.commit_detail()
        assert latest is not None
        assert latest.id == c2
        assert len(latest.runs) == 2
        assert latest.runs[0].grades[0].grader == "rule"
        assert latest.runs[1].grades[0].details == {"note": "exact"}

        first = database.commit_detail(c1)
        assert first is not None
        assert first.runs == ()
        assert database.commit_detail(9999) is None


@given(
    records=st.lists(
        st.tuples(
            st.sampled_from(["live", "import"]),
            st.sampled_from(["repo-a", "repo-b"]),
            st.integers(min_value=1, max_value=28),
        ),
        min_size=0,
        max_size=15,
    ),
    limit=st.integers(min_value=1, max_value=10),
    source_filter=st.sampled_from([None, "live", "import"]),
    repo_filter=st.sampled_from([None, "repo-a", "repo-b"]),
)
def test_recent_commits_ordering_and_filter_invariants(
    records: list[tuple[str, str, int]],
    limit: int,
    source_filter: str | None,
    repo_filter: str | None,
) -> None:
    with tempfile.TemporaryDirectory() as tmp, Database(Path(tmp) / "prop.db") as database:
        inserted: list[tuple[str, int, str, str]] = []
        for idx, (source, repo, day) in enumerate(records):
            created_at = f"2026-01-{day:02d}T12:00:00+00:00"
            cid = database.insert_commit(
                source=source,
                repo=repo,
                sha=f"sha-{idx}",
                diff_stat="a.py | 1 +",
                diff="+x = 1",
                human_message=f"feat: commit {idx}",
                created_at=created_at,
            )
            assert cid is not None
            inserted.append((created_at, cid, source, repo))

        expected = [
            cid
            for created_at, cid, source, repo in sorted(
                inserted, key=lambda item: (item[0], item[1]), reverse=True
            )
            if (source_filter is None or source == source_filter)
            and (repo_filter is None or repo == repo_filter)
        ][:limit]

        actual = database.recent_commits(limit=limit, source=source_filter, repo=repo_filter)
        assert [c.id for c in actual] == expected
