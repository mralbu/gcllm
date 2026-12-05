"""Tests for SQLite persistence and queries."""

from pathlib import Path

from gcllm.db import Database


def test_database_lifecycle_and_idempotent_import(tmp_path: Path) -> None:
    with Database(tmp_path / "test.db") as database:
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
