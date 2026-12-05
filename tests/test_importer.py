from pathlib import Path

import pytest
from click.testing import CliRunner

from gcllm import gitops, importer, logs
from gcllm.cli import APP_NAME, cli
from gcllm.config import Config, LogConfig
from gcllm.store import Store

from .conftest import run_git


@pytest.fixture
def history(repo: Path) -> Path:
    """Three commits by Ada and one by Bob."""
    for i, (name, email) in enumerate([("Ada", "ada@example.com"), ("Bob", "bob@example.com")]):
        (repo / "app.py").write_text(f"def main():\n    return {i + 2}\n")
        run_git(repo, "add", "--all")
        author = f"{name} <{email}>"
        run_git(repo, "commit", "--quiet", "--author", author, "-m", f"Return {i + 2}\n\nBody {i}.")
    (repo / "notes.txt").write_text("second\n")
    run_git(repo, "add", "--all")
    run_git(repo, "commit", "--quiet", "-m", "Update notes")
    return repo


def test_import_records_commits_as_human_turns(history: Path, tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    report = importer.import_history(history, store, Config(), importer.ImportOptions())
    assert report == importer.ImportReport(imported=4)
    turns = list(store.turns())
    newest = turns[-1]
    assert (newest.source, newest.outcome, newest.message) == ("history", "human", "Update notes")
    assert newest.commit_sha == gitops.head(history)
    assert newest.final_message == newest.message
    assert "+second" in newest.prompt
    assert turns[-2].message == "Return 3\n\nBody 1."
    members = store.load_snapshot(newest.snapshot or "")
    assert members["pre/notes.txt"] == b"first\n"
    first_commit = turns[0]
    assert first_commit.base == gitops.EMPTY_TREE
    assert set(store.load_snapshot(first_commit.snapshot or "")) == {
        "staged.patch",
        "manifest.json",
    }


def test_import_is_idempotent_and_filters(history: Path, tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    ada = importer.ImportOptions(author="ada@example.com")
    assert importer.import_history(history, store, Config(), ada).imported == 3
    again = importer.import_history(history, store, Config(), importer.ImportOptions())
    assert (again.imported, again.already_known) == (1, 3)
    limited = importer.import_history(
        history, Store(tmp_path / "x"), Config(), importer.ImportOptions(limit=2)
    )
    assert limited.imported == 2


def test_import_skips_changes_too_large_to_snapshot(history: Path, tmp_path: Path) -> None:
    config = Config(log=LogConfig(snapshot_max_bytes=10))
    report = importer.import_history(history, Store(tmp_path), config, importer.ImportOptions())
    assert (report.imported, report.too_large) == (0, 4)


def invoke(*args: str) -> str:
    result = CliRunner().invoke(cli, args, prog_name=APP_NAME)
    assert result.exit_code == 0, result.output
    return result.stdout


def test_import_and_logs_commands(history: Path) -> None:
    assert invoke("evals", "import", str(history)).startswith(
        "imported 3,"
    )  # Ada is the configured user
    assert invoke("evals", "import", str(history), "--all-authors").startswith(
        "imported 1, already known 3"
    )
    listing = invoke("logs", "list", "-n", "2").splitlines()
    assert len(listing) == 2
    assert all("  human  " in row for row in listing)
    assert invoke("logs", "list", "--source", "gcllm") == ""
    (row,) = [r for r in invoke("logs", "list").splitlines() if r.endswith("Update notes")]
    turn_id = row.split()[0]
    assert '"message": "Update notes"' in invoke("logs", "show", turn_id)
    summary = invoke("logs", "stats")
    assert "turns:           4 (0 labelled)" in summary
    assert "accepted as is:  n/a" in summary


def test_logs_show_with_an_unknown_or_ambiguous_id(history: Path) -> None:
    invoke("evals", "import", str(history))
    runner = CliRunner()
    assert "no turn" in runner.invoke(cli, ["logs", "show", "zzzz"]).stderr
    assert "turns have an id" in runner.invoke(cli, ["logs", "show", ""]).stderr


def test_stats_rates() -> None:
    from .test_store import turn

    turns = [
        turn(outcome="accepted", latency_ms=100),
        turn(outcome="edited", latency_ms=300),
        turn(outcome="declined", latency_ms=200, truncated=True),
        turn(outcome="regenerated"),
        turn(outcome="human", source="history"),
    ]
    summary = logs.stats(turns, {turns[0].turn_id})
    assert (summary.acceptance_rate, summary.edit_rate) == (0.25, 0.25)
    assert (summary.median_latency_ms, summary.truncated, summary.labelled) == (200, 1, 1)
    assert summary.by_source == {"gcllm": 4, "history": 1}
    assert logs.stats([], set()).acceptance_rate is None
