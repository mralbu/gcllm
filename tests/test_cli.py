"""End-to-end CLI smoke tests with mocked `llm` calls."""

import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from gcllm import cli, db, git, runner


def _init_repo_with_commit(path: Path) -> Path:
    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Tester"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.com"], check=True)
    (path / "hello.py").write_text("print('hello')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "hello.py"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-m", "feat: add hello script"], check=True)
    return path


def test_import_eval_review_judge_report_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo_with_commit(tmp_path / "repo")
    db_file = tmp_path / "gcllm.db"
    cli_runner = CliRunner()

    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "import", str(repo)])
    assert res.exit_code == 0, res.output
    assert "Imported 1 commit(s)." in res.output

    monkeypatch.setattr(
        runner,
        "generate_commit",
        lambda *_, **__: runner.Generation(text="feat: add hello script", latency_ms=120),
    )
    monkeypatch.setattr(
        runner,
        "generate_json",
        lambda *_, **__: (
            {"accurate": True, "main_change": True, "specific": True, "reason": "exact match"},
            200,
        ),
    )

    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "run", "-m", "test-model"])
    assert res.exit_code == 0, res.output
    assert "PASS (120 ms) feat: add hello script" in res.output

    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "review"], input="y\ngood\n")
    assert res.exit_code == 0, res.output

    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "judge", "-m", "judge-model"])
    assert res.exit_code == 0, res.output
    assert "100.0% agreement" in res.output

    csv_out = tmp_path / "report.csv"
    res = cli_runner.invoke(
        cli.cli, ["--db", str(db_file), "evals", "report", "--csv", str(csv_out)]
    )
    assert res.exit_code == 0, res.output
    assert "test-model" in res.output
    assert csv_out.is_file()


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_completions_command(shell: str) -> None:
    res = CliRunner().invoke(cli.cli, ["completions", shell])
    assert res.exit_code == 0, res.output
    assert "_GCLLM_COMPLETE" in res.output


def test_config_path_show_and_edit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.toml"
    monkeypatch.setenv("GCLLM_CONFIG", str(cfg_file))
    monkeypatch.delenv("GCLLM_MODEL", raising=False)
    monkeypatch.setattr(cli.click, "edit", lambda **_: None)

    cli_runner = CliRunner()
    res = cli_runner.invoke(cli.cli, ["config", "path"])
    assert res.exit_code == 0
    assert res.output.strip() == str(cfg_file)

    res = cli_runner.invoke(cli.cli, ["config", "edit"])
    assert res.exit_code == 0, res.output
    assert cfg_file.is_file()

    res = cli_runner.invoke(cli.cli, ["config", "show"])
    assert res.exit_code == 0, res.output
    assert "(exists)" in res.output
    assert "(default)" in res.output

    res = cli_runner.invoke(cli.cli, ["config", "prompt"])
    assert res.exit_code == 0, res.output
    assert "Conventional Commits" in res.output

    res = cli_runner.invoke(cli.cli, ["config", "prompt", "judge"])
    assert res.exit_code == 0, res.output
    assert "accurate:" in res.output


@pytest.mark.parametrize("user_input", ["\n", "n\n", "a\n"])
def test_live_commit_abort_and_default_no(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, user_input: str
) -> None:
    repo = _init_repo_with_commit(tmp_path / "repo")
    (repo / "new.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "new.py"], check=True)
    before = git.head_sha(repo)
    db_file = tmp_path / "gcllm.db"

    monkeypatch.chdir(repo)
    monkeypatch.setattr(
        runner,
        "generate_commit",
        lambda *_, **__: runner.Generation(text="feat: add new module", latency_ms=90),
    )

    res = CliRunner().invoke(cli.cli, ["--db", str(db_file)], input=user_input)
    assert res.exit_code == 0, res.output
    assert "feat: add new module" in res.output
    assert git.head_sha(repo) == before

    with db.Database(db_file) as database:
        rows = database.fetch_report_rows()
    assert len(rows) == 1
    assert rows[0]["outcome"] == "aborted"


def test_live_commit_accept_commits_without_editor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo_with_commit(tmp_path / "repo")
    (repo / "new.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "new.py"], check=True)
    before = git.head_sha(repo)
    db_file = tmp_path / "gcllm.db"

    monkeypatch.chdir(repo)
    monkeypatch.setattr(
        runner,
        "generate_commit",
        lambda *_, **__: runner.Generation(text="feat: add new module", latency_ms=90),
    )

    res = CliRunner().invoke(cli.cli, ["--db", str(db_file)], input="y\n")
    assert res.exit_code == 0, res.output
    assert git.head_sha(repo) != before

    with db.Database(db_file) as database:
        rows = database.fetch_report_rows()
    assert len(rows) == 1
    assert rows[0]["outcome"] == "accepted"


def test_live_commit_edit_invokes_editor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo_with_commit(tmp_path / "repo")
    (repo / "new.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "new.py"], check=True)
    db_file = tmp_path / "gcllm.db"

    seen_edit: list[bool] = []

    def fake_commit(_repo: Path, _draft: str, *, edit: bool = True) -> git.CommitOutcome:
        seen_edit.append(edit)
        return git.CommitOutcome(committed=True, sha="deadbeef", message="feat: tweaked subject")

    monkeypatch.chdir(repo)
    monkeypatch.setattr(
        runner,
        "generate_commit",
        lambda *_, **__: runner.Generation(text="feat: add new module", latency_ms=90),
    )
    monkeypatch.setattr(git, "commit", fake_commit)

    res = CliRunner().invoke(cli.cli, ["--db", str(db_file)], input="e\n")
    assert res.exit_code == 0, res.output
    assert seen_edit == [True]

    with db.Database(db_file) as database:
        rows = database.fetch_report_rows()
    assert len(rows) == 1
    assert rows[0]["outcome"] == "edited"
