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
    assert "default_action:" in res.output
    assert "(default)" in res.output

    res = cli_runner.invoke(cli.cli, ["config", "prompt"])
    assert res.exit_code == 0, res.output
    assert "Conventional Commits" in res.output

    res = cli_runner.invoke(cli.cli, ["config", "prompt", "judge"])
    assert res.exit_code == 0, res.output
    assert "accurate:" in res.output

    res = cli_runner.invoke(cli.cli, ["config", "prompt", "split"])
    assert res.exit_code == 0, res.output
    assert "atomic git commits" in res.output


def test_config_init_create_abort_and_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "nested" / "config.toml"
    monkeypatch.setenv("GCLLM_CONFIG", str(cfg_file))
    cli_runner = CliRunner()

    # Creates starter file when missing without prompting.
    res = cli_runner.invoke(cli.cli, ["config", "init"])
    assert res.exit_code == 0, res.output
    assert f"Created {cfg_file}" in res.output
    assert cfg_file.is_file()

    # Declining confirmation leaves existing content intact.
    cfg_file.write_text('model = "my-model"\n', encoding="utf-8")
    res = cli_runner.invoke(cli.cli, ["config", "init"], input="\n")
    assert res.exit_code == 0, res.output
    assert "Aborted." in res.output
    assert cfg_file.read_text(encoding="utf-8") == 'model = "my-model"\n'

    # Confirming resets to starter template.
    res = cli_runner.invoke(cli.cli, ["config", "init"], input="y\n")
    assert res.exit_code == 0, res.output
    assert f"Reset {cfg_file}" in res.output
    assert 'model = "my-model"' not in cfg_file.read_text(encoding="utf-8")

    # --yes skips confirmation.
    cfg_file.write_text('model = "other"\n', encoding="utf-8")
    res = cli_runner.invoke(cli.cli, ["config", "init", "--yes"])
    assert res.exit_code == 0, res.output
    assert f"Reset {cfg_file}" in res.output
    assert 'model = "other"' not in cfg_file.read_text(encoding="utf-8")


def test_config_init_with_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "cfg" / "config.toml"
    monkeypatch.setenv("GCLLM_CONFIG", str(cfg_file))
    cli_runner = CliRunner()

    res = cli_runner.invoke(cli.cli, ["config", "init", "--prompts"])
    assert res.exit_code == 0, res.output
    assert f"Created {cfg_file}" in res.output
    prompts_dir = cfg_file.parent / "prompts"
    commit_md = prompts_dir / "commit.md"
    split_md = prompts_dir / "split.md"
    judge_md = prompts_dir / "judge.md"
    assert commit_md.is_file()
    assert split_md.is_file()
    assert judge_md.is_file()

    # Active prompt now comes from the local file.
    commit_md.write_text("Custom commit prompt.\n", encoding="utf-8")
    res = cli_runner.invoke(cli.cli, ["config", "prompt"])
    assert res.exit_code == 0, res.output
    assert res.output.strip() == "Custom commit prompt."

    # Re-running without --yes confirms and preserves custom edits on default No.
    res = cli_runner.invoke(cli.cli, ["config", "init", "--prompts"], input="\n")
    assert res.exit_code == 0, res.output
    assert "Aborted." in res.output
    assert commit_md.read_text(encoding="utf-8") == "Custom commit prompt.\n"

    # Confirming resets both config.toml and the prompt copies.
    res = cli_runner.invoke(cli.cli, ["config", "init", "--prompts"], input="y\n")
    assert res.exit_code == 0, res.output
    assert f"Reset {cfg_file}" in res.output
    assert "Conventional Commits" in commit_md.read_text(encoding="utf-8")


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
    monkeypatch.setenv("GCLLM_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.delenv("GCLLM_DEFAULT_ACTION", raising=False)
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
    monkeypatch.setenv("GCLLM_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.delenv("GCLLM_DEFAULT_ACTION", raising=False)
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
    monkeypatch.setenv("GCLLM_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.delenv("GCLLM_DEFAULT_ACTION", raising=False)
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


def test_live_commit_uses_configured_default_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo_with_commit(tmp_path / "repo")
    (repo / "new.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "new.py"], check=True)
    before = git.head_sha(repo)
    db_file = tmp_path / "gcllm.db"
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('default_action = "yes"\n', encoding="utf-8")

    monkeypatch.chdir(repo)
    monkeypatch.setenv("GCLLM_CONFIG", str(cfg_file))
    monkeypatch.delenv("GCLLM_DEFAULT_ACTION", raising=False)
    monkeypatch.setattr(
        runner,
        "generate_commit",
        lambda *_, **__: runner.Generation(text="feat: add new module", latency_ms=90),
    )

    res = CliRunner().invoke(cli.cli, ["--db", str(db_file)], input="\n")
    assert res.exit_code == 0, res.output
    assert "[y]:" in res.output
    assert git.head_sha(repo) != before

    with db.Database(db_file) as database:
        rows = database.fetch_report_rows()
    assert len(rows) == 1
    assert rows[0]["outcome"] == "accepted"


def test_evals_db_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "gcllm.db"
    cli_runner = CliRunner()

    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "db", "path"])
    assert res.exit_code == 0, res.output
    assert res.output.strip() == str(db_file)

    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "db", "stats"])
    assert res.exit_code == 0, res.output
    assert "(not created)" in res.output
    assert not db_file.exists()

    with db.Database(db_file) as database:
        cid = database.insert_commit(
            source="import",
            repo="demo",
            sha="abc",
            diff_stat="a.py | 1 +",
            diff="+x = 1",
            human_message="feat: add x",
        )
        assert cid is not None
        rid = database.insert_run(
            commit_id=cid,
            model="m1",
            prompt_name="commit",
            prompt_sha="sha1",
            draft="feat: add x",
            latency_ms=100,
            outcome="eval",
        )
        database.upsert_grade(run_id=rid, grader="judge:j1", passed=True, score=1.0, details={})

    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "db", "stats"])
    assert res.exit_code == 0, res.output
    assert "commits: 1" in res.output
    assert "m1: 1" in res.output
    assert "judge:j1: 1" in res.output

    launched: list[tuple[str, Path]] = []
    monkeypatch.setattr(
        db,
        "open_datasette",
        lambda path, *, open_browser=True: launched.append(("datasette", path)) or 0,
    )
    monkeypatch.setattr(
        db,
        "open_shell",
        lambda path: launched.append(("shell", path)) or 0,
    )

    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "db", "datasette"])
    assert res.exit_code == 0, res.output
    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "db", "shell"])
    assert res.exit_code == 0, res.output
    assert launched == [("datasette", db_file), ("shell", db_file)]

    # Clear requires exactly one target flag.
    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "db", "clear"])
    assert res.exit_code != 0
    assert "Specify exactly one" in res.output

    # Confirmation defaults to no.
    res = cli_runner.invoke(
        cli.cli, ["--db", str(db_file), "evals", "db", "clear", "--grader", "judge:j1"], input="\n"
    )
    assert res.exit_code == 0, res.output
    assert "Aborted." in res.output

    # Scoped clear with --yes.
    res = cli_runner.invoke(
        cli.cli, ["--db", str(db_file), "evals", "db", "clear", "--grader", "judge:j1", "--yes"]
    )
    assert res.exit_code == 0, res.output
    assert "0 commit(s), 0 run(s), and 1 grade(s)" in res.output

    res = cli_runner.invoke(
        cli.cli, ["--db", str(db_file), "evals", "db", "clear", "--all", "--yes"]
    )
    assert res.exit_code == 0, res.output
    assert "1 commit(s), 1 run(s), and 0 grade(s)" in res.output


def test_split_command_dry_run_abort_and_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo_with_commit(tmp_path / "repo")
    (repo / "feature.py").write_text("val = 42\n", encoding="utf-8")
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    before = git.head_sha(repo)

    monkeypatch.chdir(repo)
    monkeypatch.setenv("GCLLM_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.setattr(
        runner,
        "generate_json",
        lambda *_, **__: (
            {
                "commits": [
                    {
                        "message": "feat: add feature module",
                        "files": ["feature.py"],
                        "rationale": "Adds core module.",
                    },
                    {
                        "message": "docs: add readme",
                        "files": ["README.md"],
                        "rationale": "Documents repository.",
                    },
                ]
            },
            140,
        ),
    )

    cli_runner = CliRunner()
    res = cli_runner.invoke(cli.cli, ["split", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "Proposed split (2 commits" in res.output
    assert "feat: add feature module" in res.output
    assert git.head_sha(repo) == before

    # Default confirmation is no.
    res = cli_runner.invoke(cli.cli, ["split"], input="\n")
    assert res.exit_code == 0, res.output
    assert "Aborted." in res.output
    assert git.head_sha(repo) == before

    # Confirming creates both commits.
    res = cli_runner.invoke(cli.cli, ["split"], input="y\n")
    assert res.exit_code == 0, res.output
    assert "Created " in res.output
    assert git.head_sha(repo) != before
    with pytest.raises(git.GitError, match="working tree is clean"):
        git.working_tree_changes(repo)
