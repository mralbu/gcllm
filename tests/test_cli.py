"""End-to-end CLI smoke tests with mocked `llm` calls."""

import json
import os
import subprocess
import sys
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
    monkeypatch.delenv("GCLLM_BACKEND", raising=False)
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
    assert "backend:" in res.output
    assert "llm (default)" in res.output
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


def test_config_edit_prompt_and_prompt_builtin_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "cfg" / "config.toml"
    monkeypatch.setenv("GCLLM_CONFIG", str(cfg_file))

    edited: list[str] = []

    def fake_edit(*, filename: str | None = None, **_: object) -> None:
        assert filename is not None
        edited.append(filename)
        Path(filename).write_text("My custom split prompt.\n", encoding="utf-8")

    monkeypatch.setattr(cli.click, "edit", fake_edit)
    cli_runner = CliRunner()

    # Before editing, config show labels default prompts as (built-in).
    res = cli_runner.invoke(cli.cli, ["config", "show"])
    assert res.exit_code == 0, res.output
    assert "split (built-in)" in res.output

    # `gcllm config edit split` creates prompts/split.md without touching config.toml.
    res = cli_runner.invoke(cli.cli, ["config", "edit", "split"])
    assert res.exit_code == 0, res.output
    split_md = cfg_file.parent / "prompts" / "split.md"
    assert edited == [str(split_md)]
    assert not cfg_file.exists()

    # Auto-discovered in `config show` and `config prompt split`.
    res = cli_runner.invoke(cli.cli, ["config", "show"])
    assert res.exit_code == 0, res.output
    assert f"{split_md} (prompts dir)" in res.output

    res = cli_runner.invoke(cli.cli, ["config", "prompt", "split"])
    assert res.exit_code == 0, res.output
    assert res.output.strip() == "My custom split prompt."

    # `--builtin` still prints the bundled default.
    res = cli_runner.invoke(cli.cli, ["config", "prompt", "split", "--builtin"])
    assert res.exit_code == 0, res.output
    assert "atomic git commits" in res.output

    # `--builtin` rejects arbitrary file paths.
    res = cli_runner.invoke(cli.cli, ["config", "prompt", str(split_md), "--builtin"])
    assert res.exit_code == 1
    assert "--builtin only applies" in res.output


@pytest.mark.parametrize("user_input", ["n\n", "a\n"])
def test_live_commit_abort(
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


@pytest.mark.parametrize("user_input", ["\n", "y\n"])
def test_live_commit_accept_and_default_yes(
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
    assert "[y]:" in res.output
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


def test_evals_db_log_and_show(tmp_path: Path) -> None:
    db_file = tmp_path / "gcllm.db"
    cli_runner = CliRunner()

    # Missing database does not create the file.
    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "db", "log"])
    assert res.exit_code == 0, res.output
    assert "No commits found." in res.output
    assert not db_file.exists()

    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "db", "show"])
    assert res.exit_code == 1
    assert "No commits found." in res.output
    assert not db_file.exists()

    with db.Database(db_file) as database:
        c1 = database.insert_commit(
            source="import",
            repo="alpha",
            sha="1111111aaa",
            diff_stat="a.py | 1 +",
            diff="+a = 1",
            human_message="feat: add alpha",
            created_at="2026-01-01T10:00:00+00:00",
        )
        c2 = database.insert_commit(
            source="live",
            repo="beta",
            sha=None,
            diff_stat="b.py | 1 +",
            diff="+b = 2",
            human_message=None,
            created_at="2026-01-02T11:30:00+00:00",
        )
        assert c1 is not None
        assert c2 is not None
        r1 = database.insert_run(
            commit_id=c1,
            model="m1",
            prompt_name="commit",
            prompt_sha="abc12345",
            draft="Bad draft.",
            latency_ms=100,
            outcome="eval",
        )
        database.upsert_grade(
            run_id=r1,
            grader="rule",
            passed=False,
            score=0.6,
            details={"failures": ["trailing_period", "not_conventional"]},
        )
        database.upsert_grade(
            run_id=r1, grader="human", passed=False, score=0.0, details={"note": "too vague"}
        )
        database.upsert_grade(
            run_id=r1,
            grader="judge:j1",
            passed=False,
            score=0.2,
            details={"reason": "misses main change"},
        )
        database.insert_run(
            commit_id=c2,
            model="m2",
            prompt_name="commit",
            prompt_sha="abc12345",
            draft="chore: aborted draft",
            latency_ms=80,
            outcome="aborted",
        )

    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "db", "log"])
    assert res.exit_code == 0, res.output
    assert f"#{c2}" in res.output
    assert "aborted" in res.output
    assert "chore: aborted draft" in res.output
    assert f"#{c1}" in res.output
    assert "feat: add alpha" in res.output
    assert res.output.index(f"#{c2}") < res.output.index(f"#{c1}")

    res = cli_runner.invoke(
        cli.cli, ["--db", str(db_file), "evals", "db", "log", "--source", "import", "-n", "1"]
    )
    assert res.exit_code == 0, res.output
    assert "feat: add alpha" in res.output
    assert "chore: aborted draft" not in res.output

    # `show` without an id shows the latest commit.
    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "db", "show"])
    assert res.exit_code == 0, res.output
    assert f"commit:  #{c2} (live)" in res.output
    assert "chore: aborted draft" in res.output
    assert "+b = 2" not in res.output

    # `show <id> --diff` prints runs, grades, and the diff.
    res = cli_runner.invoke(
        cli.cli, ["--db", str(db_file), "evals", "db", "show", str(c1), "--diff"]
    )
    assert res.exit_code == 0, res.output
    assert f"commit:  #{c1} (import)" in res.output
    assert "sha:     1111111" in res.output
    assert "trailing_period, not_conventional" in res.output
    assert "too vague" in res.output
    assert "misses main change" in res.output
    assert "+a = 1" in res.output

    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "db", "show", "9999"])
    assert res.exit_code == 1
    assert "commit #9999 not found" in res.output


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


def test_draft_command_from_piped_stdin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "gcllm.db"
    seen: list[tuple[str, str]] = []

    def fake_generate(diff_input: str, model: str, _prompt: runner.PromptSpec) -> runner.Generation:
        seen.append((diff_input, model))
        return runner.Generation(text="feat: add x", latency_ms=42)

    monkeypatch.chdir(tmp_path)  # not a git repo
    monkeypatch.setenv("GCLLM_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.setattr(runner, "generate_commit", fake_generate)

    diff_text = "diff --git a/a.py b/a.py\n+x = 1\n"
    res = CliRunner().invoke(
        cli.cli, ["--db", str(db_file), "draft", "-m", "my-model"], input=diff_text
    )
    assert res.exit_code == 0, res.output
    assert res.output == "feat: add x\n"
    assert seen == [(diff_text, "my-model")]
    assert not db_file.exists()

    empty_res = CliRunner().invoke(cli.cli, ["draft"], input="   \n")
    assert empty_res.exit_code == 1
    assert "empty diff on stdin" in empty_res.output


def test_draft_command_from_staged_changes_on_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo_with_commit(tmp_path / "repo")
    (repo / "new.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "new.py"], check=True)
    before = git.head_sha(repo)
    db_file = tmp_path / "gcllm.db"
    seen: list[str] = []

    def fake_generate(
        diff_input: str, _model: str, _prompt: runner.PromptSpec
    ) -> runner.Generation:
        seen.append(diff_input)
        return runner.Generation(text="feat: add new module", latency_ms=55)

    monkeypatch.chdir(repo)
    monkeypatch.setenv("GCLLM_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.setattr(cli, "_read_piped_stdin", lambda: None)
    monkeypatch.setattr(runner, "generate_commit", fake_generate)

    res = CliRunner().invoke(cli.cli, ["--db", str(db_file), "draft"])
    assert res.exit_code == 0, res.output
    assert res.output == "feat: add new module\n"
    assert len(seen) == 1
    assert "new.py" in seen[0]
    assert git.head_sha(repo) == before
    assert not db_file.exists()


def test_draft_command_treats_devnull_as_non_piped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo_with_commit(tmp_path / "repo")
    (repo / "staged.py").write_text("y = 2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "staged.py"], check=True)

    with Path(os.devnull).open(encoding="utf-8") as devnull:
        monkeypatch.setattr(sys, "stdin", devnull)
        assert cli._read_piped_stdin() is None


def test_split_command_prints_created_commits_before_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo_with_commit(tmp_path / "repo")
    (repo / "a.py").write_text("a = 1\n", encoding="utf-8")
    (repo / "b.py").write_text("b = 2\n", encoding="utf-8")

    monkeypatch.chdir(repo)
    monkeypatch.setenv("GCLLM_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.setattr(
        runner,
        "generate_json",
        lambda *_, **__: (
            {
                "commits": [
                    {"message": "feat: add a", "files": ["a.py"], "rationale": "a"},
                    {"message": "feat: add b", "files": ["b.py"], "rationale": "b"},
                ]
            },
            50,
        ),
    )

    real_commit = git.commit
    count = 0

    def fail_second(
        target: Path, draft: str, *, edit: bool = True, extra_args: tuple[str, ...] = ()
    ) -> git.CommitOutcome:
        nonlocal count
        count += 1
        if count == 2:
            return git.CommitOutcome(committed=False, sha=None, message=None)
        return real_commit(target, draft, edit=edit, extra_args=extra_args)

    monkeypatch.setattr(git, "commit", fail_second)

    res = CliRunner().invoke(cli.cli, ["split", "--yes"])
    assert res.exit_code == 1
    assert "Created " in res.output
    assert "feat: add a" in res.output
    assert "1 already created" in res.output


def test_evals_import_jsonl_and_run_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jsonl_file = tmp_path / "bench.jsonl"
    rows = [
        {"project": "org/a", "hash": "111", "diff": "+a = 1\n", "message": "feat: add a"},
        {"project": "org/b", "hash": "222", "diff": "+b = 2\n", "message": "fix: set b"},
        {"project": "org/c", "hash": "333", "diff": "+c = 3\n", "message": "chore: add c"},
    ]
    jsonl_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    db_file = tmp_path / "bench.db"
    cli_runner = CliRunner()

    res = cli_runner.invoke(
        cli.cli,
        ["--db", str(db_file), "evals", "import", "--jsonl", str(jsonl_file), "--limit", "2"],
    )
    assert res.exit_code == 0, res.output
    assert "Imported 2 commit(s)." in res.output

    # Re-importing the full file deduplicates the first two and adds only the third.
    res = cli_runner.invoke(
        cli.cli, ["--db", str(db_file), "evals", "import", "--jsonl", str(jsonl_file)]
    )
    assert res.exit_code == 0, res.output
    assert "Imported 1 commit(s)." in res.output

    monkeypatch.setattr(
        runner,
        "generate_commit",
        lambda *_, **__: runner.Generation(text="feat: update value", latency_ms=80),
    )
    res = cli_runner.invoke(cli.cli, ["--db", str(db_file), "evals", "run", "-m", "small-model"])
    assert res.exit_code == 0, res.output
    assert "[3/3] PASS (80 ms) feat: update value" in res.output

    res = cli_runner.invoke(
        cli.cli, ["--db", str(db_file), "evals", "db", "log", "--source", "import"]
    )
    assert res.exit_code == 0, res.output
    assert "org/a" in res.output
    assert "org/c" in res.output


def test_evals_import_jsonl_rejects_conflicting_flags_and_bad_input(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "bad.jsonl"
    jsonl_file.write_text("{bad json\n", encoding="utf-8")
    db_file = tmp_path / "bench.db"
    cli_runner = CliRunner()

    res = cli_runner.invoke(
        cli.cli,
        ["--db", str(db_file), "evals", "import", "--jsonl", str(jsonl_file), "--all-authors"],
    )
    assert res.exit_code == 2
    assert "cannot be combined" in res.output

    res = cli_runner.invoke(
        cli.cli, ["--db", str(db_file), "evals", "import", "--jsonl", str(jsonl_file)]
    )
    assert res.exit_code == 1
    assert "invalid JSON" in res.output


def test_draft_respects_configured_backend_and_prefix_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('backend = "claude"\n', encoding="utf-8")
    seen_models: list[str] = []

    def fake_generate(_diff: str, model: str, _prompt: runner.PromptSpec) -> runner.Generation:
        seen_models.append(model)
        return runner.Generation(text="feat: add backend config", latency_ms=30)

    monkeypatch.setenv("GCLLM_CONFIG", str(cfg_file))
    monkeypatch.delenv("GCLLM_BACKEND", raising=False)
    monkeypatch.delenv("GCLLM_MODEL", raising=False)
    monkeypatch.setattr(runner, "generate_commit", fake_generate)

    diff_text = "diff --git a/a.py b/a.py\n+x = 1\n"
    cli_runner = CliRunner()

    # Default model uses configured backend's default.
    res = cli_runner.invoke(cli.cli, ["draft"], input=diff_text)
    assert res.exit_code == 0, res.output

    # Unprefixed -m inherits configured backend.
    res = cli_runner.invoke(cli.cli, ["draft", "-m", "haiku"], input=diff_text)
    assert res.exit_code == 0, res.output

    # Explicit prefix overrides configured backend.
    res = cli_runner.invoke(cli.cli, ["draft", "-m", "llm:qwen3:1.7b"], input=diff_text)
    assert res.exit_code == 0, res.output

    assert seen_models == ["claude", "claude:haiku", "llm:qwen3:1.7b"]


def test_db_option_accepted_on_evals_and_db_subcommands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "custom.db"
    outer_db = tmp_path / "outer.db"
    cli_runner = CliRunner()

    for args in (
        ["evals", "--db", str(db_file), "db", "path"],
        ["evals", "db", "--db", str(db_file), "path"],
        ["evals", "db", "path", "--db", str(db_file)],
        ["--db", str(outer_db), "evals", "db", "path", "--db", str(db_file)],
    ):
        res = cli_runner.invoke(cli.cli, args)
        assert res.exit_code == 0, res.output
        assert res.output.strip() == str(db_file)

    repo = _init_repo_with_commit(tmp_path / "repo")
    monkeypatch.setattr(
        runner,
        "generate_commit",
        lambda *_, **__: runner.Generation(text="feat: add hello script", latency_ms=50),
    )

    res = cli_runner.invoke(cli.cli, ["evals", "import", str(repo), "--db", str(db_file)])
    assert res.exit_code == 0, res.output
    assert "Imported 1 commit(s)." in res.output

    res = cli_runner.invoke(cli.cli, ["evals", "run", "-m", "test-model", "--db", str(db_file)])
    assert res.exit_code == 0, res.output
    assert "PASS (50 ms) feat: add hello script" in res.output

    res = cli_runner.invoke(cli.cli, ["evals", "report", "--db", str(db_file)])
    assert res.exit_code == 0, res.output
    assert "test-model" in res.output
