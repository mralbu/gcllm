import re
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from gcllm import cli as cli_module
from gcllm import gitops
from gcllm.cli import APP_NAME, SHELLS, cli, skill_text
from gcllm.store import Store

from .conftest import FakeBackend, run_git


def invoke(*args: str) -> str:
    result = CliRunner().invoke(cli, args, prog_name=APP_NAME)
    assert result.exit_code == 0, result.output
    return result.stdout


def test_help() -> None:
    assert "Usage:" in invoke("--help")


def test_version() -> None:
    assert re.search(r"\d+\.\d+", invoke("--version"))


@pytest.mark.parametrize("shell", SHELLS)
def test_completion(shell: str) -> None:
    assert APP_NAME in invoke("completion", shell)


def test_skill_prints_skill_md() -> None:
    assert invoke("skill") == skill_text()


def test_skill_frontmatter() -> None:
    match = re.match(r"---\nname: (?P<name>.+)\ndescription: .+?\n---\n", skill_text(), re.DOTALL)
    assert match, "SKILL.md must start with YAML frontmatter (name, description)"
    assert match["name"] == APP_NAME


def test_skill_install(tmp_path: Path) -> None:
    invoke("skill", "--install", "--skills-dir", str(tmp_path))
    assert (tmp_path / APP_NAME / "SKILL.md").read_text(encoding="utf-8") == skill_text()


@pytest.fixture
def staged(repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository with a staged change, as the working directory, and a scripted model."""
    (repo / "app.py").write_text("def main():\n    return 2\n")
    run_git(repo, "add", "--all")
    monkeypatch.chdir(repo)
    monkeypatch.setattr(cli_module, "ensure_model", lambda model: Path(model))
    backend = FakeBackend("Update app", "Return two")
    monkeypatch.setattr(cli_module, "generation_backend", lambda config: backend)
    return repo


def run(*args: str, keys: str = "") -> tuple[int, str, str]:
    result = CliRunner().invoke(cli, args, prog_name=APP_NAME, input=keys)
    return result.exit_code, result.stdout, result.stderr


def test_yes_commits_the_first_message(staged: Path) -> None:
    code, out, err = run("--yes")
    assert (code, out) == (0, "Update app\n")
    assert gitops.recent_subjects(staged, 1) == ["Update app"]
    assert "Staged: 1 file(s), +1 -1" in err
    assert f"[{(gitops.head(staged) or '')[:7]}] Update app" in err
    assert next(iter(Store().turns())).outcome == "accepted"


def test_regenerate_then_accept(staged: Path) -> None:
    code, out, _ = run(keys="r\ny\n")
    assert (code, out) == (0, "Update app\nReturn two\n")
    assert gitops.recent_subjects(staged, 1) == ["Return two"]
    assert [t.outcome for t in Store().turns()] == ["regenerated", "accepted"]


def test_decline_is_the_default_answer(staged: Path) -> None:
    before = gitops.head(staged)
    code, _, err = run(keys="\n")
    assert code == 0
    assert "Nothing committed." in err
    assert gitops.head(staged) == before


def test_edit(staged: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replies = iter([None, "Return 2\n"])  # the editor is closed unchanged, then with a new text
    monkeypatch.setattr(click, "edit", lambda text: next(replies))
    code, _, err = run(keys="e\ne\n")
    assert code == 0
    assert "The message was not changed." in err
    assert gitops.recent_subjects(staged, 1) == ["Return 2"]
    assert next(iter(Store().turns())).outcome == "edited"


def test_dry_run_prints_without_committing(staged: Path) -> None:
    before = gitops.head(staged)
    code, out, _ = run("--dry-run", "--diff", "--debug")
    assert (code, out) == (0, "Update app\n")
    assert gitops.head(staged) == before


def test_logging_can_be_turned_off(staged: Path) -> None:
    path = cli_module.paths.config_file()
    path.parent.mkdir(parents=True)
    path.write_text("[log]\nenabled = false\n")
    assert run("--yes")[0] == 0
    assert list(Store().turns()) == []


def test_errors_are_reported_without_a_traceback(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(repo)
    code, _, err = run()
    assert (code, err) == (1, "Error: nothing staged: use `git add` first\n")
    monkeypatch.chdir(tmp_path)
    assert "not inside a git repository" in run()[2]


def test_info_and_stop_without_a_model() -> None:
    assert "not downloaded" in invoke("info")
    assert invoke("stop") == "The server was not running.\n"


def test_info_for_a_remote_backend() -> None:
    path = cli_module.paths.config_file()
    path.parent.mkdir(parents=True)
    path.write_text('[generation]\nbackend = "openai"\nmodel = "qwen3:4b"\n')
    assert "qwen3:4b at http://127.0.0.1:11434/v1" in invoke("info")
