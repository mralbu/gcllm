import json
import re
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from gcllm import cli_support, gitops, models, paths, prompt
from gcllm import config as config_module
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
def test_completions(shell: str) -> None:
    assert APP_NAME in invoke("completions", shell)


def test_commands_are_grouped() -> None:
    top = invoke("--help")
    for name in ("config", "prompts", "models", "evals", "logs", "stop", "completions", "skill"):
        assert f"\n  {name} " in top
    assert "\n  serve " not in top  # gcllm starts its server itself
    for name in ("import", "run", "label", "report", "export"):
        assert f"\n  {name} " in invoke("evals", "--help")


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
    monkeypatch.setattr(cli_support, "ensure_model", lambda model: Path(model))
    backend = FakeBackend("Update app", "Return two")
    monkeypatch.setattr(cli_support, "generation_backend", lambda config: backend)
    return repo


def run(*args: str, keys: str = "") -> tuple[int, str, str]:
    result = CliRunner().invoke(cli, args, prog_name=APP_NAME, input=keys)
    return result.exit_code, result.stdout, result.stderr


def test_yes_commits_the_first_message(staged: Path) -> None:
    code, out, err = run("--yes")
    assert (code, out) == (0, "Update app\n")
    assert gitops.recent_subjects(staged, 1) == ["Update app"]
    assert "Staged: 1 file(s), +1 -1" in err
    assert "Response (0.0 s):" in err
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
    assert run("config", "set", "log.enabled", "false")[0] == 0
    assert run("--yes")[0] == 0
    assert list(Store().turns()) == []


def test_options_apply_to_one_commit(staged: Path) -> None:
    code, _, err = run("--prompt", "nope")
    assert (code, err.splitlines()[-1][:29]) == (1, "Error: unknown prompt 'nope':")
    assert run("--yes", "--prompt", "commit-v2", "--max-seconds", "0")[0] == 0
    (turn,) = Store().turns()
    assert (turn.prompt_version, turn.params["max_seconds"]) == ("commit-v2", 0.0)


def test_errors_are_reported_without_a_traceback(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(repo)
    code, _, err = run()
    assert (code, err) == (1, "Error: nothing staged: use `git add` first\n")
    monkeypatch.chdir(tmp_path)
    assert "not inside a git repository" in run()[2]


def test_config_show_and_stop_without_a_model() -> None:
    shown = invoke("config", "show")
    assert "not created: these are the defaults" in shown
    assert "not downloaded: `gcllm models pull qwen3-0.6b`" in shown
    assert "# budget:  2 s allows a prompt of " in shown
    assert "# prompt:  conventional-v1 (the one that suits this model)" in shown
    assert config_module.parse(shown) == config_module.Config()  # the output is a valid file
    assert invoke("stop") == "The server was not running.\n"


def test_config_set_writes_the_file_and_show_reflects_it() -> None:
    assert invoke("config", "path").strip() == str(paths.config_file())
    invoke("config", "set", "generation.backend", "openai")
    invoke("config", "set", "generation.model", "qwen3:4b")
    assert paths.config_file().read_text() == (
        '[generation]\nbackend = "openai"\nmodel = "qwen3:4b"\n'
    )
    shown = invoke("config", "show")
    assert "# model:   qwen3:4b at http://127.0.0.1:11434/v1" in shown
    assert "not created" not in shown
    assert config_module.parse(shown).generation.model == "qwen3:4b"
    code, _, err = run("config", "set", "generation.modle", "x")
    assert (code, err) == (
        1,
        "Error: unknown setting 'generation.modle': see `gcllm config show`\n",
    )


def test_config_edit_creates_the_file_and_checks_it(monkeypatch: pytest.MonkeyPatch) -> None:
    edits = iter(["[server]\nn_ctx = 4096\n", "[server]\nn_ctx = 'big'\n"])

    def editor(filename: str) -> None:
        assert Path(filename).read_text().startswith("#")  # a new file explains itself
        Path(filename).write_text("# mine\n" + next(edits))

    monkeypatch.setattr(click, "edit", editor)
    assert run("config", "edit")[0] == 0
    assert config_module.load().server.n_ctx == 4096
    code, _, err = run("config", "edit")
    assert (code, err) == (1, "Error: [server] n_ctx must be int\n")


def test_prompts_list_show_and_edit(monkeypatch: pytest.MonkeyPatch) -> None:
    listed = invoke("prompts", "list").splitlines()
    assert [line.split()[0] for line in listed] == prompt.versions()
    assert "conventional-v1    built in  in use (the default for this model)" in listed
    assert invoke("prompts", "show") == prompt.load("conventional-v1")[1] + "\n"
    assert invoke("prompts", "show", "commit-v2") == prompt.load("commit-v2")[1] + "\n"
    assert run("prompts", "show", "nope") == (1, "", run("prompts", "show", "nope")[2])

    def editor(filename: str) -> None:
        # A new prompt starts as a copy of the one in use.
        assert Path(filename).read_text() == prompt.load("conventional-v1")[1] + "\n"
        Path(filename).write_text("Write the subject in French.\n")

    monkeypatch.setattr(click, "edit", editor)
    code, out, err = run("prompts", "edit", "team")
    version = prompt.load("team")[0]
    assert (code, out) == (0, "")
    assert err == (
        f"Created {paths.prompts_dir() / 'team.md'}\n"
        f"{version}: use it with `gcllm config set generation.prompt team`\n"
    )
    assert invoke("prompts", "list").splitlines()[-1] == "team               yours"
    invoke("config", "set", "generation.prompt", "team")
    assert invoke("prompts", "list").splitlines()[-1] == "team               yours     in use"
    assert invoke("prompts", "show") == "Write the subject in French.\n"
    assert "# prompt:  team\n" in invoke("config", "show")


def test_prompts_edit_from_another_prompt_and_use_it(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(click, "edit", lambda filename: seen.append(Path(filename).read_text()))
    code, _, err = run("prompts", "edit", "plain", "--from", "commit-v2", "--use")
    assert (code, seen) == (0, [prompt.load("commit-v2")[1] + "\n"])
    assert err.endswith(f"{prompt.load('plain')[0]} is in use\n")
    assert config_module.load().generation.prompt == "plain"
    # Editing it again keeps its text, whatever --from says.
    (paths.prompts_dir() / "plain.md").write_text("Mine.\n")
    assert run("prompts", "edit", "plain", "--from", "commit-v1")[0] == 0
    assert seen[-1] == "Mine.\n"
    for name, problem in (("commit-v1", "one of gcllm's own prompts"), ("a/b", "not a name")):
        code, _, err = run("prompts", "edit", name)
        assert (code, problem in err) == (1, True)


def test_config_set_refuses_a_prompt_that_does_not_exist() -> None:
    code, _, err = run("config", "set", "generation.prompt", "nope")
    assert (code, "unknown prompt 'nope'" in err) == (1, True)
    assert not paths.config_file().exists()
    invoke("config", "set", "generation.prompt", "commit-v2")
    invoke("config", "set", "generation.prompt", "")  # back to the model's own
    assert config_module.load().generation.prompt_name == "conventional-v1"


def test_models_list_and_pull(monkeypatch: pytest.MonkeyPatch) -> None:
    listed = invoke("models", "list").splitlines()
    assert [line.split()[0] for line in listed] == list(models.CATALOG)
    assert listed[0].split()[1:] == ["639", "MB", "not", "downloaded", "generation"]
    assert listed[-1].endswith("judge")
    asked: list[str] = []
    monkeypatch.setattr(cli_support, "ensure_model", lambda m: asked.append(m) or Path(m))
    assert invoke("models", "pull") == "qwen3-0.6b\n"
    assert invoke("models", "pull", "qwen3-4b") == "qwen3-4b\n"
    assert asked == ["qwen3-0.6b", "qwen3-4b"]
    monkeypatch.undo()
    code, _, err = run("models", "pull", "nope")
    assert (code, "unknown model 'nope'" in err) == (1, True)


CRITERIA = ("accurate", "main_change", "same_change", "specific")  # of both built-in rubrics
ALL_YES = json.dumps({name: {"reason": "r", "answer": "yes"} for name in CRITERIA})


@pytest.fixture
def judged(staged: Path, monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    """Two logged turns (one regenerated, one accepted) and a scripted judge."""
    run(keys="r\ny\n")
    backend = FakeBackend(ALL_YES)
    monkeypatch.setattr(cli_support, "judge_backend", lambda config: backend)
    return backend


def test_label_grades_each_message_once(judged: FakeBackend) -> None:
    code, out, err = run("evals", "label")
    assert (code, out) == (0, "labelled 2, failed 0, already labelled 0\n")
    assert "1.00  Update app" in err
    assert "1.00  Return two" in err
    labels = list(Store().labels())
    assert [label["score"] for label in labels] == [1.0, 1.0]
    # The proposal that was passed over is compared with the message that was committed.
    assert [label["rubric"] for label in labels] == ["candidate-v1", "commit-v1"]
    assert "committed: use it to tell what" in judged.requests[0].user
    assert "\nReturn two\n\nCommit message to grade:\nUpdate app" in judged.requests[0].user
    assert {label["turn_id"] for label in labels} == {t.turn_id for t in Store().turns()}
    assert run("evals", "label")[1] == "labelled 0, failed 0, already labelled 2\n"
    assert len(judged.requests) == 2
    shown = json.loads(run("logs", "show", labels[0]["turn_id"][:8])[1])
    assert shown["message"] == "Update app"
    assert shown["labels"][0]["criteria"]["accurate"]["reasons"] == ["r"]


def test_label_limit_and_source(judged: FakeBackend) -> None:
    none = "labelled 0, failed 0, already labelled 0\n"
    assert run("evals", "label", "--source", "history")[1] == none
    assert run("evals", "label", "-n", "1")[1] == "labelled 1, failed 0, already labelled 0\n"
    assert run("evals", "label")[1] == "labelled 1, failed 0, already labelled 1\n"


def test_label_reports_failures_and_can_be_rerun(judged: FakeBackend) -> None:
    judged.replies = ["no json", ALL_YES]
    code, out, err = run("evals", "label")
    assert (code, out) == (0, "labelled 1, failed 1, already labelled 0\n")
    assert "failed: the judge gave no valid answer" in err
    assert run("evals", "label")[1] == "labelled 1, failed 0, already labelled 1\n"


def test_label_with_a_rubric_of_your_own(judged: FakeBackend, tmp_path: Path) -> None:
    rubric = tmp_path / "short.toml"
    rubric.write_text('[[criterion]]\nname = "specific"\ndescription = "Is it specific?"\n')
    assert run("evals", "label", "--rubric", str(rubric))[1].startswith("labelled 2, failed 0")
    assert {label["rubric"] for label in Store().labels()} == {"short"}
    rubric.write_text("[judge]\n")
    code, _, err = run("evals", "label", "--rubric", str(rubric))
    assert code == 1
    assert "no [[criterion]]" in err
