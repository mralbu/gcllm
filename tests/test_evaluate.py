from pathlib import Path

import pytest
from click.testing import CliRunner

from gcllm import cli as cli_module
from gcllm import evaluate, importer, prompt
from gcllm.backends import BackendError
from gcllm.cli import APP_NAME, cli
from gcllm.config import Config, GenerationConfig
from gcllm.store import Store

from .conftest import FakeBackend, run_git

SETTINGS = GenerationConfig()


@pytest.fixture
def store(repo: Path) -> Store:
    """A log with two imported commits."""
    (repo / "app.py").write_text("def main():\n    return 2\n")
    run_git(repo, "add", "--all")
    run_git(repo, "commit", "--quiet", "-m", "Return two")
    made = Store()
    importer.import_history(repo, made, Config(), importer.ImportOptions())
    return made


def test_every_committed_change_gets_a_candidate(store: Store) -> None:
    todo, skipped = evaluate.pending(store.turns(), "fake-model", None)
    assert ([t.message for t in todo], skipped) == (["Add app", "Return two"], 0)
    backend = FakeBackend("First try.", "<think>hm</think>Second try")
    first, second = evaluate.run(backend, SETTINGS, todo)
    assert first.turn is not None
    assert second.turn is not None
    made, ref = second.turn, second.reference
    assert (made.source, made.outcome, made.message) == ("eval", "eval", "Second try")
    assert (made.final_message, made.commit_sha) == (None, None)
    assert (made.session_id, made.snapshot, made.prompt) == (
        ref.session_id,
        ref.snapshot,
        ref.prompt,
    )
    assert made.seq == ref.seq + 1
    assert made.turn_id != ref.turn_id
    assert made.params["model_id"] == "fake-model"
    assert backend.requests[1].user == ref.prompt
    assert backend.requests[1].system == prompt.system_prompt()


def test_a_change_is_evaluated_once_per_model(store: Store) -> None:
    todo, _ = evaluate.pending(store.turns(), "fake-model", None)
    for made in evaluate.run(FakeBackend("A message"), SETTINGS, todo[:1]):
        assert made.turn is not None
        store.append_turn(made.turn)
    todo, skipped = evaluate.pending(store.turns(), "fake-model", None)
    assert ([t.message for t in todo], skipped) == (["Return two"], 1)
    assert len(evaluate.pending(store.turns(), "another-model", None)[0]) == 2
    assert evaluate.pending(store.turns(), "fake-model", "gcllm") == ([], 0)


def test_a_prompt_too_long_for_the_model_is_shortened(store: Store) -> None:
    todo, _ = evaluate.pending(store.turns(), "fake-model", None)
    backend = FakeBackend(BackendError("too long", code="context"), "Fits now")
    (made,) = evaluate.run(backend, SETTINGS, todo[:1])
    assert made.turn is not None
    assert made.turn.truncated
    assert made.turn.prompt == backend.requests[1].user
    assert len(backend.requests[1].user) < len(backend.requests[0].user)
    assert backend.requests[1].user.endswith("Write the commit message for this change. /no_think")


def test_failures_are_reported(store: Store) -> None:
    todo, _ = evaluate.pending(store.turns(), "fake-model", None)
    backend = FakeBackend(BackendError("server is down"), "<think>nothing else")
    first, second = evaluate.run(backend, SETTINGS, todo)
    assert (first.turn, first.error) == (None, "server is down")
    assert (second.turn, second.error) == (None, "the model returned no commit message")


@pytest.mark.usefixtures("store")
def test_cli_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_module, "ensure_model", lambda model: Path(model))
    monkeypatch.setattr(cli_module, "generation_backend", lambda config: FakeBackend("A message"))
    runner = CliRunner()
    result = runner.invoke(cli, ["eval", "-n", "1"], prog_name=APP_NAME)
    assert (result.exit_code, result.stdout) == (0, "generated 1, failed 0, already done 0\n")
    assert "[1/1]" in result.stderr
    result = runner.invoke(cli, ["eval"], prog_name=APP_NAME)
    assert result.stdout == "generated 1, failed 0, already done 1\n"
    assert [t.source for t in Store().turns()] == ["history", "history", "eval", "eval"]
    listed = runner.invoke(cli, ["logs", "list", "--source", "eval"], prog_name=APP_NAME).stdout
    assert listed.count("A message") == 2
