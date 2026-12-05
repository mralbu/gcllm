from dataclasses import replace
from pathlib import Path

import pytest
from click.testing import CliRunner

from gcllm import cli_support, evaluate, importer, prompt
from gcllm.backends import BackendError
from gcllm.cli import APP_NAME, cli
from gcllm.config import Config, GenerationConfig
from gcllm.store import Store

from .conftest import FakeBackend, run_git

SETTINGS = GenerationConfig()
FAKE = evaluate.Variant("fake-model", "conventional-v1", 0.0)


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
    todo, skipped = evaluate.pending(store.turns(), FAKE, None)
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
    assert (made.prompt_version, made.params["max_seconds"]) == ("conventional-v1", 0.0)
    assert backend.requests[1].user == ref.prompt
    assert backend.requests[1].system == prompt.load("conventional-v1")[1]


def test_a_change_is_evaluated_once_per_model(store: Store) -> None:
    todo, _ = evaluate.pending(store.turns(), FAKE, None)
    for made in evaluate.run(FakeBackend("A message"), SETTINGS, todo[:1]):
        assert made.turn is not None
        store.append_turn(made.turn)
    todo, skipped = evaluate.pending(store.turns(), FAKE, None)
    assert ([t.message for t in todo], skipped) == (["Return two"], 1)
    assert evaluate.pending(store.turns(), FAKE, "gcllm") == ([], 0)
    # Another model, prompt or time limit is another run over every change.
    for other in (
        replace(FAKE, model="another-model"),
        replace(FAKE, prompt="commit-v2"),
        replace(FAKE, max_seconds=2.0),
    ):
        assert len(evaluate.pending(store.turns(), other, None)[0]) == 2


def test_the_variant_is_what_the_backend_and_settings_make_it() -> None:
    limited = replace(SETTINGS, prompt="commit-v2", max_seconds=2.0)
    assert evaluate.variant(FakeBackend("m", budget=300), limited) == evaluate.Variant(
        "fake-model", "commit-v2", 2.0
    )
    # A backend that cannot tell how fast it is applies no time limit.
    assert evaluate.variant(FakeBackend("m"), limited).max_seconds == 0.0


def test_a_time_limit_cuts_the_diff_and_another_prompt_is_used(store: Store, repo: Path) -> None:
    (repo / "big.py").write_text("".join(f"value_{i} = {i}\n" for i in range(400)))
    run_git(repo, "add", "--all")
    run_git(repo, "commit", "--quiet", "-m", "Add values")
    importer.import_history(repo, store, Config(), importer.ImportOptions())
    settings = replace(SETTINGS, prompt="commit-v2", max_seconds=2.0)
    backend = FakeBackend("Add values", budget=300)
    todo, _ = evaluate.pending(store.turns(), evaluate.variant(backend, settings), None)
    made = [m.turn for m in evaluate.run(backend, settings, todo) if m.turn][-1]
    ref = todo[-1]
    assert backend.requests[-1].system == prompt.load("commit-v2")[1]
    assert len(made.prompt) < len(ref.prompt) / 4
    assert made.prompt.endswith("Write the commit message for this change. /no_think")
    assert "value_0 = 0" in made.prompt
    assert made.truncated
    assert (made.prompt_version, made.params["max_seconds"]) == ("commit-v2", 2.0)
    assert made.params["max_prompt_tokens"] == 300
    # A small change fits the same limit whole.
    assert backend.requests[0].user == todo[0].prompt


def test_a_prompt_too_long_for_the_model_is_shortened(store: Store) -> None:
    todo, _ = evaluate.pending(store.turns(), FAKE, None)
    backend = FakeBackend(BackendError("too long", code="context"), "Fits now")
    (made,) = evaluate.run(backend, SETTINGS, todo[:1])
    assert made.turn is not None
    assert made.turn.truncated
    assert made.turn.prompt == backend.requests[1].user
    assert len(backend.requests[1].user) < len(backend.requests[0].user)
    assert backend.requests[1].user.endswith("Write the commit message for this change. /no_think")


def test_failures_are_reported(store: Store) -> None:
    todo, _ = evaluate.pending(store.turns(), FAKE, None)
    backend = FakeBackend(BackendError("server is down"), "<think>nothing else")
    first, second = evaluate.run(backend, SETTINGS, todo)
    assert (first.turn, first.error) == (None, "server is down")
    assert (second.turn, second.error) == (None, "the model returned no commit message")


@pytest.mark.usefixtures("store")
def test_cli_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_support, "ensure_model", lambda model: Path(model))
    backend = FakeBackend("A message")
    monkeypatch.setattr(cli_support, "generation_backend", lambda config: backend)
    runner = CliRunner()
    result = runner.invoke(cli, ["evals", "run", "-n", "1"], prog_name=APP_NAME)
    assert (result.exit_code, result.stdout) == (0, "generated 1, failed 0, already done 0\n")
    assert "[1/1]" in result.stderr
    result = runner.invoke(cli, ["evals", "run"], prog_name=APP_NAME)
    assert result.stdout == "generated 1, failed 0, already done 1\n"
    assert [t.source for t in Store().turns()] == ["history", "history", "eval", "eval"]
    result = runner.invoke(cli, ["evals", "run", "--prompt", "commit-v2"], prog_name=APP_NAME)
    assert result.stdout == "generated 2, failed 0, already done 0\n"
    assert backend.requests[-1].system == prompt.load("commit-v2")[1]
    result = runner.invoke(cli, ["evals", "run", "--prompt", "nope"], prog_name=APP_NAME)
    assert (result.exit_code, "unknown prompt 'nope'" in result.stderr) == (1, True)
    listed = runner.invoke(cli, ["logs", "list", "--source", "eval"], prog_name=APP_NAME).stdout
    assert listed.count("A message") == 4
