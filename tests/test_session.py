from pathlib import Path

import pytest

from gcllm import gitops, prompt, session
from gcllm.backends import BackendError
from gcllm.config import Config, GenerationConfig
from gcllm.store import Store

from .conftest import FakeBackend, run_git


@pytest.fixture
def staged(repo: Path) -> Path:
    (repo / "app.py").write_text("def main():\n    return 2\n")
    run_git(repo, "add", "--all")
    return repo


def decisions(*items: session.Decision) -> session.Ask:
    queue = list(items)
    return lambda _candidate: queue.pop(0)


ACCEPT = session.Decision("accept")


def test_accept_commits_and_logs(staged: Path, tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    backend = FakeBackend("<think>\n\n</think>\n\nReturn two")
    outcome = session.run(staged, backend, Config(), decisions(ACCEPT), store=store)
    assert outcome.outcome == "accepted"
    assert outcome.commit_sha == gitops.head(staged)
    assert gitops.recent_subjects(staged, 1) == ["Return two"]
    (turn,) = store.turns()
    assert (turn.message, turn.final_message, turn.outcome) == (
        "Return two",
        "Return two",
        "accepted",
    )
    assert turn.commit_sha == outcome.commit_sha
    assert turn.snapshot is not None
    assert (store.snapshots_dir / turn.snapshot).exists()
    assert "+    return 2" in turn.prompt
    assert turn.raw_response == "<think>\n\n</think>\n\nReturn two"
    assert turn.params["seed"] == 0


def test_edit_commits_the_edited_message(staged: Path, tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    ask = decisions(session.Decision("edit", "Return 2 instead of 1"))
    outcome = session.run(staged, FakeBackend("Return two"), Config(), ask, store=store)
    assert outcome.outcome == "edited"
    assert gitops.recent_subjects(staged, 1) == ["Return 2 instead of 1"]
    (turn,) = store.turns()
    assert (turn.message, turn.final_message) == ("Return two", "Return 2 instead of 1")


def test_an_unchanged_edit_counts_as_accepted(staged: Path) -> None:
    ask = decisions(session.Decision("edit", "Return two"))
    assert session.run(staged, FakeBackend("Return two"), Config(), ask).outcome == "accepted"


def test_regenerate_logs_both_candidates_in_one_session(staged: Path, tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    backend = FakeBackend("Update app", "Return two")
    ask = decisions(session.Decision("regenerate"), ACCEPT)
    session.run(staged, backend, Config(), ask, store=store)
    first, second = store.turns()
    assert (first.outcome, second.outcome) == ("regenerated", "accepted")
    assert first.session_id == second.session_id
    assert (first.seq, second.seq) == (0, 1)
    assert first.snapshot == second.snapshot
    assert backend.requests[0].seed != backend.requests[1].seed


def test_decline_commits_nothing(staged: Path, tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    before = gitops.head(staged)
    ask = decisions(session.Decision("decline"))
    outcome = session.run(staged, FakeBackend("Return two"), Config(), ask, store=store)
    assert (outcome.outcome, outcome.commit_sha) == ("declined", None)
    assert gitops.head(staged) == before
    assert next(iter(store.turns())).outcome == "declined"


def test_dry_run_commits_nothing(staged: Path, tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    before = gitops.head(staged)
    options = session.Options(dry_run=True)
    outcome = session.run(
        staged, FakeBackend("Return two"), Config(), decisions(ACCEPT), options, store
    )
    assert (outcome.outcome, outcome.message) == ("dry_run", "Return two")
    assert gitops.head(staged) == before


def test_an_empty_reply_is_retried(staged: Path) -> None:
    backend = FakeBackend("<think>only thinking</think>", "Return two")
    outcome = session.run(staged, backend, Config(), decisions(ACCEPT))
    assert outcome.message == "Return two"
    assert len(backend.requests) == 2


def test_no_usable_reply_is_an_error(staged: Path) -> None:
    with pytest.raises(BackendError, match="no commit message"):
        session.run(staged, FakeBackend("<think></think>"), Config(), decisions(ACCEPT))


def test_a_prompt_that_does_not_fit_is_shortened(staged: Path) -> None:
    (staged / "big.py").write_text("\n".join(f"v{i} = {i}" for i in range(3000)))
    run_git(staged, "add", "--all")
    backend = FakeBackend(BackendError("too long", "context"), "Add big module")
    outcome = session.run(staged, backend, Config(), decisions(ACCEPT))
    assert outcome.message == "Add big module"
    assert len(backend.requests[1].user) < len(backend.requests[0].user)


def test_a_time_limit_cuts_the_prompt_but_the_whole_change_is_logged(
    staged: Path, tmp_path: Path
) -> None:
    (staged / "big.py").write_text("\n".join(f"v{i} = {i}" for i in range(200)))
    run_git(staged, "add", "--all")
    store = Store(tmp_path / "data")
    backend = FakeBackend("Add big module", budget=300)
    config = Config(generation=GenerationConfig(prompt="commit-v2", max_seconds=1.5))
    session.run(staged, backend, config, decisions(ACCEPT), store=store)
    (turn,) = store.turns()
    assert turn.prompt == backend.requests[0].user
    assert turn.truncated
    assert turn.full_prompt is not None
    assert len(turn.prompt) < 300 * prompt.CHARS_PER_TOKEN < len(turn.full_prompt)
    assert "+v199 = 199" in turn.full_prompt
    assert "+v199 = 199" not in turn.prompt
    assert (turn.prompt_version, turn.params["max_seconds"]) == ("commit-v2", 1.5)
    assert backend.requests[0].system == prompt.load("commit-v2")[1]


def test_a_small_change_is_shown_whole_within_the_time_limit(staged: Path, tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    session.run(
        staged, FakeBackend("Return two", budget=300), Config(), decisions(ACCEPT), store=store
    )
    (turn,) = store.turns()
    assert (turn.truncated, turn.full_prompt) == (False, None)


def test_no_time_limit_or_reasoning_shows_all_that_fits(staged: Path) -> None:
    (staged / "big.py").write_text("\n".join(f"v{i} = {i}" for i in range(200)))
    run_git(staged, "add", "--all")
    seen: list[session.Candidate] = []

    def ask(candidate: session.Candidate) -> session.Decision:
        seen.append(candidate)
        return session.Decision("decline")

    unlimited = Config(generation=GenerationConfig(max_seconds=0))
    session.run(staged, FakeBackend("Add big module", budget=300), unlimited, ask)
    thinking = session.Options(reasoning=True)
    session.run(staged, FakeBackend("Add big module", budget=300), Config(), ask, thinking)
    for candidate in seen:
        assert "+v199 = 199" in candidate.prompt
        assert candidate.full_prompt is None


def test_other_backend_errors_propagate(staged: Path) -> None:
    with pytest.raises(BackendError, match="boom"):
        session.run(staged, FakeBackend(BackendError("boom")), Config(), decisions(ACCEPT))


def test_reasoning_uses_the_larger_token_budget(staged: Path) -> None:
    backend = FakeBackend("<think>the value changed</think>Return two")
    config = Config()
    seen: list[session.Candidate] = []

    def ask(candidate: session.Candidate) -> session.Decision:
        seen.append(candidate)
        return ACCEPT

    session.run(staged, backend, config, ask, session.Options(reasoning=True))
    assert seen[0].reasoning == "the value changed"
    assert backend.requests[0].max_tokens == config.generation.reasoning_max_tokens
    assert "/no_think" not in backend.requests[0].user
