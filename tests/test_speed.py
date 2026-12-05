from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gcllm import speed
from gcllm.backends import BackendError, Result
from gcllm.speed import Speed

from .conftest import FakeBackend

SPEEDS = st.builds(Speed, st.floats(20, 5000), st.floats(2, 500), st.floats(0, 30))
SECONDS = st.floats(0.1, 60)


def result(**fields: int) -> Result:
    return replace(Result("Add app", "tiny.gguf", latency_ms=900), **fields)


def test_no_limit_means_no_budget() -> None:
    assert speed.prompt_tokens(0, Speed()) is None
    assert speed.prompt_tokens(-1, Speed(), cold=True) is None


def test_the_budget_is_what_is_left_after_overhead_and_writing() -> None:
    known = Speed(prompt_tps=400, gen_tps=32, start_s=1.0)
    # Nine tenths of 2 s, less 0.2 s of overhead and 0.5 s to write 16 tokens, at 400 tokens
    # a second.
    assert speed.prompt_tokens(2.0, known) == 440
    assert speed.prompt_tokens(2.0, known, cold=True) == speed.MIN_PROMPT_TOKENS
    assert speed.prompt_tokens(4.0, known, cold=True) == 760
    assert speed.prompt_tokens(4.0, known) == 1160


@given(SPEEDS, SECONDS, SECONDS)
def test_more_time_never_means_a_smaller_budget(known: Speed, a: float, b: float) -> None:
    less, more = sorted((a, b))
    for cold in (False, True):
        small, large = (speed.prompt_tokens(s, known, cold) for s in (less, more))
        assert small is not None
        assert large is not None
        assert speed.MIN_PROMPT_TOKENS <= small <= large
    cold, warm = (speed.prompt_tokens(more, known, c) for c in (True, False))
    assert cold <= warm  # ty: ignore[unsupported-operator]


@given(SPEEDS, st.integers(64, 4000), st.integers(1, 20_000), st.integers(8, 64))
def test_a_measurement_moves_the_estimate_towards_it(
    known: Speed, tokens: int, millis: int, written: int
) -> None:
    measured = result(
        prompt_evaluated=tokens, prompt_ms=millis, completion_tokens=written, completion_ms=millis
    )
    new = speed.updated(known, measured, start_s=2.0)
    for old, now, seen in (
        (known.prompt_tps, new.prompt_tps, tokens / (millis / 1000)),
        (known.gen_tps, new.gen_tps, written / (millis / 1000)),
        (known.start_s, new.start_s, 2.0),
    ):
        assert min(old, seen) - 1e-6 <= now <= max(old, seen) + 1e-6


def test_measurements_too_small_to_trust_are_ignored() -> None:
    known = Speed()
    assert speed.updated(known, result()) == known  # a backend that reports no timings
    cached = result(prompt_evaluated=5, prompt_ms=1, completion_tokens=2, completion_ms=1)
    assert speed.updated(known, cached) == known  # nearly all of the prompt was cached


def test_speeds_are_remembered_per_model() -> None:
    assert speed.load("small") == Speed()
    fast = result(prompt_evaluated=1000, prompt_ms=1000, completion_tokens=40, completion_ms=500)
    assert not speed.known("small")
    speed.record("small", fast, start_s=0.5)
    # The first measurement replaces the guesses; the next ones are averaged in.
    assert speed.load("small") == Speed(1000, 80, 0.5)
    slow = result(prompt_evaluated=500, prompt_ms=1000, completion_tokens=40, completion_ms=1000)
    speed.record("small", slow, start_s=1.5)
    known = speed.load("small")
    assert (known.prompt_tps, known.gen_tps, known.start_s) == (750, 60, 1.0)
    assert (speed.known("small"), speed.known("other")) == (True, False)
    speed.record("other", fast)
    assert speed.load("small") == known


def test_calibrating_asks_the_model_to_read_and_write_a_little() -> None:
    backend = FakeBackend("Add totals")
    speed.calibrate(backend)
    (request,) = backend.requests
    assert 800 < len(request.user) < 2000
    assert request.max_tokens >= speed.REPLY_TOKENS
    speed.calibrate(FakeBackend(BackendError("the server is down")))  # reported by real use


@pytest.mark.parametrize("text", ["not json", "[]", '{"small": {"prompt_tps": -5, "new": 1}}'])
def test_a_damaged_file_falls_back_to_the_defaults(text: str) -> None:
    path = speed.paths.cache_dir() / "speed.json"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    assert speed.load("small") == Speed()
    speed.record("small", result(prompt_evaluated=500, prompt_ms=1000))
    assert Speed().prompt_tps < speed.load("small").prompt_tps <= 500
