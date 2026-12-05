"""How fast this machine runs each model, learned from use, and what fits in a time budget."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from . import paths
from .backends import Backend, BackendError, Request, Result

OVERHEAD_S = 0.2  # starting gcllm, asking git for the diff, the round trip to the server
REPLY_TOKENS = 16  # a subject line, with the model's empty reasoning block
MIN_PROMPT_TOKENS = 200  # below this a model cannot see enough of a change to describe it
MIN_SAMPLE_TOKENS = 64  # shorter measurements are mostly noise
MIN_REPLY_SAMPLE = 8
WEIGHT = 0.5  # of a new measurement against what was known
MARGIN = 0.9  # of the time is planned for: the machine may be busier than when it was measured
SAMPLE_LINES = 24  # of the made-up diff used to measure a model: about 400 tokens


@dataclass(frozen=True)
class Speed:
    """Tokens per second for reading a prompt and for writing, and seconds to start the server.

    The defaults are cautious guesses for a small model on an older laptop without a GPU.
    """

    prompt_tps: float = 250.0
    gen_tps: float = 30.0
    start_s: float = 1.5


def _file() -> Path:
    return paths.cache_dir() / "speed.json"


def _read() -> dict[str, dict[str, float]]:
    try:
        data = json.loads(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def load(model: str) -> Speed:
    """What is known about `model`'s speed here (the defaults before its first use)."""
    known = _read().get(model, {})
    usable = {k: float(v) for k, v in known.items() if k in Speed.__dataclass_fields__ and v > 0}
    return Speed(**usable)


def known(model: str) -> bool:
    """Whether `model`'s speed has been measured here."""
    return model in _read()


def updated(
    speed: Speed, result: Result, start_s: float | None = None, weight: float = WEIGHT
) -> Speed:
    """`speed` after taking one result's timings into account (`weight` is the result's)."""

    def blend(old: float, new: float) -> float:
        return old * (1 - weight) + new * weight

    prompt_tps, gen_tps, start = speed.prompt_tps, speed.gen_tps, speed.start_s
    if result.prompt_evaluated >= MIN_SAMPLE_TOKENS and result.prompt_ms > 0:
        prompt_tps = blend(prompt_tps, result.prompt_evaluated / (result.prompt_ms / 1000))
    if result.completion_tokens >= MIN_REPLY_SAMPLE and result.completion_ms > 0:
        gen_tps = blend(gen_tps, result.completion_tokens / (result.completion_ms / 1000))
    if start_s is not None and start_s > 0:
        start = blend(start, start_s)
    return Speed(prompt_tps, gen_tps, start)


def record(model: str, result: Result, start_s: float | None = None) -> None:
    """Remember what one result says about `model`'s speed. Never fails a commit."""
    # A first measurement replaces the guesses; later ones are averaged in.
    new = updated(load(model), result, start_s, WEIGHT if known(model) else 1.0)
    try:
        data = _read()
        data[model] = asdict(new)
        paths.private_dir(paths.cache_dir())
        _file().write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        return


def calibrate(backend: Backend) -> None:
    """Have the model read and write a little, so that its speed is known before it matters."""
    lines = "\n".join(
        f"+    total_{i} = compute(values[{i}], scale={i})" for i in range(SAMPLE_LINES)
    )
    user = f"Diff:\n{lines}\n\nWrite the commit message for this change. /no_think"
    request = Request("You write git commit messages.", user, max_tokens=24, seed=0)
    try:
        backend.generate(request)  # the local backend records what it measures
    except BackendError:
        return  # a real request will report what is wrong


def prompt_tokens(max_seconds: float, speed: Speed, cold: bool = False) -> int | None:
    """How long a prompt may be for a message to take `max_seconds` (None: no limit).

    A cold start (the server is not running) spends part of the time loading the model. When
    nothing useful fits, the minimum is returned and the message takes longer than asked.
    """
    if max_seconds <= 0:
        return None
    left = max_seconds * MARGIN - OVERHEAD_S - REPLY_TOKENS / speed.gen_tps
    if cold:
        left -= speed.start_s
    return max(round(left * speed.prompt_tps), MIN_PROMPT_TOKENS)
