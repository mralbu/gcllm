"""Generate messages for changes already in the log, without committing anything.

This is the quick way to compare models, prompts and time limits on your own history: each run
adds one candidate per committed change (source "eval"), `gcllm evals label` grades them
against the message that was committed, and `gcllm evals report` puts them side by side.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from . import prompt
from .backends import Backend, BackendError, Budget, Request, Result
from .config import GenerationConfig
from .logs import full_prompt, reference, sessions
from .store import Turn, new_id, now

SHORTEN_ATTEMPTS = 4  # tries per change, halving the diff when it does not fit the model


@dataclass(frozen=True)
class Variant:
    """What makes one run's candidates different from another's for the same change."""

    model: str  # as the backend names it
    prompt: str  # the prompt version
    max_seconds: float  # the time limit the diff was cut for (0: none)


@dataclass(frozen=True)
class Generated:
    reference: Turn
    turn: Turn | None  # None when the model failed
    error: str | None = None


def variant(backend: Backend, settings: GenerationConfig) -> Variant:
    limited = backend.prompt_budget(settings.max_seconds, cold=False) is not None
    version, _ = prompt.load(settings.prompt_name)
    return Variant(backend.model, version, settings.max_seconds if limited else 0.0)


def _variant(turn: Turn) -> tuple[str, Variant]:
    params = turn.params
    made = Variant(
        params.get("model_id", ""), turn.prompt_version or "", params.get("max_seconds", 0.0)
    )
    return turn.session_id, made


def pending(turns: Iterable[Turn], wanted: Variant, source: str | None) -> tuple[list[Turn], int]:
    """The committed changes with no candidate of this variant, and how many have one."""
    groups = sessions(turns)
    done = {_variant(turn) for group in groups for turn in group if turn.source == "eval"}
    todo = []
    skipped = 0
    for group in groups:
        ref = reference(group)
        if ref is None or (source and ref.source != source):
            continue
        if (ref.session_id, wanted) in done:
            skipped += 1
        else:
            # Carry the session's last position, so the candidate is appended after it.
            todo.append(replace(ref, seq=max(turn.seq for turn in group)))
    return sorted(todo, key=lambda turn: turn.timestamp), skipped


def _generate(
    backend: Backend, settings: GenerationConfig, system: str, user: str
) -> tuple[Result, str]:
    """The model's reply, and the prompt it fitted: halved while it exceeds the context."""
    for attempt in range(SHORTEN_ATTEMPTS):
        request = Request(
            system=system,
            user=user,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
            top_k=settings.top_k,
            top_p=settings.top_p,
            seed=0,
        )
        try:
            return backend.generate(request), user
        except BackendError as err:
            if err.code != "context" or attempt == SHORTEN_ATTEMPTS - 1:
                raise
            user = prompt.shorten(user)
    raise AssertionError("unreachable")  # the loop returns or raises


def _candidate(
    backend: Backend, settings: GenerationConfig, ref: Turn, made: Variant, budget: Budget | None
) -> Turn:
    _, system = prompt.load(settings.prompt_name)
    # The change is shown as fully as it was logged, less what the time limit takes away
    # and what this model cannot hold.
    whole = full_prompt(ref)
    limits = prompt.Limits.within(1 << 30, budget)
    result, user = _generate(backend, settings, system, prompt.refit(whole, system, limits))
    reply = prompt.parse(result.text)
    if not reply.message:
        raise BackendError("the model returned no commit message")
    return replace(
        ref,
        turn_id=new_id(),
        seq=ref.seq + 1,
        timestamp=now(),
        source="eval",
        prompt=user,
        full_prompt=None,
        truncated=ref.truncated or user != whole,
        message=reply.message,
        outcome="eval",
        final_message=None,
        commit_sha=None,
        backend=backend.name,
        model=result.model,
        prompt_version=made.prompt,
        params={
            "model_id": made.model,
            "max_seconds": made.max_seconds,
            "max_prompt_tokens": budget and budget.tokens,
            "max_tokens": settings.max_tokens,
            "temperature": settings.temperature,
            "top_k": settings.top_k,
            "top_p": settings.top_p,
            "seed": 0,
        },
        latency_ms=result.latency_ms,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        raw_response=result.text,
    )


def run(backend: Backend, settings: GenerationConfig, todo: Iterable[Turn]) -> Iterator[Generated]:
    """A candidate for each change in `todo` (as `pending` returns them).

    The time limit is applied as for a commit made while the model is loaded, and with the
    speed known when the run starts, so that every change of a run is cut the same way.
    """
    made = variant(backend, settings)
    budget = backend.prompt_budget(settings.max_seconds, cold=False)
    for ref in todo:
        try:
            yield Generated(ref, _candidate(backend, settings, ref, made, budget))
        except BackendError as err:
            yield Generated(ref, None, str(err))
