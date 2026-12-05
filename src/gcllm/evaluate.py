"""Generate messages for changes already in the log, without committing anything.

This is the quick way to compare models, prompts and settings on your own history: each run
adds one candidate per committed change (source "eval"), `gcllm judge` grades them, and
`gcllm report` puts them next to the messages that were really used.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from . import prompt
from .backends import Backend, BackendError, Request, Result
from .config import GenerationConfig
from .harbor import reference, sessions
from .store import Turn, new_id, now

SHORTEN_ATTEMPTS = 4  # tries per change, halving the diff when it does not fit the model


@dataclass(frozen=True)
class Generated:
    reference: Turn
    turn: Turn | None  # None when the model failed
    error: str | None = None


def _key(turn: Turn) -> tuple[str, str | None, str | None]:
    return (turn.session_id, turn.params.get("model_id"), turn.prompt_version)


def pending(turns: Iterable[Turn], model: str, source: str | None) -> tuple[list[Turn], int]:
    """The committed changes this model and prompt have no candidate for, and how many have one."""
    groups = sessions(turns)
    done = {_key(turn) for group in groups for turn in group if turn.source == "eval"}
    todo = []
    skipped = 0
    for group in groups:
        ref = reference(group)
        if ref is None or (source and ref.source != source):
            continue
        if (ref.session_id, model, prompt.PROMPT_VERSION) in done:
            skipped += 1
        else:
            # Carry the session's last position, so the candidate is appended after it.
            todo.append(replace(ref, seq=max(turn.seq for turn in group)))
    return sorted(todo, key=lambda turn: turn.timestamp), skipped


def _generate(backend: Backend, settings: GenerationConfig, user: str) -> tuple[Result, str]:
    """The model's reply, and the prompt it fitted: halved while it exceeds the context."""
    for attempt in range(SHORTEN_ATTEMPTS):
        request = Request(
            system=prompt.system_prompt(),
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


def _candidate(backend: Backend, settings: GenerationConfig, ref: Turn) -> Turn:
    # The change is shown as it was when it was logged, unless this model cannot hold it.
    result, user = _generate(backend, settings, ref.prompt)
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
        truncated=ref.truncated or user != ref.prompt,
        message=reply.message,
        outcome="eval",
        final_message=None,
        commit_sha=None,
        backend=backend.name,
        model=result.model,
        prompt_version=prompt.PROMPT_VERSION,
        params={
            "model_id": backend.model,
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
    """A candidate for each change in `todo` (as `pending` returns them)."""
    for ref in todo:
        try:
            yield Generated(ref, _candidate(backend, settings, ref))
        except BackendError as err:
            yield Generated(ref, None, str(err))
