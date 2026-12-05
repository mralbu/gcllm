"""The commit flow: generate a message for the staged change, ask, commit, record."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from . import gitops, prompt
from .backends import Backend, BackendError, Request, Result
from .config import Config
from .gitops import Change
from .store import Store, Turn, new_id, now

MAX_ATTEMPTS = 3  # tries per candidate when the model returns no usable message


@dataclass(frozen=True)
class Candidate:
    message: str
    reasoning: str
    result: Result
    truncated: bool
    prompt: str  # the user prompt the model saw
    full_prompt: str | None  # with the whole diff, when a time limit cut the one above
    prompt_version: str
    seed: int
    max_tokens: int


@dataclass(frozen=True)
class Decision:
    action: str  # "accept", "edit", "regenerate" or "decline"
    message: str | None = None  # the edited message, for "edit"


@dataclass(frozen=True)
class Options:
    reasoning: bool = False
    dry_run: bool = False


@dataclass(frozen=True)
class Outcome:
    outcome: str  # the outcome recorded for the last candidate
    message: str | None  # the message that was committed, if any
    commit_sha: str | None


Ask = Callable[[Candidate], Decision]


def generate(
    backend: Backend,
    change: Change,
    config: Config,
    options: Options,
    subjects: list[str],
    seed: int,
) -> Candidate:
    """One candidate message. Retries when the model returns nothing usable."""
    gen = config.generation
    max_tokens = gen.reasoning_max_tokens if options.reasoning else gen.max_tokens
    n_ctx = config.server.n_ctx
    # Thinking takes many times longer than reading, so the time limit only applies without it.
    budget = None if options.reasoning else backend.prompt_budget(gen.max_seconds)
    for attempt in range(MAX_ATTEMPTS):
        limits = prompt.Limits.within(n_ctx, budget)
        built = prompt.build(change, limits, subjects, options.reasoning, gen.prompt_name)
        request = Request(
            system=built.system,
            user=built.user,
            max_tokens=max_tokens,
            temperature=gen.temperature,
            top_k=gen.top_k,
            top_p=gen.top_p,
            seed=seed + attempt,
        )
        try:
            result = backend.generate(request)
        except BackendError as err:
            if err.code != "context" or attempt == MAX_ATTEMPTS - 1:
                raise
            n_ctx //= 2  # the size estimate was too generous for this diff: show less of it
            continue
        reply = prompt.parse(result.text)
        if reply.message:
            full = prompt.build(change, prompt.Limits(n_ctx), subjects, options.reasoning).user
            return Candidate(
                message=reply.message,
                reasoning=reply.reasoning,
                result=result,
                truncated=built.truncated,
                prompt=built.user,
                full_prompt=None if full == built.user else full,
                prompt_version=built.version,
                seed=seed + attempt,
                max_tokens=max_tokens,
            )
    raise BackendError("the model returned no commit message")


def _turn(
    change: Change, candidate: Candidate, backend: Backend, config: Config, session: str, seq: int
) -> Turn:
    gen = config.generation
    return Turn(
        turn_id=new_id(),
        session_id=session,
        seq=seq,
        timestamp=now(),
        source="gcllm",
        repo_name=change.repo_name,
        repo_id=change.repo_id,
        base=change.base,
        files=[f.path for f in change.files],
        lines_added=change.lines_added,
        lines_removed=change.lines_removed,
        prompt=candidate.prompt,
        truncated=candidate.truncated,
        message=candidate.message,
        outcome="error",
        backend=backend.name,
        model=candidate.result.model,
        prompt_version=candidate.prompt_version,
        params={
            "n_ctx": config.server.n_ctx,
            "max_seconds": gen.max_seconds,
            "max_tokens": candidate.max_tokens,
            "temperature": gen.temperature,
            "top_k": gen.top_k,
            "top_p": gen.top_p,
            "seed": candidate.seed,
        },
        latency_ms=candidate.result.latency_ms,
        prompt_tokens=candidate.result.prompt_tokens,
        completion_tokens=candidate.result.completion_tokens,
        raw_response=candidate.result.text,
        full_prompt=candidate.full_prompt,
    )


def _resolve(repo: Path, turn: Turn, decision: Decision, dry_run: bool) -> Turn:
    """Apply the user's decision to a turn, committing when it calls for it."""
    if decision.action == "regenerate":
        return replace(turn, outcome="regenerated")
    if decision.action == "decline":
        return replace(turn, outcome="declined")
    edited = decision.action == "edit" and decision.message not in (None, turn.message)
    final = decision.message if edited and decision.message else turn.message
    if dry_run:
        return replace(turn, outcome="dry_run", final_message=final)
    sha = gitops.commit(repo, final)
    outcome = "edited" if edited else "accepted"
    return replace(turn, outcome=outcome, final_message=final, commit_sha=sha)


def run(
    repo: Path,
    backend: Backend,
    config: Config,
    ask: Ask,
    options: Options | None = None,
    store: Store | None = None,
) -> Outcome:
    """Generate, ask and commit until the user accepts or declines. Every candidate is logged."""
    options = options or Options()
    change = gitops.staged(repo)
    subjects = gitops.recent_subjects(repo, config.generation.style_examples)
    session = new_id()
    snapshot = None
    if store and config.log.snapshots:
        snapshot = store.save_snapshot(repo, change, session, config.log.snapshot_max_bytes)
    seq = 0
    while True:
        candidate = generate(backend, change, config, options, subjects, seed=seq * MAX_ATTEMPTS)
        turn = _turn(change, candidate, backend, config, session, seq)
        turn = replace(turn, snapshot=snapshot)
        try:
            turn = _resolve(repo, turn, ask(candidate), options.dry_run)
        finally:
            if store:
                store.append_turn(turn)
        if turn.outcome != "regenerated":
            return Outcome(turn.outcome, turn.final_message, turn.commit_sha)
        seq += 1
