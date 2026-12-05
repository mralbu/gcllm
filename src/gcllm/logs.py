"""Read the turn log: listings and summary statistics."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import median

from .store import Turn

DECIDED = ("accepted", "edited", "regenerated", "declined")
COMMITTED = ("accepted", "edited", "human")


@dataclass(frozen=True)
class Stats:
    turns: int
    by_source: dict[str, int]
    by_outcome: dict[str, int]
    acceptance_rate: float | None  # accepted unchanged, among generated messages you decided on
    edit_rate: float | None
    median_latency_ms: int | None
    truncated: int
    labelled: int


def find(turns: Iterable[Turn], prefix: str) -> Turn:
    """The turn whose id starts with `prefix`."""
    matches = [t for t in turns if t.turn_id.startswith(prefix)]
    if not matches:
        raise LookupError(f"no turn with an id starting with {prefix!r}")
    if len(matches) > 1:
        raise LookupError(f"{len(matches)} turns have an id starting with {prefix!r}")
    return matches[0]


def select(
    turns: Iterable[Turn], source: str | None = None, outcome: str | None = None
) -> list[Turn]:
    """The matching turns, oldest first."""
    chosen = [
        t
        for t in turns
        if (source is None or t.source == source) and (outcome is None or t.outcome == outcome)
    ]
    return sorted(chosen, key=lambda t: t.timestamp)


def sessions(turns: Iterable[Turn]) -> list[list[Turn]]:
    """Turns grouped by change, each group in the order its messages were proposed."""
    groups: dict[str, list[Turn]] = {}
    for turn in turns:
        groups.setdefault(turn.session_id, []).append(turn)
    return [sorted(group, key=lambda t: t.seq) for group in groups.values()]


def reference(session: list[Turn]) -> Turn | None:
    """The turn whose message was committed, if the change was committed."""
    for turn in reversed(session):
        if turn.outcome in COMMITTED and (turn.final_message or turn.message).strip():
            return turn
    return None


def full_prompt(turn: Turn) -> str:
    """The turn's prompt with the most complete description of its change."""
    return turn.full_prompt or turn.prompt


def committed_message(turn: Turn) -> tuple[str, str]:
    """The label target and the text of the message that was committed."""
    if turn.final_message and turn.final_message != turn.message:
        return "final_message", turn.final_message
    return "message", turn.message


def line(turn: Turn) -> str:
    """One line of a listing."""
    subject = turn.message.splitlines()[0] if turn.message else ""
    when, repo = turn.timestamp[:10], turn.repo_name
    return f"{turn.turn_id[:8]}  {when}  {repo:<16.16}  {turn.outcome:<11}  {subject}"


def stats(turns: Iterable[Turn], labelled_ids: set[str]) -> Stats:
    turns = list(turns)
    outcomes = Counter(t.outcome for t in turns)
    decided = sum(outcomes[o] for o in DECIDED)
    latencies = [t.latency_ms for t in turns if t.latency_ms is not None]
    return Stats(
        turns=len(turns),
        by_source=dict(Counter(t.source for t in turns)),
        by_outcome=dict(outcomes),
        acceptance_rate=outcomes["accepted"] / decided if decided else None,
        edit_rate=outcomes["edited"] / decided if decided else None,
        median_latency_ms=int(median(latencies)) if latencies else None,
        truncated=sum(t.truncated for t in turns),
        labelled=sum(t.turn_id in labelled_ids for t in turns),
    )
