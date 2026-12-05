"""Read the turn log: listings and summary statistics."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import median

from .store import Turn

DECIDED = ("accepted", "edited", "regenerated", "declined")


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
