"""Import commits that already exist as turns, so a dataset does not start empty."""

from dataclasses import dataclass, replace
from pathlib import Path

from . import gitops, prompt
from .config import Config
from .store import Store, Turn, new_id


@dataclass(frozen=True)
class ImportReport:
    imported: int = 0
    already_known: int = 0
    too_large: int = 0
    empty: int = 0


@dataclass(frozen=True)
class ImportOptions:
    author: str | None = None  # None: every author
    limit: int = 200
    since: str | None = None


def _turn(repo: Path, entry: gitops.HistoryEntry, change: gitops.Change, config: Config) -> Turn:
    # Only the description of the change is kept: no model wrote this message.
    built = prompt.build(change, prompt.Limits(config.server.n_ctx), [])
    return Turn(
        turn_id=new_id(),
        session_id=new_id(),
        seq=0,
        timestamp=entry.timestamp,
        source="history",
        repo_name=repo.name,
        repo_id=change.repo_id,
        base=change.base,
        files=[f.path for f in change.files],
        lines_added=change.lines_added,
        lines_removed=change.lines_removed,
        prompt=built.user,
        truncated=built.truncated,
        message=entry.message,
        outcome="human",
        final_message=entry.message,
        commit_sha=entry.sha,
    )


def import_history(
    repo: Path, store: Store, config: Config, options: ImportOptions
) -> ImportReport:
    """Record the repository's commits as turns whose message a person wrote."""
    known = {(t.repo_id, t.commit_sha) for t in store.turns() if t.source == "history"}
    counts = {"imported": 0, "already_known": 0, "too_large": 0, "empty": 0}
    repo_id = gitops.repo_id(repo)
    entries = gitops.history(repo, options.author, options.limit, options.since)
    for entry in reversed(entries):  # oldest first, so the log stays chronological
        if (repo_id, entry.sha) in known:
            counts["already_known"] += 1
            continue
        change = gitops.commit_change(repo, entry.sha)
        if not change.files:
            counts["empty"] += 1
            continue
        turn = _turn(repo, entry, change, config)
        name = store.save_snapshot(repo, change, turn.session_id, config.log.snapshot_max_bytes)
        if name is None:
            counts["too_large"] += 1
            continue
        store.append_turn(replace(turn, snapshot=name))
        counts["imported"] += 1
    return ImportReport(**counts)
