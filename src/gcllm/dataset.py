"""Choose the committed changes worth exporting, and write them as JSON lines.

One record per committed change: the change, the message that was committed, and every other
message proposed for it (rejected proposals, edited drafts, eval candidates), each with its
latest judge label. It is plain data for any tool; `harbor.py` exports the same selection as
runnable benchmark tasks.
"""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import scrub
from .judge import change_text
from .logs import committed_message, full_prompt, reference, sessions
from .store import Turn

Labels = dict[tuple[str, str], dict[str, Any]]  # by (turn id, target)


@dataclass(frozen=True)
class Selection:
    repos: tuple[str, ...] = ()  # only these repositories (by name); empty: all
    exclude_repos: tuple[str, ...] = ()
    source: str | None = None
    min_score: float | None = None  # only changes whose committed message scored at least this
    allow_secrets: bool = False


@dataclass(frozen=True)
class Item:
    """One committed change: its turns, and the one whose message was committed."""

    session: list[Turn]
    reference: Turn


@dataclass
class Report:
    exported: list[str] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)


def latest_labels(labels: Iterable[dict[str, Any]]) -> Labels:
    """The most recent label of each message."""
    return {(label["turn_id"], label["target"]): label for label in labels}


def _excluded(ref: Turn, selection: Selection, label: dict[str, Any] | None) -> str | None:
    """Why the selection leaves this change out, or None."""
    if selection.source and ref.source != selection.source:
        return "other source"
    if selection.repos and ref.repo_name not in selection.repos:
        return "other repository"
    if ref.repo_name in selection.exclude_repos:
        return "excluded repository"
    if selection.min_score is not None and label is None:
        return "not judged yet"
    if selection.min_score is not None and label is not None:
        return "score below the minimum" if label["score"] < selection.min_score else None
    return None


def has_secret(session: list[Turn]) -> bool:
    """Whether a change's paths, diff or messages look like they hold a credential."""
    texts = [text for turn in session for text in (turn.message, turn.final_message) if text]
    texts += [full_prompt(turn) for turn in session]
    paths = [path for turn in session for path in turn.files]
    return bool(scrub.sensitive_paths(paths)) or any(scrub.find_secrets(text) for text in texts)


def select(
    turns: Iterable[Turn], labels: Labels, selection: Selection
) -> tuple[list[Item], Counter[str]]:
    """The committed changes the selection keeps, oldest first, and why the others were left out."""
    chosen: list[Item] = []
    skipped: Counter[str] = Counter()
    for session in sessions(turns):
        ref = reference(session)
        if ref is None:
            skipped["not committed"] += 1
            continue
        reason = _excluded(ref, selection, labels.get((ref.turn_id, committed_message(ref)[0])))
        if reason is None and not selection.allow_secrets and has_secret(session):
            reason = "may hold a secret"
        if reason:
            skipped[reason] += 1
        else:
            chosen.append(Item(session, ref))
    return sorted(chosen, key=lambda item: item.reference.timestamp), skipped


def _label(labels: Labels, turn: Turn, target: str) -> dict[str, Any] | None:
    label = labels.get((turn.turn_id, target))
    if label is None:
        return None
    criteria = {name: entry["score"] for name, entry in label.get("criteria", {}).items()}
    return {
        "score": label["score"],
        "rubric": label.get("rubric"),
        "judge": label.get("judge_model"),
        "criteria": criteria,
    }


def _candidate(turn: Turn, labels: Labels) -> dict[str, Any]:
    return {
        "message": turn.message,
        "outcome": turn.outcome,
        "model": turn.model,
        "prompt": turn.prompt_version,
        "max_seconds": turn.params.get("max_seconds"),
        "seconds": None if turn.latency_ms is None else turn.latency_ms / 1000,
        "label": _label(labels, turn, "message"),
    }


def record(item: Item, labels: Labels) -> dict[str, Any]:
    """One change as a JSON-ready record."""
    ref = item.reference
    target, message = committed_message(ref)
    others = [t for t in item.session if (t.turn_id, "message") != (ref.turn_id, target)]
    return {
        "id": ref.session_id,
        "repo": ref.repo_name,
        "repo_id": ref.repo_id,
        "base": ref.base,
        "commit": ref.commit_sha,
        "committed_at": ref.timestamp,
        "source": ref.source,
        "files": ref.files,
        "lines_added": ref.lines_added,
        "lines_removed": ref.lines_removed,
        "change": change_text(full_prompt(ref)),
        "truncated": ref.truncated and ref.full_prompt is None,
        "message": message,
        "outcome": ref.outcome,
        "label": _label(labels, ref, target),
        "candidates": [_candidate(turn, labels) for turn in others],
    }


def export_jsonl(
    turns: Iterable[Turn], labels: Iterable[dict[str, Any]], out: Path, selection: Selection
) -> Report:
    """Write one JSON line per selected change to `out`."""
    latest = latest_labels(labels)
    chosen, skipped = select(turns, latest, selection)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as lines:
        for item in chosen:
            lines.write(json.dumps(record(item, latest), ensure_ascii=False) + "\n")
    return Report([item.reference.session_id for item in chosen], skipped)
