"""The local record of every turn: append-only JSONL files plus one snapshot per change.

A *turn* is one candidate message for one change. Turns that describe the same change (a
message, then its regenerations) share a `session_id` and a snapshot. Labels are kept in a
separate file so that judging again never rewrites a turn.
"""

import io
import json
import tarfile
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import paths
from .gitops import Change, file_mode, pre_image

SCHEMA = 1


@dataclass(frozen=True)
class Turn:
    turn_id: str
    session_id: str
    seq: int  # position of this candidate within its session, from 0
    timestamp: str
    source: str  # "gcllm": proposed while committing; "history": imported commit; "eval"
    repo_name: str
    repo_id: str
    base: str
    files: list[str]
    lines_added: int
    lines_removed: int
    prompt: str  # the user prompt as the model saw it (file list and compacted diff)
    truncated: bool
    message: str  # the candidate: what the model wrote, or the human's message for history
    # accepted, edited, regenerated, declined, dry_run or error; "human" for an imported
    # commit; "eval" for a candidate generated afterwards.
    outcome: str
    final_message: str | None = None  # what was committed, when something was
    commit_sha: str | None = None
    snapshot: str | None = None  # file name under snapshots/, when one was saved
    backend: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    latency_ms: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw_response: str | None = None
    # The prompt with as much of the diff as the context window holds, when a time limit made
    # `prompt` show less: what the judge reads, and what evals start from.
    full_prompt: str | None = None
    schema: int = SCHEMA


def new_id() -> str:
    return uuid.uuid4().hex


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Store:
    """Reads and writes the files under the data directory."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or paths.data_dir()

    @property
    def turns_file(self) -> Path:
        return self.root / "turns.jsonl"

    @property
    def labels_file(self) -> Path:
        return self.root / "labels.jsonl"

    @property
    def snapshots_dir(self) -> Path:
        return self.root / "snapshots"

    def _append(self, path: Path, record: dict[str, Any]) -> None:
        paths.private_dir(self.root)
        new = not path.exists()
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        if new:
            path.chmod(0o600)

    @staticmethod
    def _read(path: Path) -> Iterator[dict[str, Any]]:
        if not path.exists():
            return
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                if line.strip():
                    yield json.loads(line)

    def append_turn(self, turn: Turn) -> None:
        self._append(self.turns_file, asdict(turn))

    def turns(self) -> Iterator[Turn]:
        known = Turn.__dataclass_fields__
        for record in self._read(self.turns_file):
            yield Turn(**{k: v for k, v in record.items() if k in known})

    def append_label(self, label: dict[str, Any]) -> None:
        self._append(self.labels_file, label)

    def labels(self) -> Iterator[dict[str, Any]]:
        yield from self._read(self.labels_file)

    def save_snapshot(self, repo: Path, change: Change, session_id: str, limit: int) -> str | None:
        """Save what is needed to rebuild the change: pre-images of touched files and the patch.

        Returns the snapshot's file name, or None when it would exceed `limit` bytes.
        """
        members: dict[str, bytes] = {"staged.patch": change.patch.encode("latin-1")}
        manifest: dict[str, Any] = {"base": change.base, "repo_id": change.repo_id, "files": []}
        for item in change.files:
            source = item.old_path or item.path
            mode = None if item.status == "A" else file_mode(repo, change.base, source)
            content = None if mode is None else pre_image(repo, change.base, source)
            if content is not None:
                members[f"pre/{source}"] = content
            manifest["files"].append(
                {"path": item.path, "status": item.status, "old_path": item.old_path, "mode": mode}
            )
        members["manifest.json"] = json.dumps(manifest, indent=2).encode()
        if sum(len(data) for data in members.values()) > limit:
            return None
        name = f"{session_id}.tar.gz"
        paths.private_dir(self.root)
        paths.private_dir(self.snapshots_dir)
        target = self.snapshots_dir / name
        with tarfile.open(target, "w:gz") as archive:
            for member, data in members.items():
                info = tarfile.TarInfo(member)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        target.chmod(0o600)
        return name

    def load_snapshot(self, name: str) -> dict[str, bytes]:
        """The files of a snapshot, by member name."""
        members: dict[str, bytes] = {}
        with tarfile.open(self.snapshots_dir / name, "r:gz") as archive:
            for info in archive:
                handle = archive.extractfile(info)
                if handle is not None:
                    members[info.name] = handle.read()
        return members
