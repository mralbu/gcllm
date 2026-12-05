"""Export logged changes as a Harbor dataset: one task per change.

A task rebuilds a small repository holding only the files the change touched, with the change
staged, and asks an agent to commit it. Its verifier checks that exactly the staged change was
committed, then grades the commit message with Rewardkit: deterministic checks, and the same
rubric `gcllm judge` uses. See https://docs.harborframework.com/tasks/overview.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any

import tomli_w

from . import gitops, scrub
from .judge import Rubric, change_text
from .store import Store, Turn

COMMITTED = ("accepted", "edited", "human")
LINK_MODES = ("120000", "160000")  # symbolic links and submodules cannot be rebuilt from files
LINK_IN_PATCH = re.compile(
    r"(?m)^(?:new file mode |deleted file mode |old mode |new mode "
    r"|index [0-9a-f]+\.\.[0-9a-f]+ )(?:120000|160000)$"
)
EXECUTABLE = "100755"
SCRIPTS = ("environment/fixture/setup.sh", "tests/test.sh", "solution/solve.sh")


class BuildError(Exception):
    """A task's repository could not be rebuilt from its snapshot."""


@dataclass(frozen=True)
class Options:
    org: str = "gcllm"
    repos: tuple[str, ...] = ()  # only these repositories (by name); empty: all
    exclude_repos: tuple[str, ...] = ()
    source: str | None = None
    min_score: float | None = None  # only changes whose committed message scored at least this
    allow_secrets: bool = False
    judge: bool = True  # False: tasks are graded by the deterministic checks alone


@dataclass
class Report:
    exported: list[str] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)


def template(name: str) -> str:
    return files("gcllm").joinpath("harbor_task", name).read_text(encoding="utf-8")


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


def committed_message(turn: Turn) -> tuple[str, str]:
    """The label target and the text of the message that was committed."""
    if turn.final_message and turn.final_message != turn.message:
        return "final_message", turn.final_message
    return "message", turn.message


def latest_scores(labels: Iterable[dict[str, Any]]) -> dict[tuple[str, str], float]:
    """The most recent judge score of each (turn, target)."""
    return {(label["turn_id"], label["target"]): label["score"] for label in labels}


def task_name(turn: Turn) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", turn.repo_name.lower()).strip("-") or "repo"
    return f"{slug}-{turn.session_id[:8]}"


def _filtered(ref: Turn, options: Options, score: float | None) -> str | None:
    """Why the options leave this change out, or None."""
    if options.source and ref.source != options.source:
        return "other source"
    if options.repos and ref.repo_name not in options.repos:
        return "other repository"
    if ref.repo_name in options.exclude_repos:
        return "excluded repository"
    if options.min_score is not None and score is None:
        return "not judged yet"
    if options.min_score is not None and score is not None and score < options.min_score:
        return "score below the minimum"
    return None


def _unsafe(snapshot: dict[str, bytes], session: list[Turn], allow_secrets: bool) -> str | None:
    """Why this snapshot cannot become a task, or None."""
    manifest = json.loads(snapshot["manifest.json"])
    patch = snapshot["staged.patch"].decode("latin-1")
    modes = {item.get("mode") for item in manifest["files"]}
    if modes & set(LINK_MODES) or LINK_IN_PATCH.search(patch):
        return "has a symbolic link or submodule"
    for name in snapshot:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or ".git" in path.parts:
            return "has an unsafe path"
    if allow_secrets:
        return None
    paths = [item["path"] for item in manifest["files"]]
    texts = [data.decode("latin-1") for data in snapshot.values()]
    texts += [text for turn in session for text in (turn.message, turn.final_message) if text]
    if scrub.sensitive_paths(paths) or any(scrub.find_secrets(text) for text in texts):
        return "may hold a secret"
    return None


def setup_script(manifest: dict[str, Any]) -> str:
    """The script that rebuilds the repository, restoring the executable bits git recorded."""
    lines = [
        f"git update-index --chmod=+x -- {shlex.quote(item['old_path'] or item['path'])}"
        for item in manifest["files"]
        if item.get("mode") == EXECUTABLE
    ]
    return template("setup.sh").replace("@EXECUTABLES@", "\n".join(lines))


def _candidates(session: list[Turn], scores: dict[tuple[str, str], float]) -> list[dict[str, Any]]:
    found = []
    for turn in session:
        entry = {"message": turn.message, "outcome": turn.outcome, "model": turn.model}
        entry["score"] = scores.get((turn.turn_id, "message"))
        found.append({key: value for key, value in entry.items() if value is not None})
    return found


def task_config(
    session: list[Turn], ref: Turn, options: Options, scores: dict[tuple[str, str], float]
) -> dict[str, Any]:
    """The contents of task.toml."""
    target, _ = committed_message(ref)
    metadata: dict[str, Any] = {
        "category": "commit-message",
        "source": ref.source,
        "outcome": ref.outcome,
        "repo": ref.repo_name,
        "repo_id": ref.repo_id,
        "session_id": ref.session_id,
        "committed_at": ref.timestamp,
        "files": len(ref.files),
        "lines_added": ref.lines_added,
        "lines_removed": ref.lines_removed,
        "diff_truncated": ref.truncated,
        "reference_score": scores.get((ref.turn_id, target)),
    }
    if ref.source == "gcllm" or len(session) > 1:  # not for a lone hand-written message
        metadata["candidates"] = _candidates(session, scores)
    verifier: dict[str, Any] = {"environment_mode": "shared", "timeout_sec": 600.0}
    if options.judge:
        # The judge is reached through LiteLLM's OpenAI client; the defaults point at a local
        # server on the Docker host (Ollama's port), so no message leaves the machine.
        local = "http://host.docker.internal:11434/v1"
        verifier["env"] = {
            "REWARDKIT_JUDGE": "${GCLLM_JUDGE:-openai/qwen3:4b}",
            "OPENAI_API_BASE": f"${{GCLLM_JUDGE_BASE_URL:-{local}}}",
            "OPENAI_BASE_URL": f"${{GCLLM_JUDGE_BASE_URL:-{local}}}",
            "OPENAI_API_KEY": "${GCLLM_JUDGE_API_KEY:-local}",
        }
    return {
        "schema_version": "1.4",
        "task": {
            "name": f"{options.org}/{task_name(ref)}",
            "description": f"Write the commit message for a staged change in {ref.repo_name}.",
            "keywords": ["git", "commit-message"],
        },
        "metadata": {key: value for key, value in metadata.items() if value is not None},
        "verifier": verifier,
        "agent": {"timeout_sec": 600.0},
        "environment": {"build_timeout_sec": 600.0, "cpus": 1, "memory_mb": 2048},
    }


def task_files(
    session: list[Turn],
    ref: Turn,
    snapshot: dict[str, bytes],
    rubric: Rubric,
    options: Options,
    scores: dict[tuple[str, str], float],
) -> dict[str, bytes]:
    """Every file of a task except the expected hashes, by path relative to the task."""
    manifest = json.loads(snapshot["manifest.json"])
    _, message = committed_message(ref)
    made: dict[str, bytes] = {
        "task.toml": tomli_w.dumps(task_config(session, ref, options, scores)).encode(),
        "instruction.md": template("instruction.md").encode(),
        "environment/Dockerfile": template("Dockerfile").encode(),
        "environment/fixture/setup.sh": setup_script(manifest).encode(),
        "environment/fixture/staged.patch": snapshot["staged.patch"],
        "tests/test.sh": template("test.sh").encode(),
        "tests/checks.py": template("checks.py").encode(),
        "tests/change.diff": (change_text(ref.prompt) + "\n").encode(),
        "solution/solve.sh": template("solve.sh").encode(),
        "solution/message.txt": (message.strip() + "\n").encode(),
    }
    if options.judge:
        made["tests/judge.toml"] = rubric.text.encode()
        made["tests/reward.toml"] = template("reward.toml").encode()
    for name, data in snapshot.items():
        if name.startswith("pre/"):
            made[f"environment/fixture/{name}"] = data
    return made


def write_task(root: Path, task: dict[str, bytes]) -> None:
    """Write a task's files under `root`, replacing an earlier export of the same task."""
    if root.exists():
        shutil.rmtree(root)
    for name, data in task.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if name in SCRIPTS:
            path.chmod(0o755)


def build(fixture: Path, target: Path) -> tuple[str, str]:
    """Run a fixture's setup script into `target`: the base commit and the staged tree."""
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(target.parent),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    command = ["sh", str(fixture / "setup.sh"), str(target)]
    done = subprocess.run(command, env=env, capture_output=True, check=False)
    if done.returncode != 0:
        raise BuildError(done.stderr.decode("utf-8", "replace").strip())
    base = gitops.git(target, "rev-parse", "HEAD").strip()
    return base, gitops.git(target, "write-tree").strip()


def _export_one(root: Path, task: dict[str, bytes]) -> bool:
    """Write one task and the hashes its verifier expects; False if it cannot be rebuilt."""
    write_task(root, task)
    with tempfile.TemporaryDirectory() as scratch:
        try:
            base, tree = build(root / "environment" / "fixture", Path(scratch) / "app")
        except (BuildError, gitops.GitError):
            shutil.rmtree(root)
            return False
    (root / "tests" / "expected_base").write_text(base + "\n")
    (root / "tests" / "expected_tree").write_text(tree + "\n")
    return True


def _load(store: Store, ref: Turn) -> dict[str, bytes] | None:
    """The change's snapshot, or None when there is none (too large, turned off, or deleted)."""
    if ref.snapshot is None:
        return None
    try:
        return store.load_snapshot(ref.snapshot)
    except (OSError, tarfile.TarError):
        return None


def _export_session(
    store: Store,
    out: Path,
    rubric: Rubric,
    options: Options,
    scores: dict[tuple[str, str], float],
    session: list[Turn],
) -> tuple[str | None, str | None]:
    """Export one change: the task's name, or the reason the change was left out."""
    ref = reference(session)
    if ref is None:
        return None, "not committed"
    reason = _filtered(ref, options, scores.get((ref.turn_id, committed_message(ref)[0])))
    if reason:
        return None, reason
    snapshot = _load(store, ref)
    if snapshot is None:
        return None, "no snapshot"
    reason = _unsafe(snapshot, session, options.allow_secrets)
    if reason:
        return None, reason
    task = task_files(session, ref, snapshot, rubric, options, scores)
    if not _export_one(out / task_name(ref), task):
        return None, "could not be rebuilt"
    return task_name(ref), None


def export(store: Store, out: Path, rubric: Rubric, options: Options) -> Report:
    """Write one task directory per committed change under `out` (an implicit dataset)."""
    report = Report()
    scores = latest_scores(store.labels())
    for session in sessions(store.turns()):
        name, reason = _export_session(store, out, rubric, options, scores, session)
        if name:
            report.exported.append(name)
        if reason:
            report.skipped[reason] += 1
    return report
