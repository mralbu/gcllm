"""Export logged changes as a Harbor dataset: one task per change.

A task rebuilds a small repository holding only the files the change touched, with the change
staged, and asks an agent to commit it. Its verifier checks that exactly the staged change was
committed, then grades the commit message with Rewardkit: deterministic checks, and the rubric
`gcllm evals label` uses for candidates, with the message that was really committed as the
reference. See https://docs.harborframework.com/tasks/overview.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any

import tomli_w

from . import dataset, gitops, scrub
from .dataset import Item, Labels, Report
from .judge import Rubric, change_text
from .logs import committed_message, full_prompt
from .store import Store, Turn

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
class Options(dataset.Selection):
    org: str = "gcllm"
    judge: bool = True  # False: tasks are graded by the deterministic checks alone


def template(name: str) -> str:
    return files("gcllm").joinpath("harbor_task", name).read_text(encoding="utf-8")


def task_name(turn: Turn) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", turn.repo_name.lower()).strip("-") or "repo"
    return f"{slug}-{turn.session_id[:8]}"


def _unsafe(snapshot: dict[str, bytes], allow_secrets: bool) -> str | None:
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
    # The log's own texts were checked when the change was selected: these are the whole files.
    if not allow_secrets and any(
        scrub.find_secrets(d.decode("latin-1")) for d in snapshot.values()
    ):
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


def _score(labels: Labels, turn: Turn, target: str) -> float | None:
    label = labels.get((turn.turn_id, target))
    return None if label is None else label["score"]


def _candidates(session: list[Turn], labels: Labels) -> list[dict[str, Any]]:
    found = []
    for turn in session:
        entry = {"message": turn.message, "outcome": turn.outcome, "model": turn.model}
        entry["score"] = _score(labels, turn, "message")
        found.append({key: value for key, value in entry.items() if value is not None})
    return found


def task_config(item: Item, options: Options, labels: Labels) -> dict[str, Any]:
    """The contents of task.toml."""
    session, ref = item.session, item.reference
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
        "reference_score": _score(labels, ref, target),
    }
    if ref.source == "gcllm" or len(session) > 1:  # not for a lone hand-written message
        metadata["candidates"] = _candidates(session, labels)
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
    item: Item, snapshot: dict[str, bytes], rubric: Rubric, options: Options, labels: Labels
) -> dict[str, bytes]:
    """Every file of a task except the expected hashes, by path relative to the task."""
    ref = item.reference
    manifest = json.loads(snapshot["manifest.json"])
    _, message = committed_message(ref)
    made: dict[str, bytes] = {
        "task.toml": tomli_w.dumps(task_config(item, options, labels)).encode(),
        "instruction.md": template("instruction.md").encode(),
        "environment/Dockerfile": template("Dockerfile").encode(),
        "environment/fixture/setup.sh": setup_script(manifest).encode(),
        "environment/fixture/staged.patch": snapshot["staged.patch"],
        "tests/test.sh": template("test.sh").encode(),
        "tests/checks.py": template("checks.py").encode(),
        "tests/change.diff": (change_text(full_prompt(ref)) + "\n").encode(),
        "solution/solve.sh": template("solve.sh").encode(),
        "solution/message.txt": (message.strip() + "\n").encode(),
    }
    if options.judge:
        made["tests/judge.toml"] = rubric.text.encode()
        made["tests/reward.toml"] = template("reward.toml").encode()
        if rubric.reference:  # where the built-in candidate rubric tells Rewardkit to look
            made["tests/reference.txt"] = (message.strip() + "\n").encode()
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


def _export_item(
    store: Store, out: Path, rubric: Rubric, options: Options, labels: Labels, item: Item
) -> tuple[str | None, str | None]:
    """Export one change: the task's name, or the reason the change was left out."""
    snapshot = _load(store, item.reference)
    if snapshot is None:
        return None, "no snapshot"
    reason = _unsafe(snapshot, options.allow_secrets)
    if reason:
        return None, reason
    task = task_files(item, snapshot, rubric, options, labels)
    name = task_name(item.reference)
    if not _export_one(out / name, task):
        return None, "could not be rebuilt"
    return name, None


def export(store: Store, out: Path, rubric: Rubric, options: Options) -> Report:
    """Write one task directory per committed change under `out` (an implicit dataset)."""
    labels = dataset.latest_labels(store.labels())
    chosen, skipped = dataset.select(store.turns(), labels, options)
    report = Report(skipped=skipped)
    for item in chosen:
        name, reason = _export_item(store, out, rubric, options, labels, item)
        if name:
            report.exported.append(name)
        if reason:
            report.skipped[reason] += 1
    return report
