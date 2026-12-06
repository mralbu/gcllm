"""Plan, validate, and execute file-level commit splits."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import evals, git, runner

SPLIT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "commits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "Single-line Conventional Commit message (<= 72 chars)",
                    },
                    "files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Exact file paths belonging to this commit",
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Short reason these files belong together",
                    },
                },
                "required": ["message", "files", "rationale"],
            },
        }
    },
    "required": ["commits"],
}
SPLIT_SCHEMA_STR = json.dumps(SPLIT_JSON_SCHEMA)
MIN_FILE_DIFF_CHARS = 300


class SplitError(Exception):
    """The model returned an invalid or incomplete commit split plan."""


@dataclass(frozen=True)
class PlannedCommit:
    message: str
    files: tuple[str, ...]
    rationale: str


@dataclass(frozen=True)
class SplitPlan:
    commits: tuple[PlannedCommit, ...]
    latency_ms: int
    warnings: tuple[str, ...] = ()


def format_split_input(
    changes: Sequence[git.FileChange],
    *,
    max_chars: int = git.MAX_DIFF_CHARS,
) -> str:
    """Format changed files and per-file diffs so every file is visible within `max_chars`."""
    header_lines = [f"Changed files ({len(changes)}):"]
    for change in changes:
        suffix = f" (renamed from {change.old_path})" if change.old_path else ""
        header_lines.append(f"- [{change.status}] {change.path}{suffix}")
    header = "\n".join(header_lines)
    if not changes:
        return header

    remaining = max(0, max_chars - len(header))
    per_file_cap = max(MIN_FILE_DIFF_CHARS, remaining // len(changes))
    sections = [header]
    for change in changes:
        diff_text = change.diff.strip()
        if len(diff_text) > per_file_cap:
            diff_text = f"{diff_text[:per_file_cap]}\n... (truncated)"
        sections.append(f"=== {change.path} ({change.status}) ===\n{diff_text}")
    return "\n\n".join(sections)


def _parse_commit_item(raw_item: Any, index: int) -> PlannedCommit:
    if not isinstance(raw_item, dict):
        raise SplitError(f"commit #{index} must be an object")
    raw_msg = raw_item.get("message")
    if not isinstance(raw_msg, str):
        raise SplitError(f"commit #{index} is missing a string `message`")
    message = runner.clean_draft(raw_msg)
    if not message:
        raise SplitError(f"commit #{index} has an empty `message`")
    raw_files = raw_item.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise SplitError(f"commit #{index} must list at least one file")
    files: list[str] = []
    for path in raw_files:
        if not isinstance(path, str) or not path.strip():
            raise SplitError(f"commit #{index} contains a non-string or empty file path")
        files.append(path.strip())
    raw_rationale = raw_item.get("rationale", "")
    rationale = raw_rationale.strip() if isinstance(raw_rationale, str) else ""
    return PlannedCommit(message=message, files=tuple(files), rationale=rationale)


def _check_partition(
    commits: Sequence[PlannedCommit],
    available_files: Sequence[str],
) -> None:
    available = set(available_files)
    seen: set[str] = set()
    for commit in commits:
        for path in commit.files:
            if path not in available:
                raise SplitError(f"plan references unknown file: {path}")
            if path in seen:
                raise SplitError(f"file assigned to multiple commits: {path}")
            seen.add(path)
    missing = [path for path in available_files if path not in seen]
    if missing:
        raise SplitError(f"plan omitted changed file(s): {', '.join(missing)}")


def validate_plan(
    raw: dict[str, Any],
    available_files: Sequence[str],
) -> tuple[tuple[PlannedCommit, ...], tuple[str, ...]]:
    """Validate a raw JSON split plan against `available_files` and check message formatting."""
    raw_commits = raw.get("commits")
    if not isinstance(raw_commits, list) or not raw_commits:
        raise SplitError("split plan must contain a non-empty `commits` list")
    commits = tuple(_parse_commit_item(item, i) for i, item in enumerate(raw_commits, start=1))
    _check_partition(commits, available_files)

    warnings: list[str] = []
    for idx, item in enumerate(commits, start=1):
        rule = evals.check_format(item.message)
        if not rule.passed:
            joined = ", ".join(rule.failures)
            warnings.append(f"commit #{idx} message failed format check ({joined}): {item.message}")
    return commits, tuple(warnings)


def plan_split(
    changes: Sequence[git.FileChange],
    model: str,
    prompt: runner.PromptSpec,
) -> SplitPlan:
    """Ask `model` to group `changes` into atomic commits and validate the returned plan."""
    prompt_input = format_split_input(changes)
    raw, latency_ms = runner.generate_json(prompt_input, model, prompt, SPLIT_SCHEMA_STR)
    commits, warnings = validate_plan(raw, [c.path for c in changes])
    return SplitPlan(commits=commits, latency_ms=latency_ms, warnings=warnings)


def _stage_paths_for(files: Sequence[str], rename_sources: dict[str, str]) -> list[str]:
    paths: list[str] = []
    for path in files:
        old_path = rename_sources.get(path)
        if old_path is not None:
            paths.append(old_path)
        paths.append(path)
    return paths


def execute_plan(
    repo: Path,
    plan: SplitPlan,
    changes: Sequence[git.FileChange],
    *,
    on_commit: Callable[[git.CommitOutcome], None] | None = None,
) -> list[git.CommitOutcome]:
    """Reset the index and create each commit in `plan` sequentially."""
    rename_sources = {c.path: c.old_path for c in changes if c.old_path and "R" in c.status}
    git.unstage_all(repo)
    outcomes: list[git.CommitOutcome] = []
    total = len(plan.commits)
    for idx, item in enumerate(plan.commits, start=1):
        git.stage_files(repo, _stage_paths_for(item.files, rename_sources))
        outcome = git.commit(repo, item.message, edit=False)
        if not outcome.committed:
            prefix = f" ({len(outcomes)} already created)" if outcomes else ""
            raise git.GitError(f"commit {idx}/{total} failed{prefix}: {item.message}")
        outcomes.append(outcome)
        if on_commit is not None:
            on_commit(outcome)
    return outcomes
