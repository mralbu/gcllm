"""Deterministic checks, batch evaluation, LLM-as-a-judge, calibration, and reporting."""

import json
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from . import git, runner
from .db import CommitRow, Database, RunRow
from .runner import PromptSpec

ALLOWED_TYPES = ("feat", "fix", "docs", "style", "refactor", "perf", "test", "build", "ci", "chore")
CONVENTIONAL_RE = re.compile(rf"^({'|'.join(ALLOWED_TYPES)})(\([^()]+\))?!?: [^\s].*$")
MAX_SUBJECT_LEN = 72
JUDGE_SCHEMA = (
    "accurate bool: says nothing the diff does not contain and type matches the diff, "
    "main_change bool: captures the primary purpose consistent with the reference, "
    "specific bool: concrete enough to tell what changed, "
    "reason str: one-sentence explanation"
)


@dataclass(frozen=True)
class RuleResult:
    passed: bool
    score: float
    failures: tuple[str, ...]


@dataclass(frozen=True)
class Calibration:
    total: int
    agree: int
    tp: int
    tn: int
    fp: int
    fn: int

    @property
    def agreement(self) -> float:
        return self.agree / self.total if self.total else 0.0


@dataclass(frozen=True)
class ReportRow:
    model: str
    prompt: str
    runs: int
    rule_pass_rate: float | None
    human_pass_rate: float | None
    judge_score: float | None
    median_ms: int


class JsonlError(Exception):
    """A JSONL dataset file could not be parsed into commits."""


@dataclass(frozen=True)
class JsonlCommit:
    repo: str
    sha: str | None
    diff_stat: str
    diff: str
    message: str | None
    created_at: str | None


def _first_str(obj: dict[str, Any], keys: tuple[str, ...], *, where: str) -> str | None:
    for key in keys:
        if key in obj and obj[key] is not None:
            value = obj[key]
            if not isinstance(value, str):
                raise JsonlError(f"{where}: {key!r} must be a string")
            return value
    return None


def _clean_opt(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _parse_jsonl_line(raw_line: str, *, default_repo: str, where: str) -> JsonlCommit:
    try:
        obj = json.loads(raw_line)
    except json.JSONDecodeError as err:
        raise JsonlError(f"{where}: invalid JSON ({err.msg})") from err
    if not isinstance(obj, dict):
        raise JsonlError(f"{where}: expected a JSON object")
    diff = _first_str(obj, ("diff",), where=where)
    if not diff or not diff.strip():
        raise JsonlError(f"{where}: missing non-empty 'diff'")
    repo = _clean_opt(_first_str(obj, ("repo", "project"), where=where)) or default_repo
    sha = _clean_opt(_first_str(obj, ("sha", "hash"), where=where))
    message = _clean_opt(_first_str(obj, ("message", "human_message"), where=where))
    diff_stat = (_first_str(obj, ("diff_stat",), where=where) or "").strip()
    created_at = _clean_opt(_first_str(obj, ("created_at", "date"), where=where))
    return JsonlCommit(
        repo=repo,
        sha=sha,
        diff_stat=diff_stat,
        diff=diff[: git.MAX_DIFF_CHARS],
        message=message,
        created_at=created_at,
    )


def iter_jsonl_commits(path: Path, *, limit: int | None = None) -> Iterator[JsonlCommit]:
    """Yield commits from a JSONL dataset file, optionally capped at `limit`."""
    default_repo = path.stem or "jsonl"
    yielded = 0
    with path.open(encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            if limit is not None and yielded >= limit:
                break
            if not raw_line.strip():
                continue
            yield _parse_jsonl_line(raw_line, default_repo=default_repo, where=f"{path}:{lineno}")
            yielded += 1


def check_format(draft: str) -> RuleResult:
    """Run fast deterministic checks matching Conventional Commits rules."""
    text = draft.strip()
    failures: list[str] = []
    if not text:
        return RuleResult(passed=False, score=0.0, failures=("empty",))
    if "```" in text:
        failures.append("contains_code_fence")
    lines = text.splitlines()
    if len(lines) != 1:
        failures.append("multiple_lines")
    subject = lines[0]
    if len(subject) > MAX_SUBJECT_LEN:
        failures.append("too_long")
    if subject.endswith("."):
        failures.append("trailing_period")
    if not CONVENTIONAL_RE.match(subject):
        failures.append("not_conventional")
    total_checks = 5
    score = max(0.0, (total_checks - len(failures)) / total_checks)
    return RuleResult(passed=not failures, score=score, failures=tuple(failures))


def record_rule_grade(db: Database, run_id: int, draft: str) -> RuleResult:
    """Evaluate `draft` with deterministic rules and save the grade."""
    result = check_format(draft)
    db.upsert_grade(
        run_id=run_id,
        grader="rule",
        passed=result.passed,
        score=result.score,
        details={"failures": list(result.failures)},
    )
    return result


def evaluate_commit(
    db: Database,
    commit: CommitRow,
    model: str,
    prompt: PromptSpec,
) -> tuple[int, str, int, RuleResult]:
    """Generate a candidate for `commit`, log it as an eval run, and apply rule checks."""
    gen = runner.generate_commit(commit.prompt_input, model, prompt)
    run_id = db.insert_run(
        commit_id=commit.id,
        model=model,
        prompt_name=prompt.name,
        prompt_sha=prompt.sha,
        draft=gen.text,
        latency_ms=gen.latency_ms,
        outcome="eval",
    )
    rule = record_rule_grade(db, run_id, gen.text)
    return run_id, gen.text, gen.latency_ms, rule


def judge_input(run: RunRow) -> str:
    """Format a run's diff, reference message, and candidate draft for the judge."""
    return (
        f"Diff summary:\n{run.diff_stat}\n\n"
        f"Diff:\n{run.diff}\n\n"
        f"Reference message (written by author):\n{run.human_message}\n\n"
        f"Candidate message to grade:\n{run.draft}"
    )


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def score_judge_verdict(verdict: dict[str, Any]) -> tuple[bool, float]:
    """Compute `(passed, score)` from a judge JSON response."""
    accurate = _as_bool(verdict.get("accurate", False))
    main_change = _as_bool(verdict.get("main_change", False))
    specific = _as_bool(verdict.get("specific", False))
    # Weighted mean: accuracy and main_change weigh 2 each, specific weighs 1.
    score = (2 * int(accurate) + 2 * int(main_change) + int(specific)) / 5.0
    passed = accurate and main_change
    return passed, score


def judge_run(
    db: Database,
    run: RunRow,
    judge_model: str,
    judge_prompt: PromptSpec,
) -> tuple[bool, float, str]:
    """Grade one run with an LLM judge and persist the grade."""
    verdict, latency_ms = runner.generate_json(
        judge_input(run), judge_model, judge_prompt, JUDGE_SCHEMA
    )
    passed, score = score_judge_verdict(verdict)
    details = {**verdict, "latency_ms": latency_ms, "prompt_sha": judge_prompt.sha}
    db.upsert_grade(
        run_id=run.id,
        grader=f"judge:{judge_model}",
        passed=passed,
        score=score,
        details=details,
    )
    return passed, score, str(verdict.get("reason", ""))


def compute_calibration(pairs: list[tuple[bool, bool]]) -> Calibration:
    """Compute agreement and confusion matrix for `(human_passed, judge_passed)` pairs."""
    tp = sum(1 for h, j in pairs if h and j)
    tn = sum(1 for h, j in pairs if not h and not j)
    fp = sum(1 for h, j in pairs if not h and j)
    fn = sum(1 for h, j in pairs if h and not j)
    return Calibration(total=len(pairs), agree=tp + tn, tp=tp, tn=tn, fp=fp, fn=fn)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def build_report(rows: list[dict[str, Any]]) -> list[ReportRow]:
    """Aggregate raw run rows by `(model, prompt_name@sha[:6])`."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        label = f"{row['prompt_name']}@{row['prompt_sha'][:6]}"
        grouped[(row["model"], label)].append(row)

    summary: list[ReportRow] = []
    for (model, prompt_label), items in sorted(grouped.items()):
        rules = [float(i["rule_pass"]) for i in items if i["rule_pass"] is not None]
        humans = [float(i["human_pass"]) for i in items if i["human_pass"] is not None]
        judges = [float(i["judge_score"]) for i in items if i["judge_score"] is not None]
        latencies = [int(i["latency_ms"]) for i in items]
        summary.append(
            ReportRow(
                model=model,
                prompt=prompt_label,
                runs=len(items),
                rule_pass_rate=_mean(rules),
                human_pass_rate=_mean(humans),
                judge_score=_mean(judges),
                median_ms=int(median(latencies)),
            )
        )
    return summary
