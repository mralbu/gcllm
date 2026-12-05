"""LLM-as-a-judge labels for logged turns, from a Rewardkit-format rubric.

The rubric is the same file that exported Harbor tasks use as their verifier, so a label and a
task reward measure the same thing. Scores are normalized as Rewardkit does: binary answers to
0 or 1, Likert answers to `(raw - 1) / (points - 1)`; several samples are reduced to their
median.
"""

import hashlib
import json
import tomllib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from statistics import median
from typing import Any

from .backends import Backend, BackendError, Request
from .store import Turn, new_id, now

DEFAULT_RUBRIC = "commit-v1"
SYSTEM = (
    "You grade git commit messages. You are given the changes of one commit and a commit "
    "message written for it. Judge only whether the message fits these changes. Be strict: "
    "a message that describes other changes, or that is too generic to tell what changed, "
    "does not pass. Give a one-sentence reason first, then the answer."
)
PROMPT_END = "\n\nWrite the commit message for this change."
TYPES = ("binary", "likert")
SHORTEN_ATTEMPTS = 3  # tries per message, halving the diff when it does not fit the judge


class RubricError(Exception):
    """The rubric file is missing something gcllm needs, or uses something it does not support."""


@dataclass(frozen=True)
class Criterion:
    name: str
    description: str
    type: str = "binary"
    points: int = 5
    weight: float = 1.0
    negate: bool = False


@dataclass(frozen=True)
class Rubric:
    name: str
    sha: str  # hash of the file: labels made with a different text are a different rubric
    text: str
    criteria: tuple[Criterion, ...]
    individual: bool  # one judge call per criterion instead of one for all
    samples: int
    aggregation: str


def _criterion(raw: dict[str, Any], position: int) -> Criterion:
    if "description" not in raw:
        raise RubricError(f"criterion {position} has no description")
    kind = raw.get("type", "binary")
    if kind not in TYPES:
        raise RubricError(f"criterion type {kind!r} is not supported: use binary or likert")
    return Criterion(
        name=raw.get("name") or f"criterion_{position}",
        description=raw["description"],
        type=kind,
        points=int(raw.get("points", 5)),
        weight=float(raw.get("weight", 1.0)),
        negate=bool(raw.get("negate", False)),
    )


def parse_rubric(text: str, name: str) -> Rubric:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as err:
        raise RubricError(f"invalid TOML: {err}") from err
    criteria = tuple(_criterion(c, i + 1) for i, c in enumerate(raw.get("criterion", [])))
    if not criteria:
        raise RubricError("the rubric has no [[criterion]]")
    if len({c.name for c in criteria}) != len(criteria):
        raise RubricError("criterion names must be unique")
    aggregation = raw.get("scoring", {}).get("aggregation", "weighted-mean")
    if aggregation not in ("weighted-mean", "all-pass"):
        raise RubricError(f"aggregation {aggregation!r} is not supported")
    judge = raw.get("judge", {})
    return Rubric(
        name=name,
        sha=hashlib.sha256(text.encode()).hexdigest()[:12],
        text=text,
        criteria=criteria,
        individual=judge.get("mode", "batched") == "individual",
        samples=int(judge.get("samples", 1)),
        aggregation=aggregation,
    )


def load_rubric(path: Path | None = None) -> Rubric:
    """The rubric at `path`, or the one shipped with gcllm."""
    if path is None:
        source = files("gcllm").joinpath("rubrics", f"{DEFAULT_RUBRIC}.toml")
        return parse_rubric(source.read_text(encoding="utf-8"), DEFAULT_RUBRIC)
    return parse_rubric(path.read_text(encoding="utf-8"), path.stem)


def change_text(user_prompt: str) -> str:
    """The description of the change (file list and diff) from a logged generation prompt."""
    text = user_prompt.removesuffix(" /no_think").removesuffix(PROMPT_END)
    start = text.find("Files changed:\n")
    return text[start:] if start >= 0 else text


def schema(criteria: Iterable[Criterion]) -> dict[str, Any]:
    """The JSON schema of a judge reply: a reason and an answer for each criterion."""
    properties = {}
    for item in criteria:
        if item.type == "binary":
            answer: dict[str, Any] = {"type": "string", "enum": ["yes", "no"]}
        else:
            answer = {"type": "integer", "minimum": 1, "maximum": item.points}
        properties[item.name] = {
            "type": "object",
            "properties": {"reason": {"type": "string"}, "answer": answer},
            "required": ["reason", "answer"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def build_prompt(change: str, message: str, criteria: Iterable[Criterion]) -> str:
    lines = []
    for item in criteria:
        scale = "yes or no" if item.type == "binary" else f"1 (worst) to {item.points} (best)"
        lines.append(f"- {item.name} (answer {scale}): {item.description}")
    listed = "\n".join(lines)
    return (
        f"{change}\n\nCommit message to grade:\n{message}\n\nCriteria:\n{listed}\n\n"
        "Grade the commit message against each criterion. /no_think"
    )


def normalize(item: Criterion, answer: Any) -> float | None:
    """A judge's answer as a score from 0 to 1, or None if it is not a valid answer."""
    if item.type == "binary":
        if not isinstance(answer, str) or answer.strip().lower() not in ("yes", "no"):
            return None
        value = 1.0 if answer.strip().lower() == "yes" else 0.0
    else:
        if not isinstance(answer, int) or isinstance(answer, bool):
            return None
        if not 1 <= answer <= item.points:
            return None
        value = (answer - 1) / (item.points - 1) if item.points > 1 else 1.0
    return 1 - value if item.negate else value


def aggregate(rubric: Rubric, scores: dict[str, float]) -> float:
    """Combine the criteria's scores into one, as the rubric's [scoring] says."""
    if rubric.aggregation == "all-pass":
        return 1.0 if all(scores[c.name] >= 1.0 for c in rubric.criteria) else 0.0
    total = sum(c.weight for c in rubric.criteria)
    return sum(scores[c.name] * c.weight for c in rubric.criteria) / total


@dataclass(frozen=True)
class Options:
    samples: int = 1
    max_tokens: int = 512


def _ask(
    backend: Backend, text: str, criteria: tuple[Criterion, ...], max_tokens: int, sample: int
) -> dict[str, tuple[float | None, str]]:
    """One judge call: a score (None where the reply was unusable) and a reason per criterion."""
    request = Request(
        system=SYSTEM,
        user=text,
        max_tokens=max_tokens,
        temperature=0.0 if sample == 0 else 0.7,  # the first sample is deterministic
        seed=sample,
        json_schema=schema(criteria),
    )
    try:
        reply = json.loads(backend.generate(request).text)
    except ValueError:
        reply = {}
    answers: dict[str, tuple[float | None, str]] = {}
    for item in criteria:
        entry = reply.get(item.name) if isinstance(reply, dict) else None
        entry = entry if isinstance(entry, dict) else {}
        answers[item.name] = (normalize(item, entry.get("answer")), str(entry.get("reason", "")))
    return answers


def judge_message(
    backend: Backend, rubric: Rubric, change: str, message: str, options: Options
) -> dict[str, Any]:
    """Grade one message: per-criterion scores, reasons and agreement, and a total."""
    groups = [(c,) for c in rubric.criteria] if rubric.individual else [rubric.criteria]
    answers: dict[str, list[tuple[float, str]]] = {c.name: [] for c in rubric.criteria}
    for sample in range(options.samples):
        for group in groups:
            text = build_prompt(change, message, group)
            for name, (score, reason) in _ask(
                backend, text, group, options.max_tokens, sample
            ).items():
                if score is not None:
                    answers[name].append((score, reason))
    if any(not valid for valid in answers.values()):
        raise BackendError("the judge gave no valid answer for a criterion")
    criteria: dict[str, Any] = {}
    scores: dict[str, float] = {}
    for name, valid in answers.items():
        values = [score for score, _ in valid]
        scores[name] = median(values)
        agreeing = sum(abs(v - scores[name]) < 0.5 for v in values)
        criteria[name] = {
            "score": scores[name],
            "samples": values,
            "agreement": agreeing / len(values),
            "reasons": [reason for _, reason in valid],
        }
    return {"criteria": criteria, "score": aggregate(rubric, scores)}


def targets(turn: Turn) -> list[tuple[str, str]]:
    """The messages of a turn worth grading: the candidate, and the final one if it differs."""
    found = [("message", turn.message)]
    if turn.final_message and turn.final_message != turn.message:
        found.append(("final_message", turn.final_message))
    return found


def label_key(label: dict[str, Any]) -> tuple[str, str, str, str]:
    return (label["turn_id"], label["target"], label["rubric_sha"], label["judge_model"])


def label_turn(
    backend: Backend, rubric: Rubric, turn: Turn, target: str, options: Options
) -> dict[str, Any]:
    """The label record for one message (`target`) of one turn."""
    message = dict(targets(turn))[target]
    change = change_text(turn.prompt)
    for attempt in range(SHORTEN_ATTEMPTS):
        try:
            graded = judge_message(backend, rubric, change, message, options)
            break
        except BackendError as err:
            if err.code != "context" or attempt == SHORTEN_ATTEMPTS - 1:
                raise
            change = change[: len(change) // 2] + "\n[... the rest of the diff is not shown]"
    return {
        "label_id": new_id(),
        "turn_id": turn.turn_id,
        "target": target,
        "timestamp": now(),
        "rubric": rubric.name,
        "rubric_sha": rubric.sha,
        "judge_backend": backend.name,
        "judge_model": backend.model,
        "samples": options.samples,
        **graded,
    }


def pending(
    turns: Iterable[Turn], labels: Iterable[dict[str, Any]], rubric: Rubric, model: str
) -> tuple[list[tuple[Turn, str]], int]:
    """The (turn, target) pairs this rubric and judge have not labelled, and how many they have."""
    done = {label_key(label) for label in labels}
    todo = []
    skipped = 0
    for turn in turns:
        for target, _message in targets(turn):
            if (turn.turn_id, target, rubric.sha, model) in done:
                skipped += 1
            else:
                todo.append((turn, target))
    return todo, skipped


@dataclass(frozen=True)
class Graded:
    turn: Turn
    target: str
    label: dict[str, Any] | None  # None when the judge failed
    error: str | None = None


def run(
    backend: Backend, rubric: Rubric, todo: Iterable[tuple[Turn, str]], options: Options
) -> Iterator[Graded]:
    """Label each (turn, target) pair, yielding results as they are ready."""
    for turn, target in todo:
        try:
            yield Graded(turn, target, label_turn(backend, rubric, turn, target, options))
        except BackendError as err:
            yield Graded(turn, target, None, str(err))
