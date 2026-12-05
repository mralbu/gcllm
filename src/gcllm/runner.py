"""Thin wrapper around the `llm` CLI and prompt files."""

import hashlib
import json
import re
import subprocess
import time
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "gemini/gemini-flash-lite-latest"
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCE_LINE = re.compile(r"^\s*```.*$", re.MULTILINE)


class RunnerError(Exception):
    """The `llm` CLI failed or returned an unusable response."""


@dataclass(frozen=True)
class PromptSpec:
    name: str
    sha: str
    text: str


@dataclass(frozen=True)
class Generation:
    text: str
    latency_ms: int


def load_prompt(name_or_path: str) -> PromptSpec:
    """Load a built-in prompt (`commit`, `judge`) or a Markdown/text file path."""
    builtin = files("gcllm").joinpath("prompts", f"{name_or_path}.md")
    if builtin.is_file():
        text = builtin.read_text(encoding="utf-8").strip()
        name = name_or_path
    else:
        path = Path(name_or_path).expanduser()
        if not path.is_file():
            raise RunnerError(f"prompt not found: {name_or_path}")
        text = path.read_text(encoding="utf-8").strip()
        name = path.stem
    if not text:
        raise RunnerError(f"prompt is empty: {name_or_path}")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return PromptSpec(name=name, sha=sha, text=text)


def clean_draft(raw: str) -> str:
    """Strip `<think>` blocks, Markdown fences, and outer whitespace from a model reply."""
    text = THINK_BLOCK.sub("", raw)
    if "<think>" in text:
        text = text.partition("<think>")[0]
    text = FENCE_LINE.sub("", text)
    return text.strip()


def _run_llm(args: list[str], stdin_text: str) -> Generation:
    started = time.monotonic()
    try:
        proc = subprocess.run(
            ["llm", *args],
            input=stdin_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except FileNotFoundError as err:
        raise RunnerError("`llm` executable not found on PATH") from err
    latency_ms = int((time.monotonic() - started) * 1000)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise RunnerError(f"llm failed: {detail}")
    return Generation(text=proc.stdout, latency_ms=latency_ms)


def generate_commit(
    diff_input: str,
    model: str,
    prompt: PromptSpec,
    *,
    llm_log: bool = False,
) -> Generation:
    """Generate a commit message draft for `diff_input` using `llm`."""
    args = ["-m", model, "-s", prompt.text]
    if not llm_log:
        args.append("--no-log")
    args.append("Generate a concise conventional commit message for this diff:")
    gen = _run_llm(args, diff_input)
    draft = clean_draft(gen.text)
    if not draft:
        raise RunnerError("model returned an empty commit message")
    return Generation(text=draft, latency_ms=gen.latency_ms)


def generate_json(
    user_input: str,
    model: str,
    prompt: PromptSpec,
    schema: str,
) -> tuple[dict[str, Any], int]:
    """Call `llm --schema` and parse the returned JSON object."""
    args = ["-m", model, "-s", prompt.text, "--schema", schema, "--no-log"]
    gen = _run_llm(args, user_input)
    cleaned = clean_draft(gen.text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as err:
        raise RunnerError(f"judge did not return valid JSON: {err}") from err
    if not isinstance(parsed, dict):
        raise RunnerError("judge JSON was not an object")
    return parsed, gen.latency_ms
