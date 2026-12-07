"""Thin wrapper around the `llm`, `claude`, and `agy` CLIs and prompt files."""

import hashlib
import json
import re
import subprocess
import time
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

Backend = Literal["llm", "claude", "agy"]
BACKENDS: tuple[Backend, ...] = ("llm", "claude", "agy")
DEFAULT_BACKEND: Backend = "llm"
DEFAULT_MODEL = "gemini/gemini-flash-lite-latest"
DEFAULT_JUDGE_MODEL = "gemini/gemini-flash-latest"
COMMIT_INSTRUCTION = "Generate a concise conventional commit message for this diff:"
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCE_LINE = re.compile(r"^\s*```.*$", re.MULTILINE)
_NO_SCHEMA_MODELS: set[str] = set()
_PREFIX_BACKENDS: dict[str, Backend] = {
    "llm": "llm",
    "claude": "claude",
    "agy": "agy",
}


class RunnerError(Exception):
    """The model CLI failed or returned an unusable response."""


@dataclass(frozen=True)
class ModelSpec:
    backend: Backend
    model: str | None


def parse_model_spec(raw: str, *, default_backend: Backend = DEFAULT_BACKEND) -> ModelSpec:
    """Parse a model spec (`claude[:MODEL]`, `agy[:MODEL]`, `llm:MODEL`, or unprefixed model)."""
    text = raw.strip()
    if not text:
        raise RunnerError("model name cannot be empty")
    if text in {"claude", "agy"}:
        return ModelSpec(_PREFIX_BACKENDS[text], None)
    prefix, sep, rest = text.partition(":")
    if sep and prefix in _PREFIX_BACKENDS:
        backend = _PREFIX_BACKENDS[prefix]
        model_name = rest.strip() or None
        if backend == "llm" and model_name is None:
            raise RunnerError("missing model name after 'llm:'")
        return ModelSpec(backend, model_name)
    return ModelSpec(default_backend, text)


def qualify_model(raw: str, default_backend: Backend = DEFAULT_BACKEND) -> str:
    """Qualify an unprefixed model spec with `default_backend` when not using `llm`."""
    text = raw.strip()
    if not text or default_backend == "llm" or text in {"claude", "agy"}:
        return text
    prefix, sep, _ = text.partition(":")
    if sep and prefix in _PREFIX_BACKENDS:
        return text
    return f"{default_backend}:{text}"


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
    """Load a built-in prompt (`commit`, `judge`, `split`) or a Markdown/text file path."""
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


def _run_cli(executable: str, args: list[str], stdin_text: str) -> Generation:
    started = time.monotonic()
    try:
        proc = subprocess.run(
            [executable, *args],
            input=stdin_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except FileNotFoundError as err:
        raise RunnerError(f"`{executable}` executable not found on PATH") from err
    latency_ms = int((time.monotonic() - started) * 1000)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise RunnerError(f"{executable} failed: {detail}")
    return Generation(text=proc.stdout, latency_ms=latency_ms)


def _run_claude(
    model: str | None,
    system_prompt: str,
    stdin_text: str,
    *,
    instruction: str | None = None,
) -> Generation:
    args = [
        "-p",
        "--output-format",
        "text",
        "--tools",
        "",
        "--no-session-persistence",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--system-prompt",
        system_prompt,
    ]
    if model is not None:
        args.extend(["--model", model])
    if instruction is not None:
        args.append(instruction)
    return _run_cli("claude", args, stdin_text)


def _run_agy(
    model: str | None,
    system_prompt: str,
    stdin_text: str,
    *,
    instruction: str | None = None,
) -> Generation:
    args = ["--output-format", "text", "--disable-slash-commands"]
    if model is not None:
        args.extend(["--model", model])
    parts = [system_prompt]
    if instruction is not None:
        parts.append(instruction)
    parts.append(stdin_text)
    args.append(f"-p={'\n\n'.join(parts)}")
    return _run_cli("agy", args, "")


def generate_commit(
    diff_input: str,
    model: str,
    prompt: PromptSpec,
    *,
    llm_log: bool = False,
) -> Generation:
    """Generate a commit message draft for `diff_input` using `llm`, `claude`, or `agy`."""
    spec = parse_model_spec(model)
    if spec.backend == "claude":
        gen = _run_claude(spec.model, prompt.text, diff_input, instruction=COMMIT_INSTRUCTION)
    elif spec.backend == "agy":
        gen = _run_agy(spec.model, prompt.text, diff_input, instruction=COMMIT_INSTRUCTION)
    else:
        assert spec.model is not None
        args = ["-m", spec.model, "-s", prompt.text]
        if not llm_log:
            args.append("--no-log")
        args.append(COMMIT_INSTRUCTION)
        gen = _run_cli("llm", args, diff_input)
    draft = clean_draft(gen.text)
    if not draft:
        raise RunnerError("model returned an empty commit message")
    return Generation(text=draft, latency_ms=gen.latency_ms)


def _schema_unsupported(err: RunnerError) -> bool:
    return "does not support schemas" in str(err).lower()


def _json_fallback_prompt(system_prompt: str, schema: str) -> str:
    return (
        f"{system_prompt}\n\n"
        "Respond with ONLY a single valid JSON object (no markdown fences, no extra text) "
        f"with these fields:\n{schema}"
    )


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            candidate, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        if isinstance(candidate, dict):
            return candidate
        start = text.find("{", start + 1)
    return None


def _parse_json_object(raw: str) -> dict[str, Any]:
    cleaned = clean_draft(raw)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as err:
        extracted = _extract_first_json_object(cleaned)
        if extracted is not None:
            return extracted
        raise RunnerError(f"model did not return valid JSON: {err}") from err
    if not isinstance(parsed, dict):
        raise RunnerError("model JSON was not an object")
    return parsed


def _generate_llm_json(
    user_input: str,
    model: str,
    prompt: PromptSpec,
    schema: str,
) -> Generation:
    if model not in _NO_SCHEMA_MODELS:
        args = ["-m", model, "-s", prompt.text, "--schema", schema, "--no-log"]
        try:
            return _run_cli("llm", args, user_input)
        except RunnerError as err:
            if not _schema_unsupported(err):
                raise
            _NO_SCHEMA_MODELS.add(model)
    fallback_prompt = _json_fallback_prompt(prompt.text, schema)
    args = ["-m", model, "-s", fallback_prompt, "--no-log"]
    return _run_cli("llm", args, user_input)


def generate_json(
    user_input: str,
    model: str,
    prompt: PromptSpec,
    schema: str,
) -> tuple[dict[str, Any], int]:
    """Generate a structured JSON object using `llm --schema` or prompted JSON."""
    spec = parse_model_spec(model)
    if spec.backend == "claude":
        fallback_prompt = _json_fallback_prompt(prompt.text, schema)
        gen = _run_claude(spec.model, fallback_prompt, user_input)
    elif spec.backend == "agy":
        fallback_prompt = _json_fallback_prompt(prompt.text, schema)
        gen = _run_agy(spec.model, fallback_prompt, user_input)
    else:
        assert spec.model is not None
        gen = _generate_llm_json(user_input, spec.model, prompt, schema)
    return _parse_json_object(gen.text), gen.latency_ms
