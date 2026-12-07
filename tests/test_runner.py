"""Tests for prompt loading, draft cleaning, and `llm` CLI invocation."""

import json
import subprocess
from pathlib import Path
from typing import Literal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gcllm import runner


def test_load_builtin_and_custom_prompt(tmp_path: Path) -> None:
    commit = runner.load_prompt("commit")
    assert commit.name == "commit"
    assert len(commit.sha) == 10
    assert "Conventional Commits" in commit.text

    custom = tmp_path / "mine.md"
    custom.write_text("Write a short subject.\n", encoding="utf-8")
    loaded = runner.load_prompt(str(custom))
    assert loaded.name == "mine"
    assert loaded.text == "Write a short subject."

    with pytest.raises(runner.RunnerError, match="not found"):
        runner.load_prompt(str(tmp_path / "missing.md"))


@given(
    thought=st.text(alphabet=st.characters(blacklist_characters="<>"), max_size=40),
    body=st.text(
        alphabet=st.characters(blacklist_characters="<>`\r\n"), min_size=1, max_size=60
    ).filter(lambda s: s.strip() != ""),
)
def test_clean_draft_strips_think_and_fences(thought: str, body: str) -> None:
    raw = f"<think>{thought}</think>\n```text\n{body}\n```\n"
    cleaned = runner.clean_draft(raw)
    assert cleaned == body.strip()
    assert "<think>" not in cleaned
    assert "```" not in cleaned


def test_generate_commit_and_json(monkeypatch: pytest.MonkeyPatch) -> None:
    prompt = runner.load_prompt("commit")

    def fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if "--schema" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout='{"accurate": true, "main_change": true, "specific": true, "reason": "ok"}',
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="```\nfeat: add tests\n```\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    gen = runner.generate_commit("diff", "test-model", prompt)
    assert gen.text == "feat: add tests"
    assert gen.latency_ms >= 0

    data, _ = runner.generate_json("input", "judge-model", runner.load_prompt("judge"), "a bool")
    assert data["accurate"] is True


def test_generate_json_falls_back_when_schemas_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "--schema" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="Error: GgufChatModel: gguf/Qwen3-0.6B-Q8_0 does not support schemas\n",
            )
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=(
                "<think>reasoning</think>\nHere is the verdict:\n```json\n"
                '{"accurate": true, "main_change": false, "specific": true, "reason": "ok"}\n```'
            ),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(runner, "_NO_SCHEMA_MODELS", set())
    prompt = runner.load_prompt("judge")
    schema = "accurate bool, main_change bool, specific bool, reason str"

    first, _ = runner.generate_json("input", "qwen3-0.6", prompt, schema)
    assert first == {"accurate": True, "main_change": False, "specific": True, "reason": "ok"}
    assert len(calls) == 2
    assert "--schema" in calls[0]
    assert "--schema" not in calls[1]
    assert schema in calls[1][calls[1].index("-s") + 1]

    # Subsequent calls for the same model skip `--schema` directly.
    second, _ = runner.generate_json("input", "qwen3-0.6", prompt, schema)
    assert second == first
    assert len(calls) == 3
    assert "--schema" not in calls[2]


def test_generate_json_propagates_other_llm_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Error: missing API key\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(runner, "_NO_SCHEMA_MODELS", set())

    with pytest.raises(runner.RunnerError, match="missing API key"):
        runner.generate_json("input", "other-model", runner.load_prompt("judge"), "a bool")


@given(
    accurate=st.booleans(),
    main_change=st.booleans(),
    specific=st.booleans(),
    reason=st.text(alphabet=st.characters(blacklist_characters="<>`"), max_size=40),
    prefix=st.text(alphabet=st.characters(blacklist_characters="{}<>`"), max_size=30),
    suffix=st.text(alphabet=st.characters(blacklist_characters="{}<>`"), max_size=30),
)
def test_parse_json_object_extracts_embedded_object(
    accurate: bool,
    main_change: bool,
    specific: bool,
    reason: str,
    prefix: str,
    suffix: str,
) -> None:
    payload = {
        "accurate": accurate,
        "main_change": main_change,
        "specific": specific,
        "reason": reason,
    }
    raw = f"<think>plan</think>\n{prefix}\n```json\n{json.dumps(payload)}\n```\n{suffix}"
    assert runner._parse_json_object(raw) == payload


@given(
    backend=st.sampled_from(["claude", "agy"]),
    model=st.text(
        alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\r\n"),
        min_size=1,
        max_size=40,
    ).filter(lambda s: s.strip() != ""),
)
def test_parse_model_spec_prefixed_agent_backends(
    backend: Literal["claude", "agy"], model: str
) -> None:
    assert runner.parse_model_spec(backend) == runner.ModelSpec(backend, None)
    assert runner.parse_model_spec(f"{backend}:") == runner.ModelSpec(backend, None)
    assert runner.parse_model_spec(f"  {backend}:{model}  ") == runner.ModelSpec(
        backend, model.strip()
    )


@given(
    model=st.text(
        alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\r\n"),
        min_size=1,
        max_size=40,
    ).filter(
        lambda s: (
            s.strip() != ""
            and s.strip() not in {"claude", "agy"}
            and not s.strip().startswith(("llm:", "claude:", "agy:"))
        )
    ),
)
def test_parse_model_spec_defaults_to_llm(model: str) -> None:
    expected = runner.ModelSpec("llm", model.strip())
    assert runner.parse_model_spec(model) == expected
    assert runner.parse_model_spec(f"llm:{model}") == expected


def test_parse_model_spec_rejects_empty() -> None:
    with pytest.raises(runner.RunnerError, match="cannot be empty"):
        runner.parse_model_spec("   ")
    with pytest.raises(runner.RunnerError, match="missing model name"):
        runner.parse_model_spec("llm:")
    with pytest.raises(runner.RunnerError, match="missing model name"):
        runner.parse_model_spec("llm:   ")


@given(
    default_backend=st.sampled_from(runner.BACKENDS),
    model=st.text(
        alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\r\n"),
        min_size=1,
        max_size=40,
    ).filter(
        lambda s: (
            s.strip() != ""
            and s.strip() not in {"claude", "agy"}
            and not s.strip().startswith(("llm:", "claude:", "agy:"))
        )
    ),
)
def test_qualify_model_matches_parse_model_spec_with_default_backend(
    default_backend: runner.Backend, model: str
) -> None:
    qualified = runner.qualify_model(model, default_backend)
    assert runner.parse_model_spec(qualified) == runner.parse_model_spec(
        model, default_backend=default_backend
    )
    # Explicit prefixes override default_backend.
    for prefix in ("llm", "claude", "agy"):
        prefixed = f"{prefix}:{model}"
        assert runner.qualify_model(prefixed, default_backend) == prefixed.strip()
        assert runner.parse_model_spec(
            prefixed, default_backend=default_backend
        ) == runner.ModelSpec(prefix, model.strip())
    for bare in ("claude", "agy"):
        assert runner.qualify_model(bare, default_backend) == bare
        assert runner.parse_model_spec(bare, default_backend=default_backend) == runner.ModelSpec(
            bare, None
        )


def test_generate_commit_and_json_claude_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[list[str], str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        stdin_text = kwargs.get("input")
        assert isinstance(stdin_text, str)
        captured.append((cmd, stdin_text))
        if "Respond with ONLY a single valid JSON object" in cmd[cmd.index("--system-prompt") + 1]:
            return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="feat: support claude\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    prompt = runner.load_prompt("commit")

    gen_default = runner.generate_commit("diff-body", "claude", prompt)
    assert gen_default.text == "feat: support claude"
    cmd0, stdin0 = captured[0]
    assert cmd0[0] == "claude"
    assert "-p" in cmd0
    assert "--tools" in cmd0
    assert cmd0[cmd0.index("--tools") + 1] == ""
    assert "--no-session-persistence" in cmd0
    assert "--model" not in cmd0
    assert stdin0 == "diff-body"

    gen_named = runner.generate_commit("diff-body", "claude:haiku", prompt)
    assert gen_named.text == "feat: support claude"
    cmd1, _ = captured[1]
    assert cmd1[cmd1.index("--model") + 1] == "haiku"

    data, _ = runner.generate_json(
        "judge-in", "claude:sonnet", runner.load_prompt("judge"), "ok bool"
    )
    assert data == {"ok": True}
    cmd2, stdin2 = captured[2]
    assert cmd2[0] == "claude"
    assert cmd2[cmd2.index("--model") + 1] == "sonnet"
    assert "ok bool" in cmd2[cmd2.index("--system-prompt") + 1]
    assert stdin2 == "judge-in"


def test_generate_commit_and_json_agy_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[list[str], str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        stdin_text = kwargs.get("input")
        assert isinstance(stdin_text, str)
        captured.append((cmd, stdin_text))
        prompt_arg = next(arg for arg in cmd if arg.startswith("-p="))
        if "Respond with ONLY a single valid JSON object" in prompt_arg:
            return subprocess.CompletedProcess(
                cmd, 0, stdout='```json\n{"ok": true}\n```', stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="fix: support agy\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    prompt = runner.load_prompt("commit")

    gen_default = runner.generate_commit("diff-body", "agy", prompt)
    assert gen_default.text == "fix: support agy"
    cmd0, stdin0 = captured[0]
    assert cmd0[:4] == ["agy", "--output-format", "text", "--disable-slash-commands"]
    assert "--model" not in cmd0
    assert cmd0[-1].startswith("-p=")
    assert prompt.text in cmd0[-1]
    assert "diff-body" in cmd0[-1]
    assert stdin0 == ""

    gen_named = runner.generate_commit("diff-body", "agy:gemini-flash", prompt)
    assert gen_named.text == "fix: support agy"
    cmd1, _ = captured[1]
    assert cmd1[cmd1.index("--model") + 1] == "gemini-flash"

    data, _ = runner.generate_json(
        "judge-in", "agy:gemini-pro", runner.load_prompt("judge"), "ok bool"
    )
    assert data == {"ok": True}
    cmd2, stdin2 = captured[2]
    assert cmd2[0] == "agy"
    assert cmd2[cmd2.index("--model") + 1] == "gemini-pro"
    assert "ok bool" in cmd2[-1]
    assert "judge-in" in cmd2[-1]
    assert stdin2 == ""


def test_missing_backend_executable_raises_runner_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("not found")

    monkeypatch.setattr(subprocess, "run", fake_run)
    prompt = runner.load_prompt("commit")

    for spec, exe in (("claude", "claude"), ("agy", "agy"), ("gpt-4o", "llm")):
        with pytest.raises(runner.RunnerError, match=f"`{exe}` executable not found"):
            runner.generate_commit("diff", spec, prompt)
