"""Tests for prompt loading, draft cleaning, and `llm` CLI invocation."""

import json
import subprocess
from pathlib import Path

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
