"""Tests for prompt loading, draft cleaning, and `llm` CLI invocation."""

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
