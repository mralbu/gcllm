"""Tests for TOML configuration loading, validation, and precedence."""

from pathlib import Path

import pytest

from gcllm import config


def test_config_default_judge_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GCLLM_JUDGE", raising=False)

    loaded = config.load(tmp_path / "missing.toml")

    assert loaded.judge_model == config.Setting("gemini/gemini-flash-latest", "default")


def test_config_precedence_env_over_file_over_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('model = "from-file"\nprompt = "custom.md"\n', encoding="utf-8")
    monkeypatch.setenv("GCLLM_CONFIG", str(cfg_file))
    monkeypatch.delenv("GCLLM_MODEL", raising=False)
    monkeypatch.setenv("GCLLM_JUDGE", "from-env")

    loaded = config.load()
    assert loaded.model == config.Setting("from-file", "config")
    assert loaded.prompt == config.Setting("custom.md", "config")
    assert loaded.judge_model == config.Setting("from-env", "env")
    assert loaded.judge_prompt == config.Setting("judge", "default")


def test_config_validation_rejects_bad_toml_and_unknown_keys(tmp_path: Path) -> None:
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("model = [unterminated\n", encoding="utf-8")
    with pytest.raises(config.ConfigError, match="invalid TOML"):
        config.read_file(bad_toml)

    unknown = tmp_path / "unknown.toml"
    unknown.write_text('mystery = "x"\n', encoding="utf-8")
    with pytest.raises(config.ConfigError, match="unknown key"):
        config.read_file(unknown)


def test_ensure_file_creates_valid_starter(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "config.toml"
    created = config.ensure_file(target)
    assert created == target
    assert config.read_file(created) == {}
    text = created.read_text(encoding="utf-8")
    assert '# prompt = "commit"' in text
    assert '# judge_model = "gemini/gemini-flash-latest"' in text
    assert '# judge_prompt = "judge"' in text
