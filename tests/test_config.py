"""Tests for TOML configuration loading, validation, and precedence."""

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gcllm import config


def test_config_default_judge_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GCLLM_BACKEND", raising=False)
    monkeypatch.delenv("GCLLM_JUDGE", raising=False)

    loaded = config.load(tmp_path / "missing.toml")

    assert loaded.backend == config.Setting("llm", "default")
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
    assert loaded.prompt == config.Setting(str(tmp_path / "custom.md"), "config")
    assert loaded.judge_model == config.Setting("from-env", "env")
    assert loaded.judge_prompt == config.Setting("judge", "default")
    assert loaded.split_prompt == config.Setting("split", "default")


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
    assert '# backend = "llm"' in text
    assert '# prompt = "commit"' in text
    assert '# split_prompt = "split"' in text
    assert '# default_action = "n"' in text
    assert '# judge_model = "gemini/gemini-flash-latest"' in text
    assert '# judge_prompt = "judge"' in text

    target.write_text('model = "custom"\n', encoding="utf-8")
    config.ensure_file(target)
    assert target.read_text(encoding="utf-8") == 'model = "custom"\n'
    config.ensure_file(target, overwrite=True)
    assert target.read_text(encoding="utf-8") == config.STARTER_TOML


def test_init_prompts_copies_builtins_and_wires_starter_toml(tmp_path: Path) -> None:
    cfg_file = tmp_path / "gcllm" / "config.toml"
    paths = config.init_prompts(cfg_file.parent)
    assert set(paths) == {"prompt", "split_prompt", "judge_prompt"}
    for dest in paths.values():
        assert dest.is_file()
        assert dest.parent == cfg_file.parent / "prompts"

    config.ensure_file(cfg_file, overwrite=True, prompt_paths=paths)
    raw = cfg_file.read_text(encoding="utf-8")
    assert 'prompt = "prompts/commit.md"' in raw
    assert 'split_prompt = "prompts/split.md"' in raw
    assert 'judge_prompt = "prompts/judge.md"' in raw

    loaded = config.load(cfg_file)
    assert loaded.prompt == config.Setting(str(paths["prompt"]), "config")
    assert loaded.split_prompt == config.Setting(str(paths["split_prompt"]), "config")
    assert loaded.judge_prompt == config.Setting(str(paths["judge_prompt"]), "config")


def test_prompts_dir_auto_discovery_and_config_override(tmp_path: Path) -> None:
    cfg_file = tmp_path / "gcllm" / "config.toml"
    commit_md = config.ensure_prompt_file("commit", cfg_file.parent)
    split_md = config.ensure_prompt_file("split", cfg_file.parent)

    # Without config.toml, files in prompts/ are auto-discovered.
    loaded = config.load(cfg_file)
    assert loaded.prompt == config.Setting(str(commit_md), "prompts dir")
    assert loaded.split_prompt == config.Setting(str(split_md), "prompts dir")
    assert loaded.judge_prompt == config.Setting("judge", "default")

    # Explicit config.toml values override auto-discovery (built-in name, relative, absolute).
    abs_judge = tmp_path / "abs-judge.md"
    cfg_file.write_text(
        f'prompt = "commit"\nsplit_prompt = "alt/split.md"\njudge_prompt = "{abs_judge}"\n',
        encoding="utf-8",
    )
    loaded = config.load(cfg_file)
    assert loaded.prompt == config.Setting("commit", "config")
    assert loaded.split_prompt == config.Setting(str(cfg_file.parent / "alt/split.md"), "config")
    assert loaded.judge_prompt == config.Setting(str(abs_judge), "config")


def test_ensure_prompt_file_preserves_existing_and_validates_name(tmp_path: Path) -> None:
    dest = config.ensure_prompt_file("commit", tmp_path)
    dest.write_text("custom\n", encoding="utf-8")
    assert config.ensure_prompt_file("commit", tmp_path) == dest
    assert dest.read_text(encoding="utf-8") == "custom\n"

    config.ensure_prompt_file("commit", tmp_path, overwrite=True)
    assert "Conventional Commits" in dest.read_text(encoding="utf-8")

    with pytest.raises(config.ConfigError, match="unknown prompt name"):
        config.ensure_prompt_file("bogus", tmp_path)


@given(
    alias=st.sampled_from(sorted(config.ACTION_ALIASES)),
    pad_left=st.text(alphabet=" \t", max_size=3),
    pad_right=st.text(alphabet=" \t", max_size=3),
    upper=st.booleans(),
)
def test_normalize_action_accepts_all_aliases_case_and_whitespace_insensitively(
    alias: str, pad_left: str, pad_right: str, upper: bool
) -> None:
    raw = f"{pad_left}{alias.upper() if upper else alias}{pad_right}"
    result = config.normalize_action(raw)
    assert result == config.ACTION_ALIASES[alias]
    assert result in {"y", "e", "n", "a"}


@given(
    bad=st.text().filter(lambda s: s.strip().lower() not in config.ACTION_ALIASES),
)
def test_normalize_action_rejects_invalid_strings(bad: str) -> None:
    with pytest.raises(config.ConfigError, match="invalid default_action"):
        config.normalize_action(bad)


def test_default_action_precedence_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.toml"
    monkeypatch.setenv("GCLLM_CONFIG", str(cfg_file))
    monkeypatch.delenv("GCLLM_DEFAULT_ACTION", raising=False)

    assert config.load().default_action == config.Setting("n", "default")

    cfg_file.write_text('default_action = "edit"\n', encoding="utf-8")
    assert config.load().default_action == config.Setting("e", "config")

    monkeypatch.setenv("GCLLM_DEFAULT_ACTION", "YES")
    assert config.load().default_action == config.Setting("y", "env")

    monkeypatch.setenv("GCLLM_DEFAULT_ACTION", "invalid")
    with pytest.raises(config.ConfigError, match="invalid default_action"):
        config.load()

    monkeypatch.delenv("GCLLM_DEFAULT_ACTION")
    cfg_file.write_text('default_action = "maybe"\n', encoding="utf-8")
    with pytest.raises(config.ConfigError, match="invalid default_action"):
        config.read_file(cfg_file)


@given(
    backend=st.sampled_from(["llm", "claude", "agy"]),
    pad_left=st.text(alphabet=" \t", max_size=3),
    pad_right=st.text(alphabet=" \t", max_size=3),
    upper=st.booleans(),
)
def test_normalize_backend_accepts_all_backends_case_and_whitespace_insensitively(
    backend: str, pad_left: str, pad_right: str, upper: bool
) -> None:
    raw = f"{pad_left}{backend.upper() if upper else backend}{pad_right}"
    assert config.normalize_backend(raw) == backend


@given(
    bad=st.text().filter(lambda s: s.strip().lower() not in {"llm", "claude", "agy"}),
)
def test_normalize_backend_rejects_invalid_strings(bad: str) -> None:
    with pytest.raises(config.ConfigError, match="invalid backend"):
        config.normalize_backend(bad)


def test_backend_precedence_defaults_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.toml"
    monkeypatch.setenv("GCLLM_CONFIG", str(cfg_file))
    monkeypatch.delenv("GCLLM_BACKEND", raising=False)
    monkeypatch.delenv("GCLLM_MODEL", raising=False)
    monkeypatch.delenv("GCLLM_JUDGE", raising=False)

    loaded = config.load()
    assert loaded.backend == config.Setting("llm", "default")
    assert loaded.default_backend == "llm"

    cfg_file.write_text('backend = "claude"\n', encoding="utf-8")
    loaded = config.load()
    assert loaded.backend == config.Setting("claude", "config")
    assert loaded.default_backend == "claude"
    assert loaded.model == config.Setting("claude", "default")
    assert loaded.judge_model == config.Setting("claude", "default")

    monkeypatch.setenv("GCLLM_BACKEND", "AGY")
    loaded = config.load()
    assert loaded.backend == config.Setting("agy", "env")
    assert loaded.model == config.Setting("agy", "default")
    assert loaded.judge_model == config.Setting("agy", "default")

    monkeypatch.setenv("GCLLM_BACKEND", "bogus")
    with pytest.raises(config.ConfigError, match="invalid backend"):
        config.load()

    monkeypatch.delenv("GCLLM_BACKEND")
    cfg_file.write_text('backend = "bogus"\n', encoding="utf-8")
    with pytest.raises(config.ConfigError, match="invalid backend"):
        config.read_file(cfg_file)
