"""Settings: defaults, overridden by `config.toml`, overridden by command-line options."""

import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from . import paths

DEFAULT_MODEL = "qwen3-0.6b"


class ConfigError(Exception):
    """`config.toml` has a section or key gcllm does not know, or a value of the wrong type."""


@dataclass(frozen=True)
class GenerationConfig:
    """How commit messages are generated."""

    backend: str = "local"  # "local" (managed llama.cpp server) or "openai" (any compatible URL)
    model: str = DEFAULT_MODEL  # a name from `gcllm.models.CATALOG`, a GGUF path, or a remote id
    base_url: str = "http://127.0.0.1:11434/v1"  # openai backend only
    api_key_env: str = ""  # openai backend only: environment variable holding the key
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    max_tokens: int = 96
    reasoning_max_tokens: int = 768
    # Recent commit subjects shown as style examples. Off by default: small models copy them.
    style_examples: int = 0


@dataclass(frozen=True)
class ServerConfig:
    """The local model server. Smaller numbers mean less memory."""

    n_ctx: int = 2048  # context window in tokens; each extra 2048 costs about 230 MB
    n_threads: int = 0  # 0: one per physical core, at most 8
    idle_timeout: int = 300  # seconds without a request before the server exits
    start_timeout: int = 120  # seconds to wait for the model to load


@dataclass(frozen=True)
class JudgeConfig:
    """The LLM judge that labels logged turns. It runs as a batch and is never kept loaded."""

    backend: str = "local"
    model: str = "qwen3-4b"  # about 3 GB while judging; smaller models judge poorly
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key_env: str = ""
    samples: int = 1  # judge calls per message; the median is kept
    max_tokens: int = 512
    n_ctx: int = 4096


@dataclass(frozen=True)
class LogConfig:
    """What is recorded for each turn."""

    enabled: bool = True
    snapshots: bool = True
    snapshot_max_bytes: int = 2_000_000


@dataclass(frozen=True)
class Config:
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    log: LogConfig = field(default_factory=LogConfig)


def _section[T](section: T, values: dict[str, Any], name: str) -> T:
    known = {f.name: f.type for f in fields(section)}  # ty: ignore[invalid-argument-type]
    for key, value in values.items():
        if key not in known:
            raise ConfigError(f"unknown key [{name}] {key}")
        expected = type(getattr(section, key))
        ok = isinstance(value, int | float) if expected is float else isinstance(value, expected)
        if not ok or (expected is not bool and isinstance(value, bool)):
            raise ConfigError(f"[{name}] {key} must be {expected.__name__}")
    return replace(section, **values)  # ty: ignore[invalid-argument-type]


def parse(text: str) -> Config:
    """Build a `Config` from the text of a `config.toml`."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as err:
        raise ConfigError(f"invalid TOML: {err}") from err
    config = Config()
    sections = {f.name for f in fields(config)}
    for name, values in raw.items():
        if name not in sections or not isinstance(values, dict):
            raise ConfigError(f"unknown section [{name}]")
        config = replace(config, **{name: _section(getattr(config, name), values, name)})
    return config


def load(path: Path | None = None) -> Config:
    """Read `config.toml` (the defaults if it does not exist)."""
    path = path or paths.config_file()
    if not path.exists():
        return Config()
    return parse(path.read_text(encoding="utf-8"))
