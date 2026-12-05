"""Settings: defaults, overridden by `config.toml`, overridden by command-line options."""

import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import tomli_w

from . import models, paths

DEFAULT_MODEL = "qwen3-0.6b"


class ConfigError(Exception):
    """`config.toml` has a section or key gcllm does not know, or a value of the wrong type."""


@dataclass(frozen=True)
class GenerationConfig:
    """How commit messages are generated."""

    backend: str = "local"  # "local" (gcllm's own model server) or "openai" (any compatible URL)
    model: str = DEFAULT_MODEL  # a name from `gcllm.models.CATALOG`, a GGUF path, or a remote id
    base_url: str = "http://127.0.0.1:11434/v1"  # openai backend only
    api_key_env: str = ""  # openai backend only: environment variable holding the key
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    max_tokens: int = 64
    reasoning_max_tokens: int = 768
    # One of gcllm's prompts or of yours (`gcllm prompts list`), or the path of a .md file.
    # Empty: the Conventional Commits prompt that suits the model.
    prompt: str = ""
    # Seconds a message may take. The diff shown to the model is cut to what this machine
    # reads in that time (the speed is measured as you use it). 0: no limit.
    max_seconds: float = 2.0
    # Recent commit subjects shown as style examples. Off by default: small models copy them.
    style_examples: int = 0

    @property
    def prompt_name(self) -> str:
        """The prompt to use: the configured one, or the model's own."""
        return self.prompt or models.default_prompt(self.model)


@dataclass(frozen=True)
class ServerConfig:
    """The local model server. Smaller numbers mean less memory."""

    n_ctx: int = 2048  # context window in tokens; each extra 2048 costs about 230 MB
    n_threads: int = 0  # 0: automatic
    # Seconds without a request before the server exits. While it runs, a message takes well
    # under a second less than after a fresh start; it holds about 1 GB.
    idle_timeout: int = 1800
    start_timeout: int = 120  # seconds to wait for the model to load


@dataclass(frozen=True)
class JudgeConfig:
    """The LLM judge that labels logged turns. It runs as a batch and is never kept loaded."""

    backend: str = "local"
    model: str = "qwen3-4b"  # 3.3 GB of its own while judging; smaller models judge poorly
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


def dumps(config: Config) -> str:
    """The configuration as the text of a `config.toml`."""
    return tomli_w.dumps(asdict(config))


def _coerce(default: Any, value: str, key: str) -> Any:
    """`value` (text from the command line) as the type of the setting it is for."""
    try:
        if isinstance(default, bool):
            return {"true": True, "false": False}[value.lower()]
        return type(default)(value)
    except (KeyError, ValueError) as err:
        raise ConfigError(f"{key} must be {type(default).__name__}") from err


def set_value(text: str, key: str, value: str) -> str:
    """The text of a `config.toml` with one setting changed (`key` is `section.name`)."""
    section, _, name = key.partition(".")
    defaults = Config()
    if not hasattr(defaults, section) or not hasattr(getattr(defaults, section), name):
        raise ConfigError(f"unknown setting {key!r}: see `gcllm config show`")
    raw = tomllib.loads(text) if text.strip() else {}
    raw.setdefault(section, {})[name] = _coerce(
        getattr(getattr(defaults, section), name), value, key
    )
    made = tomli_w.dumps(raw)
    parse(made)  # refuse to write a file that would not load
    return made
