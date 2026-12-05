"""Optional TOML configuration with CLI -> env -> config.toml -> default precedence."""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import db as db_mod
from . import runner

STARTER_TOML = f"""\
# gcllm configuration (CLI flags and GCLLM_* env vars override these).
# Uncomment any line to override its default.
# model = "{runner.DEFAULT_MODEL}"
# prompt = "commit"
# judge_model = "{runner.DEFAULT_JUDGE_MODEL}"
# judge_prompt = "judge"
# db = "~/.local/share/gcllm/gcllm.db"
"""

VALID_KEYS = frozenset({"model", "prompt", "judge_model", "judge_prompt", "db"})


class ConfigError(Exception):
    """Configuration file has invalid TOML or unknown/malformed keys."""


@dataclass(frozen=True)
class Setting:
    value: str
    source: str  # "default" | "config" | "env"


@dataclass(frozen=True)
class Config:
    model: Setting
    prompt: Setting
    judge_model: Setting
    judge_prompt: Setting
    db: Setting

    @property
    def db_path(self) -> Path:
        return Path(self.db.value).expanduser()


def config_path() -> Path:
    """Return the path to `config.toml`."""
    override = os.environ.get("GCLLM_CONFIG")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "gcllm" / "config.toml"


def read_file(path: Path | None = None) -> dict[str, str]:
    """Read and validate `config.toml`, returning `{}` if it does not exist."""
    target = path or config_path()
    if not target.is_file():
        return {}
    try:
        raw = tomllib.loads(target.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        raise ConfigError(f"invalid TOML in {target}: {err}") from err
    unknown = sorted(set(raw) - VALID_KEYS)
    if unknown:
        raise ConfigError(f"unknown key(s) in {target}: {', '.join(unknown)}")
    parsed: dict[str, str] = {}
    for key, val in raw.items():
        if not isinstance(val, str) or not val.strip():
            raise ConfigError(f"key {key!r} in {target} must be a non-empty string")
        parsed[key] = val.strip()
    return parsed


def _resolve(key: str, default: str, file_data: dict[str, str], env_var: str | None) -> Setting:
    if env_var and os.environ.get(env_var):
        return Setting(os.environ[env_var].strip(), "env")
    if key in file_data:
        return Setting(file_data[key], "config")
    return Setting(default, "default")


def load(path: Path | None = None) -> Config:
    """Resolve effective settings from env vars, `config.toml`, and defaults."""
    file_data = read_file(path)
    default_db = str(db_mod.default_db_path())
    return Config(
        model=_resolve("model", runner.DEFAULT_MODEL, file_data, "GCLLM_MODEL"),
        prompt=_resolve("prompt", "commit", file_data, None),
        judge_model=_resolve("judge_model", runner.DEFAULT_JUDGE_MODEL, file_data, "GCLLM_JUDGE"),
        judge_prompt=_resolve("judge_prompt", "judge", file_data, None),
        db=_resolve("db", default_db, file_data, "GCLLM_DB"),
    )


def ensure_file(path: Path | None = None) -> Path:
    """Create `config.toml` with the commented starter template if it does not exist."""
    target = path or config_path()
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(STARTER_TOML, encoding="utf-8")
    return target
