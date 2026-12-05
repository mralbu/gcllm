"""Optional TOML configuration with CLI -> env -> config.toml -> default precedence."""

import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import db as db_mod
from . import runner

DEFAULT_ACTION = "n"
ACTION_ALIASES: dict[str, str] = {
    "y": "y",
    "yes": "y",
    "e": "e",
    "edit": "e",
    "n": "n",
    "no": "n",
    "a": "a",
    "abort": "a",
}

STARTER_TOML = f"""\
# gcllm configuration (CLI flags and GCLLM_* env vars override these).
# Uncomment any line to override its default.
# model = "{runner.DEFAULT_MODEL}"
# prompt = "commit"
# split_prompt = "split"
# default_action = "{DEFAULT_ACTION}"  # y/yes, e/edit, n/no, a/abort
# judge_model = "{runner.DEFAULT_JUDGE_MODEL}"
# judge_prompt = "judge"
# db = "~/.local/share/gcllm/gcllm.db"
"""

BUILTIN_PROMPTS: tuple[tuple[str, str], ...] = (
    ("prompt", "commit"),
    ("split_prompt", "split"),
    ("judge_prompt", "judge"),
)

VALID_KEYS = frozenset(
    {"model", "prompt", "split_prompt", "default_action", "judge_model", "judge_prompt", "db"}
)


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
    split_prompt: Setting
    default_action: Setting
    judge_model: Setting
    judge_prompt: Setting
    db: Setting

    @property
    def db_path(self) -> Path:
        return Path(self.db.value).expanduser()


def normalize_action(value: str) -> str:
    """Normalize a commit prompt action (`y`/`yes`, `e`/`edit`, `n`/`no`, `a`/`abort`)."""
    normalized = ACTION_ALIASES.get(value.strip().lower())
    if normalized is None:
        raise ConfigError(
            f"invalid default_action {value!r}: expected one of y/yes, e/edit, n/no, a/abort"
        )
    return normalized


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
        parsed[key] = normalize_action(val) if key == "default_action" else val.strip()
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
    action = _resolve("default_action", DEFAULT_ACTION, file_data, "GCLLM_DEFAULT_ACTION")
    return Config(
        model=_resolve("model", runner.DEFAULT_MODEL, file_data, "GCLLM_MODEL"),
        prompt=_resolve("prompt", "commit", file_data, None),
        split_prompt=_resolve("split_prompt", "split", file_data, None),
        default_action=Setting(normalize_action(action.value), action.source),
        judge_model=_resolve("judge_model", runner.DEFAULT_JUDGE_MODEL, file_data, "GCLLM_JUDGE"),
        judge_prompt=_resolve("judge_prompt", "judge", file_data, None),
        db=_resolve("db", default_db, file_data, "GCLLM_DB"),
    )


def starter_toml(prompt_paths: dict[str, Path] | None = None) -> str:
    """Render `config.toml`, optionally wiring prompt keys to local Markdown files."""
    if not prompt_paths:
        return STARTER_TOML

    def _line(key: str, default_name: str) -> str:
        target = prompt_paths.get(key)
        if target is None:
            return f'# {key} = "{default_name}"'
        return f"{key} = {json.dumps(str(target))}"

    return (
        "# gcllm configuration (CLI flags and GCLLM_* env vars override these).\n"
        "# Uncomment any line to override its default.\n"
        f'# model = "{runner.DEFAULT_MODEL}"\n'
        f"{_line('prompt', 'commit')}\n"
        f"{_line('split_prompt', 'split')}\n"
        f'# default_action = "{DEFAULT_ACTION}"  # y/yes, e/edit, n/no, a/abort\n'
        f'# judge_model = "{runner.DEFAULT_JUDGE_MODEL}"\n'
        f"{_line('judge_prompt', 'judge')}\n"
        '# db = "~/.local/share/gcllm/gcllm.db"\n'
    )


def init_prompts(config_dir: Path, *, overwrite: bool = False) -> dict[str, Path]:
    """Copy built-in prompts into `config_dir/prompts/` and return `{config_key: path}`."""
    prompts_dir = config_dir / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for config_key, prompt_name in BUILTIN_PROMPTS:
        dest = prompts_dir / f"{prompt_name}.md"
        if overwrite or not dest.exists():
            text = runner.load_prompt(prompt_name).text
            dest.write_text(f"{text}\n", encoding="utf-8")
        written[config_key] = dest
    return written


def ensure_file(
    path: Path | None = None,
    *,
    overwrite: bool = False,
    prompt_paths: dict[str, Path] | None = None,
) -> Path:
    """Write the starter `config.toml` if missing, or reset it when `overwrite=True`."""
    target = path or config_path()
    if overwrite or not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(starter_toml(prompt_paths), encoding="utf-8")
    return target
