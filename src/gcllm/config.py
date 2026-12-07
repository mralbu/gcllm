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

BACKEND_MAP: dict[str, runner.Backend] = {name: name for name in runner.BACKENDS}

BUILTIN_PROMPTS: tuple[tuple[str, str], ...] = (
    ("prompt", "commit"),
    ("split_prompt", "split"),
    ("judge_prompt", "judge"),
)
PROMPT_NAMES = frozenset(name for _, name in BUILTIN_PROMPTS)

VALID_KEYS = frozenset(
    {
        "backend",
        "model",
        "prompt",
        "split_prompt",
        "default_action",
        "judge_model",
        "judge_prompt",
        "db",
    }
)


class ConfigError(Exception):
    """Configuration file has invalid TOML or unknown/malformed keys."""


@dataclass(frozen=True)
class Setting:
    value: str
    source: str  # "default" | "prompts dir" | "config" | "env"


@dataclass(frozen=True)
class Config:
    backend: Setting
    model: Setting
    prompt: Setting
    split_prompt: Setting
    default_action: Setting
    judge_model: Setting
    judge_prompt: Setting
    db: Setting

    @property
    def default_backend(self) -> runner.Backend:
        return normalize_backend(self.backend.value)

    @property
    def db_path(self) -> Path:
        return Path(self.db.value).expanduser()

    def prompt_setting(self, name: str) -> Setting:
        """Return the active `Setting` for a named prompt (`commit`, `split`, `judge`)."""
        mapping = {
            "commit": self.prompt,
            "split": self.split_prompt,
            "judge": self.judge_prompt,
        }
        if name not in mapping:
            raise ConfigError(f"unknown prompt name {name!r}: expected commit, split, or judge")
        return mapping[name]


def normalize_backend(value: str) -> runner.Backend:
    """Normalize a model backend name (`llm`, `claude`, `agy`)."""
    normalized = BACKEND_MAP.get(value.strip().lower())
    if normalized is None:
        allowed = ", ".join(runner.BACKENDS)
        raise ConfigError(f"invalid backend {value!r}: expected one of {allowed}")
    return normalized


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
        if key == "default_action":
            parsed[key] = normalize_action(val)
        elif key == "backend":
            parsed[key] = normalize_backend(val)
        else:
            parsed[key] = val.strip()
    return parsed


def _resolve(key: str, default: str, file_data: dict[str, str], env_var: str | None) -> Setting:
    if env_var and os.environ.get(env_var):
        return Setting(os.environ[env_var].strip(), "env")
    if key in file_data:
        return Setting(file_data[key], "config")
    return Setting(default, "default")


def _resolve_prompt(
    key: str, default_name: str, file_data: dict[str, str], config_dir: Path
) -> Setting:
    if key in file_data:
        raw = file_data[key]
        if raw in PROMPT_NAMES:
            return Setting(raw, "config")
        resolved = Path(raw).expanduser()
        if not resolved.is_absolute():
            resolved = config_dir / resolved
        return Setting(str(resolved), "config")
    local = config_dir / "prompts" / f"{default_name}.md"
    if local.is_file():
        return Setting(str(local), "prompts dir")
    return Setting(default_name, "default")


def load(path: Path | None = None) -> Config:
    """Resolve effective settings from env vars, `config.toml`, prompts dir, and defaults."""
    target = path or config_path()
    config_dir = target.parent
    file_data = read_file(target)
    default_db = str(db_mod.default_db_path())
    raw_backend = _resolve("backend", runner.DEFAULT_BACKEND, file_data, "GCLLM_BACKEND")
    backend = normalize_backend(raw_backend.value)
    default_model = runner.DEFAULT_MODEL if backend == "llm" else backend
    default_judge = runner.DEFAULT_JUDGE_MODEL if backend == "llm" else backend
    action = _resolve("default_action", DEFAULT_ACTION, file_data, "GCLLM_DEFAULT_ACTION")
    return Config(
        backend=Setting(backend, raw_backend.source),
        model=_resolve("model", default_model, file_data, "GCLLM_MODEL"),
        prompt=_resolve_prompt("prompt", "commit", file_data, config_dir),
        split_prompt=_resolve_prompt("split_prompt", "split", file_data, config_dir),
        default_action=Setting(normalize_action(action.value), action.source),
        judge_model=_resolve("judge_model", default_judge, file_data, "GCLLM_JUDGE"),
        judge_prompt=_resolve_prompt("judge_prompt", "judge", file_data, config_dir),
        db=_resolve("db", default_db, file_data, "GCLLM_DB"),
    )


def _format_prompt_value(target: Path, config_dir: Path | None) -> str:
    if config_dir is not None and target.is_relative_to(config_dir):
        return target.relative_to(config_dir).as_posix()
    return str(target)


def starter_toml(
    prompt_paths: dict[str, Path] | None = None,
    *,
    config_dir: Path | None = None,
) -> str:
    """Render `config.toml`, optionally wiring prompt keys to local Markdown files."""
    paths = prompt_paths or {}

    def _line(key: str, default_name: str) -> str:
        target = paths.get(key)
        if target is None:
            return f'# {key} = "{default_name}"  # e.g. "prompts/{default_name}.md"'
        return f"{key} = {json.dumps(_format_prompt_value(target, config_dir))}"

    return (
        "# gcllm configuration (CLI flags and GCLLM_* env vars override these).\n"
        "# Uncomment any line to override its default.\n"
        f'# backend = "{runner.DEFAULT_BACKEND}"  # llm, claude, or agy\n'
        "# Prefix a model with `llm:MODEL`, `claude[:MODEL]`, or `agy[:MODEL]` to override.\n"
        f'# model = "{runner.DEFAULT_MODEL}"\n'
        f'# default_action = "{DEFAULT_ACTION}"  # y/yes, e/edit, n/no, a/abort\n'
        f'# judge_model = "{runner.DEFAULT_JUDGE_MODEL}"\n'
        '# db = "~/.local/share/gcllm/gcllm.db"\n'
        "\n"
        '# Prompts: built-in name ("commit", "split", "judge") or path to a .md file.\n'
        "# Relative paths resolve from this directory; files in prompts/{commit,split,judge}.md\n"
        "# are auto-discovered. Run `gcllm config edit commit` or `gcllm config init --prompts`\n"
        "# to create editable copies.\n"
        f"{_line('prompt', 'commit')}\n"
        f"{_line('split_prompt', 'split')}\n"
        f"{_line('judge_prompt', 'judge')}\n"
    )


STARTER_TOML = starter_toml()


def ensure_prompt_file(
    name: str,
    config_dir: Path | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Copy a single built-in prompt (`commit`, `split`, `judge`) into `config_dir/prompts/`."""
    if name not in PROMPT_NAMES:
        raise ConfigError(f"unknown prompt name {name!r}: expected commit, split, or judge")
    base = config_dir if config_dir is not None else config_path().parent
    prompts_dir = base / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    dest = prompts_dir / f"{name}.md"
    if overwrite or not dest.exists():
        text = runner.load_prompt(name).text
        dest.write_text(f"{text}\n", encoding="utf-8")
    return dest


def init_prompts(config_dir: Path, *, overwrite: bool = False) -> dict[str, Path]:
    """Copy built-in prompts into `config_dir/prompts/` and return `{config_key: path}`."""
    return {
        config_key: ensure_prompt_file(prompt_name, config_dir, overwrite=overwrite)
        for config_key, prompt_name in BUILTIN_PROMPTS
    }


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
        target.write_text(starter_toml(prompt_paths, config_dir=target.parent), encoding="utf-8")
    return target
