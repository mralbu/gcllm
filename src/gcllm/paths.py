"""Where gcllm keeps its files (XDG base directories on every platform)."""

import os
from pathlib import Path

APP = "gcllm"


def _xdg(var: str, fallback: str) -> Path:
    value = os.environ.get(var)
    base = Path(value) if value else Path.home() / fallback
    return base / APP


def config_file() -> Path:
    """`config.toml`: settings the user edits."""
    return _xdg("XDG_CONFIG_HOME", ".config") / "config.toml"


def prompts_dir() -> Path:
    """The prompts the user wrote, one Markdown file each."""
    return config_file().parent / "prompts"


def cache_dir() -> Path:
    """Downloaded models, the server socket and its log: safe to delete."""
    return _xdg("XDG_CACHE_HOME", ".cache")


def data_dir() -> Path:
    """Turns, labels and snapshots: the data worth backing up."""
    return _xdg("XDG_DATA_HOME", ".local/share")


def models_dir() -> Path:
    return cache_dir() / "models"


def private_dir(path: Path) -> Path:
    """Create `path` readable by the owner only (it holds source code and diffs)."""
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path
