"""Shared CLI helpers for configuration loading, DB resolution, and formatting."""

import sys
from pathlib import Path

import click

from .. import config as config_mod


def load_config() -> config_mod.Config:
    try:
        return config_mod.load()
    except config_mod.ConfigError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)


def effective_db(ctx: click.Context, cfg: config_mod.Config) -> Path:
    override: Path | None = ctx.obj["db_path"]
    return override if override is not None else cfg.db_path


def fmt_pct(value: float | None) -> str:
    return f"{value * 100:5.1f}%" if value is not None else "    -"


def fmt_score(value: float | None) -> str:
    return f"{value:5.2f}" if value is not None else "    -"


def fmt_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{num_bytes} B"
