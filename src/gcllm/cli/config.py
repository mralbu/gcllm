"""Configuration subcommands (`gcllm config ...`)."""

import sys
from pathlib import Path

import click

from .. import config as config_mod
from .. import runner
from ._common import load_config


def _confirm_overwrite(existing: list[Path]) -> bool:
    if len(existing) == 1:
        return click.confirm(f"Overwrite {existing[0]}?", default=False)
    listing = "\n".join(f"  {target}" for target in existing)
    return click.confirm(f"Overwrite existing files?\n{listing}\nProceed?", default=False)


@click.group("config")
def config_group() -> None:
    """Inspect and edit gcllm configuration."""


@config_group.command("path")
def config_path_cmd() -> None:
    """Print the path to config.toml."""
    click.echo(config_mod.config_path())


@config_group.command("show")
def config_show_cmd() -> None:
    """Show effective settings and where each value came from."""
    cfg = load_config()
    path = config_mod.config_path()
    status = "exists" if path.is_file() else "not created"
    click.echo(f"config:         {path} ({status})")
    rows = (
        ("model", cfg.model),
        ("prompt", cfg.prompt),
        ("split_prompt", cfg.split_prompt),
        ("default_action", cfg.default_action),
        ("judge_model", cfg.judge_model),
        ("judge_prompt", cfg.judge_prompt),
        ("db", cfg.db),
    )
    for name, setting in rows:
        click.echo(f"{name + ':':<16}{setting.value} ({setting.source})")


@config_group.command("init")
@click.option(
    "--prompts",
    is_flag=True,
    help="Also copy built-in prompts to <config-dir>/prompts/ and wire config.toml to them.",
)
@click.option(
    "-y",
    "--yes",
    is_flag=True,
    help="Overwrite existing files without confirmation.",
)
def config_init_cmd(prompts: bool, yes: bool) -> None:
    """Create a starter config.toml, or reset an existing one after confirmation."""
    path = config_mod.config_path()
    targets = [path]
    if prompts:
        prompts_dir = path.parent / "prompts"
        targets.extend(prompts_dir / f"{name}.md" for _, name in config_mod.BUILTIN_PROMPTS)
    existing = [target for target in targets if target.exists()]
    if existing and not yes and not _confirm_overwrite(existing):
        click.echo("Aborted.")
        return
    existed = path.exists()
    prompt_paths = config_mod.init_prompts(path.parent, overwrite=True) if prompts else None
    config_mod.ensure_file(path, overwrite=True, prompt_paths=prompt_paths)
    verb = "Reset" if existed else "Created"
    click.echo(f"{verb} {path}")
    if prompt_paths:
        for dest in prompt_paths.values():
            click.echo(f"Wrote {dest}")


@config_group.command("edit")
def config_edit_cmd() -> None:
    """Open config.toml in $EDITOR (creating a starter file if missing) and validate it."""
    path = config_mod.ensure_file()
    click.edit(filename=str(path))
    try:
        config_mod.read_file(path)
    except config_mod.ConfigError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)


@config_group.command("prompt")
@click.argument("name", required=False)
def config_prompt_cmd(name: str | None) -> None:
    """Print the active commit prompt, or a named prompt (`commit`, `judge`, `split`, or a path)."""
    target = name if name is not None else load_config().prompt.value
    try:
        spec = runner.load_prompt(target)
    except runner.RunnerError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)
    click.echo(spec.text)
