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


PROMPT_KEYS = frozenset(key for key, _ in config_mod.BUILTIN_PROMPTS)
PROMPT_KEY_BY_NAME = {name: key for key, name in config_mod.BUILTIN_PROMPTS}


@config_group.command("show")
def config_show_cmd() -> None:
    """Show effective settings and where each value came from."""
    cfg = load_config()
    path = config_mod.config_path()
    status = "exists" if path.is_file() else "not created"
    click.echo(f"config:         {path} ({status})")
    rows = (
        ("backend", cfg.backend),
        ("model", cfg.model),
        ("prompt", cfg.prompt),
        ("split_prompt", cfg.split_prompt),
        ("default_action", cfg.default_action),
        ("judge_model", cfg.judge_model),
        ("judge_prompt", cfg.judge_prompt),
        ("db", cfg.db),
    )
    for name, setting in rows:
        source = (
            "built-in" if name in PROMPT_KEYS and setting.source == "default" else setting.source
        )
        click.echo(f"{name + ':':<16}{setting.value} ({source})")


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


def _prepare_prompt_edit(name: str) -> tuple[Path, str | None]:
    cfg = load_config()
    setting = cfg.prompt_setting(name)
    if setting.source == "config" and setting.value not in config_mod.PROMPT_NAMES:
        dest = Path(setting.value)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(f"{runner.load_prompt(name).text}\n", encoding="utf-8")
        return dest, None
    dest = config_mod.ensure_prompt_file(name, config_mod.config_path().parent)
    note: str | None = None
    if setting.source == "config":
        key = PROMPT_KEY_BY_NAME[name]
        note = (
            f'Note: config.toml pins {key} = "{setting.value}"; '
            f"remove that line to auto-load {dest}."
        )
    return dest, note


@config_group.command("edit")
@click.argument(
    "target",
    required=False,
    type=click.Choice(["config", "commit", "split", "judge"]),
)
def config_edit_cmd(target: str | None) -> None:
    """Open config.toml (default) or a prompt (`commit`, `split`, `judge`) in $EDITOR."""
    if target is None or target == "config":
        path = config_mod.ensure_file()
        click.edit(filename=str(path))
        try:
            config_mod.read_file(path)
        except config_mod.ConfigError as err:
            click.echo(f"gcllm: {err}", err=True)
            sys.exit(1)
        return

    dest, note = _prepare_prompt_edit(target)
    click.edit(filename=str(dest))
    try:
        runner.load_prompt(str(dest))
    except runner.RunnerError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)
    if note:
        click.echo(note, err=True)


@config_group.command("prompt")
@click.argument("name", required=False)
@click.option(
    "--builtin",
    is_flag=True,
    help="Print the bundled built-in prompt instead of the active one.",
)
def config_prompt_cmd(name: str | None, builtin: bool) -> None:
    """Print an active prompt (`commit`, `split`, `judge`) or a prompt file path."""
    if builtin:
        target = name or "commit"
        if target not in config_mod.PROMPT_NAMES:
            click.echo(
                f"gcllm: --builtin only applies to commit, split, or judge (got {target!r})",
                err=True,
            )
            sys.exit(1)
    elif name is None:
        target = load_config().prompt.value
    elif name in config_mod.PROMPT_NAMES:
        target = load_config().prompt_setting(name).value
    else:
        target = name

    try:
        spec = runner.load_prompt(target)
    except runner.RunnerError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)
    click.echo(spec.text)
