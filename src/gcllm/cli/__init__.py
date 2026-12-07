"""Command-line interface for gcllm."""

import io
import os
import stat
import sys
from importlib.resources import files
from pathlib import Path
from typing import TextIO

import click
from click.shell_completion import get_completion_class

from .. import config as config_mod
from .. import db as db_mod
from .. import evals as evals_mod
from .. import git, runner
from .. import split as split_mod
from ._common import effective_db, load_config
from .config import config_group
from .evals import evals_group

COMPLETE_VAR = "_GCLLM_COMPLETE"
SHELLS = ("bash", "zsh", "fish")
SKILLS_DIR = Path.home() / ".claude" / "skills"


def _confirm_and_commit(
    root: Path, draft: str, *, default_action: str = config_mod.DEFAULT_ACTION
) -> git.CommitOutcome:
    click.echo(f"\n{draft}\n")
    choice = click.prompt(
        "Commit? [y]es / [e]dit / [n]o / [a]bort",
        type=click.Choice(["y", "e", "n", "a"], case_sensitive=False),
        default=default_action,
        show_choices=False,
    ).lower()
    if choice in {"n", "a"}:
        return git.CommitOutcome(committed=False, sha=None, message=None)
    return git.commit(root, draft, edit=(choice == "e"))


def _log_live_outcome(
    db_path: Path,
    change: git.StagedChange,
    outcome: git.CommitOutcome,
    *,
    model: str,
    prompt: runner.PromptSpec,
    gen: runner.Generation,
) -> None:
    status = "aborted"
    if outcome.committed:
        status = "accepted" if outcome.message == gen.text else "edited"
    with db_mod.Database(db_path) as database:
        commit_id = database.insert_commit(
            source="live",
            repo=change.repo,
            sha=outcome.sha,
            diff_stat=change.diff_stat,
            diff=change.diff,
            human_message=outcome.message,
        )
        if commit_id is not None:
            run_id = database.insert_run(
                commit_id=commit_id,
                model=model,
                prompt_name=prompt.name,
                prompt_sha=prompt.sha,
                draft=gen.text,
                latency_ms=gen.latency_ms,
                outcome=status,
            )
            evals_mod.record_rule_grade(database, run_id, gen.text)


@click.group(invoke_without_command=True, context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="gcllm")
@click.option(
    "-m",
    "--model",
    help="Model spec (`llm`, `claude[:MODEL]`, `agy[:MODEL]`; or $GCLLM_MODEL / config.toml).",
)
@click.option("-p", "--prompt", "prompt_name", help="Prompt name or .md path.")
@click.option("--no-log", is_flag=True, help="Do not record this commit in the SQLite database.")
@click.option("--db", "db_path", type=click.Path(path_type=Path), help="SQLite DB path override.")
@click.pass_context
def cli(
    ctx: click.Context,
    model: str | None,
    prompt_name: str | None,
    no_log: bool,
    db_path: Path | None,
) -> None:
    """Draft a commit message, confirm or edit, commit, and log the outcome."""
    ctx.ensure_object(dict)
    ctx.obj["db_path"] = db_path
    if ctx.invoked_subcommand is not None:
        return
    cfg = load_config()
    try:
        chosen_model = runner.qualify_model(model or cfg.model.value, cfg.default_backend)
        prompt = runner.load_prompt(prompt_name or cfg.prompt.value)
        root = git.repo_root(Path.cwd())
        change = git.staged_change(root)
        gen = runner.generate_commit(change.prompt_input, chosen_model, prompt)
    except (git.GitError, runner.RunnerError) as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)

    outcome = _confirm_and_commit(root, gen.text, default_action=cfg.default_action.value)
    if not no_log:
        _log_live_outcome(
            effective_db(ctx, cfg),
            change,
            outcome,
            model=chosen_model,
            prompt=prompt,
            gen=gen,
        )


cli.add_command(evals_group)
cli.add_command(config_group)


def _is_char_device(stream: TextIO) -> bool:
    try:
        return stat.S_ISCHR(os.fstat(stream.fileno()).st_mode)
    except (AttributeError, OSError, io.UnsupportedOperation, ValueError):
        return False


def _read_piped_stdin() -> str | None:
    if sys.stdin.isatty() or _is_char_device(sys.stdin):
        return None
    return sys.stdin.read()


def _draft_input() -> str:
    piped = _read_piped_stdin()
    if piped is not None:
        return git.prepare_piped_diff(piped)
    root = git.repo_root(Path.cwd())
    return git.staged_change(root).prompt_input


@cli.command("draft")
@click.option(
    "-m",
    "--model",
    help="Model spec (`llm`, `claude[:MODEL]`, `agy[:MODEL]`; or $GCLLM_MODEL / config.toml).",
)
@click.option("-p", "--prompt", "prompt_name", help="Prompt name or .md path.")
def draft_cmd(model: str | None, prompt_name: str | None) -> None:
    """Draft a commit message to stdout from piped stdin or staged changes."""
    cfg = load_config()
    try:
        chosen_model = runner.qualify_model(model or cfg.model.value, cfg.default_backend)
        prompt = runner.load_prompt(prompt_name or cfg.prompt.value)
        diff_input = _draft_input()
        gen = runner.generate_commit(diff_input, chosen_model, prompt)
    except (git.GitError, runner.RunnerError) as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)
    click.echo(gen.text)


def _echo_split_plan(plan: split_mod.SplitPlan) -> None:
    count = len(plan.commits)
    noun = "commit" if count == 1 else "commits"
    click.echo(f"\nProposed split ({count} {noun}, {plan.latency_ms} ms):\n")
    for idx, item in enumerate(plan.commits, start=1):
        click.echo(f"{idx}. {item.message}")
        for path in item.files:
            click.echo(f"   - {path}")
        if item.rationale:
            click.echo(f"   Why: {item.rationale}")
        click.echo()
    for warning in plan.warnings:
        click.echo(f"Warning: {warning}", err=True)


def _echo_created_commit(outcome: git.CommitOutcome) -> None:
    short_sha = (outcome.sha or "")[:7]
    click.echo(f"Created {short_sha} {outcome.message}")


@cli.command("split")
@click.option(
    "-m",
    "--model",
    help="Model spec (`llm`, `claude[:MODEL]`, `agy[:MODEL]`; or $GCLLM_MODEL / config.toml).",
)
@click.option("-p", "--prompt", "prompt_name", help="Split prompt name or .md path.")
@click.option("--dry-run", is_flag=True, help="Print the proposed split plan without committing.")
@click.option("-y", "--yes", is_flag=True, help="Create commits without confirmation prompt.")
def split_cmd(model: str | None, prompt_name: str | None, dry_run: bool, yes: bool) -> None:
    """Group working-tree changes into sensible atomic commits."""
    cfg = load_config()
    try:
        chosen_model = runner.qualify_model(model or cfg.model.value, cfg.default_backend)
        prompt = runner.load_prompt(prompt_name or cfg.split_prompt.value)
        root = git.repo_root(Path.cwd())
        changes = git.working_tree_changes(root)
        plan = split_mod.plan_split(changes, chosen_model, prompt)
    except (git.GitError, runner.RunnerError, split_mod.SplitError) as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)

    _echo_split_plan(plan)
    if dry_run:
        return
    if not yes and not click.confirm(f"Create {len(plan.commits)} commit(s)?", default=False):
        click.echo("Aborted.")
        return

    try:
        split_mod.execute_plan(root, plan, changes, on_commit=_echo_created_commit)
    except git.GitError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)


@cli.command("completions")
@click.argument("shell", type=click.Choice(SHELLS))
def completions_cmd(shell: str) -> None:
    """Print shell completion script for bash, zsh, or fish."""
    comp_cls = get_completion_class(shell)
    assert comp_cls is not None
    click.echo(comp_cls(cli, {}, "gcllm", COMPLETE_VAR).source(), nl=False)


@cli.command("skill")
@click.option("--install", is_flag=True, help="Install SKILL.md into ~/.claude/skills/gcllm/.")
@click.option("--skills-dir", type=click.Path(path_type=Path), default=SKILLS_DIR)
def skill_cmd(install: bool, skills_dir: Path) -> None:
    """Print (or install) the agent skill guide for gcllm."""
    text = files("gcllm").joinpath("SKILL.md").read_text(encoding="utf-8")
    if not install:
        click.echo(text, nl=False)
        return
    target = skills_dir / "gcllm" / "SKILL.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    click.echo(f"Installed {target}")


def main() -> None:
    cli()
