"""Command-line interface."""

import importlib
import json
import sys
from dataclasses import asdict, replace
from importlib.resources import files
from pathlib import Path

import click
from click.shell_completion import get_completion_class

from . import config as config_module
from . import daemon, evaluate, gitops, harbor, importer, logs, models, paths, session
from . import judge as judge_module
from .backends import Backend, BackendError, create
from .backends.local import LocalBackend
from .config import Config, ConfigError
from .store import Store

APP_NAME = "gcllm"
COMPLETE_VAR = f"_{APP_NAME.replace('-', '_').upper()}_COMPLETE"
SHELLS = ["bash", "zsh", "fish"]
SKILLS_DIR = Path.home() / ".claude" / "skills"
ERRORS = (
    gitops.GitError,
    BackendError,
    models.ModelError,
    ConfigError,
    LookupError,
    judge_module.RubricError,
)
SOURCES = click.Choice(["gcllm", "history", "eval"])
CHOICES = {"y": "accept", "e": "edit", "r": "regenerate", "n": "decline"}


def skill_text() -> str:
    """The agent skill shipped with the package (`SKILL.md`)."""
    return files("gcllm").joinpath("SKILL.md").read_text(encoding="utf-8")


def info(text: str) -> None:
    """Progress and status go to stderr; stdout carries only results."""
    click.echo(text, err=True)


def load_config(backend: str | None, model: str | None, base_url: str | None) -> Config:
    config = config_module.load()
    overrides = {"backend": backend, "model": model, "base_url": base_url}
    given = {key: value for key, value in overrides.items() if value is not None}
    return replace(config, generation=replace(config.generation, **given))


def generation_backend(config: Config) -> Backend:
    gen = config.generation
    return create(gen.backend, gen.model, gen.base_url, gen.api_key_env, config.server)


def ensure_model(model: str) -> Path:
    """Download a catalog model on first use, with a progress bar."""
    spec = models.resolve(model)
    if isinstance(spec, Path) or models.is_downloaded(model):
        return models.local_path(model)
    info(f"Downloading the model (one-time) to {paths.models_dir()}/")
    info(f"  {spec.url} ({spec.size / 1e6:.0f} MB)")
    with click.progressbar(length=spec.size, file=sys.stderr) as bar:
        return models.download(spec, lambda done, _total: bar.update(done - bar.pos))


def ask_user(candidate: session.Candidate) -> session.Decision:
    """Show a candidate and ask what to do with it."""
    while True:
        answer = click.prompt(
            "Commit with this message? [y]es / [e]dit / [r]egenerate / [n]o",
            type=click.Choice(list(CHOICES), case_sensitive=False),
            default="n",
            show_choices=False,
            show_default=False,
            err=True,
        )
        action = CHOICES[answer.lower()]
        if action != "edit":
            return session.Decision(action)
        edited = click.edit(candidate.message)
        if edited and edited.strip():
            return session.Decision("edit", edited.strip())
        info("The message was not changed.")


def show(candidate: session.Candidate, reasoning: bool, debug: bool) -> None:
    if candidate.truncated:
        info("! The diff was too long for the model's context: only part of it was shown.")
    if debug:
        result = candidate.result
        info(f"[{result.model}: {result.prompt_tokens} prompt tokens, {result.latency_ms} ms]")
        info(f"[raw reply] {result.text!r}")
    if reasoning and candidate.reasoning:
        info(f"\nReasoning:\n{candidate.reasoning}")
    info("\nResponse:")
    click.echo(candidate.message)
    info("")


@click.group(invoke_without_command=True, context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="gcllm")
@click.option("-y", "--yes", is_flag=True, help="Commit the first message without asking.")
@click.option("--dry-run", is_flag=True, help="Generate and print a message; do not commit.")
@click.option("--reasoning", is_flag=True, help="Let the model think first, and show it.")
@click.option("--diff", "show_diff", is_flag=True, help="Print the prompt sent to the model.")
@click.option("--debug", is_flag=True, help="Print the raw model reply and timings.")
@click.option("--backend", type=click.Choice(["local", "openai"]), help="Inference backend.")
@click.option("--model", help="Model name, .gguf path, or remote model id.")
@click.option("--base-url", help="URL of an OpenAI-compatible server (openai backend).")
@click.pass_context
def cli(
    ctx: click.Context,
    yes: bool,
    dry_run: bool,
    reasoning: bool,
    show_diff: bool,
    debug: bool,
    backend: str | None,
    model: str | None,
    base_url: str | None,
) -> None:
    """Write a commit message for the staged changes with a local model, then commit.

    Run it where you would run `git commit -m`: stage your changes, run `gcllm`, and accept,
    edit, regenerate or decline the message it proposes.
    """
    if ctx.invoked_subcommand is not None:
        return
    try:
        config = load_config(backend, model, base_url)
        repo = gitops.repo_root(Path.cwd())
        change = gitops.staged(repo)
        if config.generation.backend == "local":
            ensure_model(config.generation.model)
        added, removed = change.lines_added, change.lines_removed
        info(f"✓ Staged: {len(change.files)} file(s), +{added} -{removed}")
        info("  Generating commit message...")

        def ask(candidate: session.Candidate) -> session.Decision:
            if show_diff:
                info(candidate.prompt)
            show(candidate, reasoning, debug)
            if yes or dry_run:
                return session.Decision("accept")
            decision = ask_user(candidate)
            if decision.action == "regenerate":
                info("  Generating another message...")
            return decision

        outcome = session.run(
            repo,
            generation_backend(config),
            config,
            ask,
            session.Options(reasoning=reasoning, dry_run=dry_run),
            Store() if config.log.enabled else None,
        )
    except ERRORS as err:
        raise click.ClickException(str(err)) from err
    if outcome.commit_sha:
        subject = (outcome.message or "").splitlines()[0]
        info(f"[{outcome.commit_sha[:7]}] {subject}")
    elif outcome.outcome == "declined":
        info("Nothing committed.")


@cli.command()
@click.option("--model", help="Model to download (default: the configured one).")
def setup(model: str | None) -> None:
    """Download the local model."""
    try:
        name = model or config_module.load().generation.model
        path = ensure_model(name)
    except ERRORS as err:
        raise click.ClickException(str(err)) from err
    click.echo(path)


@cli.command()
@click.option("--model", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--ctx", "n_ctx", default=2048, show_default=True, help="Context size in tokens.")
@click.option("--threads", default=0, show_default=True, help="CPU threads (0: automatic).")
@click.option("--idle-timeout", default=300, show_default=True, help="Exit after N idle seconds.")
def serve(model: Path, n_ctx: int, threads: int, idle_timeout: int) -> None:
    """Run the model server in the foreground (gcllm normally starts it for you)."""
    daemon.serve(daemon.ServeOptions(model, n_ctx, threads, idle_timeout))


@cli.command()
def stop() -> None:
    """Stop the model server, freeing its memory now."""
    try:
        config = config_module.load()
        stopped = LocalBackend(config.generation.model, config.server).stop()
    except ERRORS as err:
        raise click.ClickException(str(err)) from err
    click.echo("Stopped." if stopped else "The server was not running.")


@cli.command(name="info")
def info_command() -> None:
    """Print the configuration, the model's location and the server's status."""
    try:
        config = config_module.load()
        gen = config.generation
        click.echo(f"config:   {paths.config_file()}")
        click.echo(f"data:     {paths.data_dir()}")
        click.echo(f"backend:  {gen.backend}")
        if gen.backend != "local":
            click.echo(f"model:    {gen.model} at {gen.base_url}")
            return
        path = models.local_path(gen.model)
        state = "downloaded" if path.is_file() else "not downloaded (run `gcllm setup`)"
        click.echo(f"model:    {path} ({state})")
        status = LocalBackend(gen.model, config.server).status() if path.is_file() else None
        running = f"running (pid {status['pid']})" if status else "not running"
        click.echo(f"server:   {running}, context {config.server.n_ctx} tokens")
        click.echo(f"log:      {daemon.log_path()}")
    except ERRORS as err:
        raise click.ClickException(str(err)) from err


@cli.command(name="import")
@click.argument("repo", type=click.Path(exists=True, file_okay=False, path_type=Path), default=".")
@click.option("--author", help="Only commits by this author (default: your git user.email).")
@click.option("--all-authors", is_flag=True, help="Import commits by every author.")
@click.option("-n", "--limit", default=200, show_default=True, help="Newest N commits.")
@click.option("--since", help="Only commits after this date (as git log --since).")
def import_command(
    repo: Path, author: str | None, all_authors: bool, limit: int, since: str | None
) -> None:
    """Record REPO's existing commits as turns, with the messages people wrote."""
    try:
        root = gitops.repo_root(repo)
        who = None if all_authors else author or gitops.user_email(root)
        options = importer.ImportOptions(author=who, limit=limit, since=since)
        report = importer.import_history(root, Store(), config_module.load(), options)
    except ERRORS as err:
        raise click.ClickException(str(err)) from err
    info(f"Commits by {who or 'every author'} in {root.name}:")
    click.echo(
        f"imported {report.imported}, already known {report.already_known}, "
        f"too large {report.too_large}, empty {report.empty}"
    )


def judge_backend(config: Config) -> Backend:
    """The judge's backend. A local judge gets its own short-lived server."""
    settings = config.judge
    server = replace(config.server, n_ctx=settings.n_ctx, idle_timeout=60)
    return create(settings.backend, settings.model, settings.base_url, settings.api_key_env, server)


def stop_local(backend: Backend) -> None:
    if isinstance(backend, LocalBackend):
        backend.stop()


@cli.command(name="judge")
@click.option("-n", "--limit", type=int, help="Label at most N messages.")
@click.option("--source", type=SOURCES, help="Only this source.")
@click.option(
    "--rubric",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Rubric file in Rewardkit's judge format (default: the built-in commit rubric).",
)
@click.option("--backend", type=click.Choice(["local", "openai"]), help="Judge backend.")
@click.option("--model", help="Judge model.")
@click.option("--base-url", help="URL of an OpenAI-compatible server (openai backend).")
@click.option("--samples", type=int, help="Judge calls per message (the median is kept).")
def judge_command(
    limit: int | None,
    source: str | None,
    rubric: Path | None,
    backend: str | None,
    model: str | None,
    base_url: str | None,
    samples: int | None,
) -> None:
    """Label logged turns with an LLM judge. Turns already labelled are skipped."""
    try:
        config = config_module.load()
        given = {"backend": backend, "model": model, "base_url": base_url, "samples": samples}
        settings = replace(config.judge, **{k: v for k, v in given.items() if v is not None})
        config = replace(config, judge=settings)
        loaded = judge_module.load_rubric(rubric)
        store = Store()
        judge = judge_backend(config)
        turns = logs.select(store.turns(), source)
        todo, skipped = judge_module.pending(turns, store.labels(), loaded, judge.model)
        todo = todo[:limit] if limit is not None else todo
        if not todo:
            click.echo(f"labelled 0, failed 0, already labelled {skipped}")
            return
        if settings.backend == "local":
            ensure_model(settings.model)
            stop_local(generation_backend(config))  # one model in memory at a time
        options = judge_module.Options(settings.samples, settings.max_tokens)
        labelled = failed = 0
        try:
            for index, graded in enumerate(judge_module.run(judge, loaded, todo, options), 1):
                where = f"[{index}/{len(todo)}] {graded.turn.turn_id[:8]}"
                if graded.label is None:
                    failed += 1
                    info(f"{where} failed: {graded.error}")
                    continue
                store.append_label(graded.label)
                labelled += 1
                subject = dict(judge_module.targets(graded.turn))[graded.target].splitlines()[0]
                info(f"{where} {graded.label['score']:.2f}  {subject}")
        finally:
            stop_local(judge)
    except ERRORS as err:
        raise click.ClickException(str(err)) from err
    click.echo(f"labelled {labelled}, failed {failed}, already labelled {skipped}")


@cli.command(name="eval")
@click.option("-n", "--limit", type=int, help="Generate for at most N changes.")
@click.option("--source", type=click.Choice(["gcllm", "history"]), help="Only this source.")
@click.option("--backend", type=click.Choice(["local", "openai"]), help="Inference backend.")
@click.option("--model", help="Model name, .gguf path, or remote model id.")
@click.option("--base-url", help="URL of an OpenAI-compatible server (openai backend).")
def eval_command(
    limit: int | None,
    source: str | None,
    backend: str | None,
    model: str | None,
    base_url: str | None,
) -> None:
    """Generate a message for each committed change in the log, without committing.

    Changes this model and prompt already have a candidate for are skipped. Grade the new
    candidates with `gcllm judge --source eval` and compare them with `gcllm report`.
    """
    try:
        config = load_config(backend, model, base_url)
        store = Store()
        generator = generation_backend(config)
        todo, skipped = evaluate.pending(store.turns(), generator.model, source)
        todo = todo[:limit] if limit is not None else todo
        if todo and config.generation.backend == "local":
            ensure_model(config.generation.model)
        generated = failed = 0
        try:
            for index, made in enumerate(evaluate.run(generator, config.generation, todo), 1):
                where = f"[{index}/{len(todo)}] {made.reference.turn_id[:8]}"
                if made.turn is None:
                    failed += 1
                    info(f"{where} failed: {made.error}")
                    continue
                store.append_turn(made.turn)
                generated += 1
                info(f"{where} {made.turn.message.splitlines()[0]}")
        finally:
            if todo:
                stop_local(generator)  # a batch job: return the model's memory when done
    except ERRORS as err:
        raise click.ClickException(str(err)) from err
    click.echo(f"generated {generated}, failed {failed}, already done {skipped}")


@cli.command()
@click.option(
    "--csv",
    "csv_file",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Also write one row per judged message to this CSV file.",
)
def report(csv_file: Path | None) -> None:
    """Compare judge scores across kinds of message (accepted, edited, by hand, ...) and models."""
    try:
        module = importlib.import_module("gcllm.report")
    except ImportError as err:
        hint = "the report needs polars: install it with `uv tool install 'gcllm[report]'`"
        raise click.ClickException(hint) from err
    store = Store()
    judged = module.frame(store.turns(), store.labels())
    if judged.is_empty():
        raise click.ClickException("no judged messages yet: run `gcllm judge` first")
    if csv_file:
        judged.write_csv(csv_file)
    click.echo(module.render(module.summary(judged)))


@cli.group(name="export")
def export_group() -> None:
    """Export the log as a dataset."""


@export_group.command(name="harbor")
@click.argument("out", type=click.Path(file_okay=False, path_type=Path))
@click.option("--org", default="gcllm", show_default=True, help="Organization in task names.")
@click.option("--repo", "repos", multiple=True, help="Only this repository (repeatable).")
@click.option("--exclude-repo", "exclude_repos", multiple=True, help="Not this repository.")
@click.option("--source", type=click.Choice(["gcllm", "history"]), help="Only this source.")
@click.option("--min-score", type=float, help="Only changes whose message scored at least this.")
@click.option("--allow-secrets", is_flag=True, help="Keep changes that may hold a credential.")
@click.option("--no-judge", is_flag=True, help="Grade tasks by the deterministic checks only.")
@click.option(
    "--rubric",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Rubric for the tasks' judge (default: the built-in commit rubric).",
)
def export_harbor(
    out: Path,
    org: str,
    repos: tuple[str, ...],
    exclude_repos: tuple[str, ...],
    source: str | None,
    min_score: float | None,
    allow_secrets: bool,
    no_judge: bool,
    rubric: Path | None,
) -> None:
    """Write a Harbor dataset to OUT: one task per committed change.

    Each task rebuilds the files the change touched, stages the change, and asks an agent to
    commit it. Run it with `harbor run -p OUT -a AGENT -m MODEL`.
    """
    options = harbor.Options(
        org, repos, exclude_repos, source, min_score, allow_secrets, judge=not no_judge
    )
    try:
        report = harbor.export(Store(), out, judge_module.load_rubric(rubric), options)
    except ERRORS as err:
        raise click.ClickException(str(err)) from err
    for reason, count in sorted(report.skipped.items()):
        info(f"skipped {count}: {reason}")
    click.echo(f"exported {len(report.exported)} task(s) to {out}")


@cli.group(name="logs")
def logs_group() -> None:
    """Inspect the recorded turns."""


@logs_group.command(name="list")
@click.option("-n", "--limit", default=20, show_default=True, help="Newest N turns.")
@click.option("--source", type=SOURCES, help="Only this source.")
@click.option("--outcome", help="Only this outcome (accepted, edited, declined, human, ...).")
def logs_list(limit: int, source: str | None, outcome: str | None) -> None:
    """List the newest turns, oldest first."""
    for turn in logs.select(Store().turns(), source, outcome)[-limit:]:
        click.echo(logs.line(turn))


@logs_group.command(name="show")
@click.argument("turn_id")
def logs_show(turn_id: str) -> None:
    """Print one turn and its judge labels as JSON (TURN_ID may be a prefix)."""
    store = Store()
    try:
        turn = logs.find(store.turns(), turn_id)
    except ERRORS as err:
        raise click.ClickException(str(err)) from err
    labels = [label for label in store.labels() if label["turn_id"] == turn.turn_id]
    click.echo(json.dumps({**asdict(turn), "labels": labels}, indent=2, ensure_ascii=False))


@logs_group.command(name="stats")
def logs_stats() -> None:
    """Print counts, acceptance and edit rates, and latency."""
    store = Store()
    summary = logs.stats(store.turns(), {label["turn_id"] for label in store.labels()})

    def rate(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.0%}"

    click.echo(f"turns:           {summary.turns} ({summary.labelled} labelled)")
    click.echo(f"by source:       {summary.by_source}")
    click.echo(f"by outcome:      {summary.by_outcome}")
    click.echo(f"accepted as is:  {rate(summary.acceptance_rate)}")
    click.echo(f"edited:          {rate(summary.edit_rate)}")
    click.echo(f"median latency:  {summary.median_latency_ms} ms")
    click.echo(f"truncated diffs: {summary.truncated}")


@cli.command()
@click.argument("shell", type=click.Choice(SHELLS))
def completion(shell: str) -> None:
    """Print the shell completion script for SHELL.

    \b
    bash:  eval "$(gcllm completion bash)"     # in ~/.bashrc
    zsh:   eval "$(gcllm completion zsh)"      # in ~/.zshrc
    fish:  gcllm completion fish \
             > ~/.config/fish/completions/gcllm.fish
    """
    comp_cls = get_completion_class(shell)
    assert comp_cls is not None  # SHELLS only lists shells that click supports
    click.echo(comp_cls(cli, {}, APP_NAME, COMPLETE_VAR).source())


@cli.command()
@click.option(
    "--install",
    is_flag=True,
    help="Write SKILL.md to <skills-dir>/gcllm/ instead of printing it.",
)
@click.option(
    "--skills-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=SKILLS_DIR,
    show_default="~/.claude/skills",
    help="Skills directory used by --install (e.g. .claude/skills for a project).",
)
def skill(install: bool, skills_dir: Path) -> None:
    """Print the agent skill (SKILL.md) that documents this CLI."""
    text = skill_text()
    if not install:
        click.echo(text, nl=False)
        return
    path = skills_dir / APP_NAME / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    click.echo(f"Installed {path}", err=True)


def main() -> None:
    cli(prog_name=APP_NAME)
