"""Command-line interface: the commit flow, and the groups for settings, prompts and logs."""

import json
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

import click
from click.shell_completion import get_completion_class

from . import cli_support as support
from . import config as config_module
from . import daemon, gitops, logs, models, paths, session, speed
from . import prompt as prompt_module
from .backends.local import LocalBackend
from .cli_evals import evals
from .cli_support import APP_NAME, BACKENDS, info, reported
from .config import Config
from .store import Store

COMPLETE_VAR = f"_{APP_NAME.replace('-', '_').upper()}_COMPLETE"
SHELLS = ["bash", "zsh", "fish"]
SKILLS_DIR = Path.home() / ".claude" / "skills"
SOURCES = click.Choice(["gcllm", "history", "eval"])
CHOICES = {"y": "accept", "e": "edit", "r": "regenerate", "n": "decline"}
NEW_CONFIG = "# gcllm settings. `gcllm config show` prints every setting and its value.\n"


def skill_text() -> str:
    """The agent skill shipped with the package (`SKILL.md`)."""
    return files("gcllm").joinpath("SKILL.md").read_text(encoding="utf-8")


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
    result = candidate.result
    if candidate.full_prompt:
        info("! Only part of the diff was shown to the model, to answer in time.")
    elif candidate.truncated:
        info("! The diff was too long for the model's context: only part of it was shown.")
    if debug:
        info(f"[{result.model}: {result.prompt_tokens} prompt tokens, {result.latency_ms} ms]")
        info(f"[raw reply] {result.text!r}")
    if reasoning and candidate.reasoning:
        info(f"\nReasoning:\n{candidate.reasoning}")
    info(f"\nResponse ({result.latency_ms / 1000:.1f} s):")
    click.echo(candidate.message)
    info("")


@click.group(invoke_without_command=True, context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="gcllm")
@click.option("-y", "--yes", is_flag=True, help="Commit the first message without asking.")
@click.option("--dry-run", is_flag=True, help="Generate and print a message; do not commit.")
@click.option("--reasoning", is_flag=True, help="Let the model think first, and show it.")
@click.option("--diff", "show_diff", is_flag=True, help="Print the prompt sent to the model.")
@click.option("--debug", is_flag=True, help="Print the raw model reply and timings.")
@click.option("--backend", type=BACKENDS, help="Inference backend.")
@click.option("--model", help="Model name, .gguf path, or remote model id.")
@click.option("--base-url", help="URL of an OpenAI-compatible server (openai backend).")
@click.option("--prompt", "prompt_name", help="Prompt version, or the path of a .md file.")
@click.option("--max-seconds", type=float, help="Time limit the diff is cut for (0: none).")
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
    prompt_name: str | None,
    max_seconds: float | None,
) -> None:
    """Write a commit message for the staged changes with a local model, then commit.

    Run it where you would run `git commit -m`: stage your changes, run `gcllm`, and accept,
    edit, regenerate or decline the message it proposes. Options given here apply to this
    commit only; `gcllm config` changes them for good.
    """
    if ctx.invoked_subcommand is not None:
        return
    with reported():
        config = support.load_config(
            backend=backend,
            model=model,
            base_url=base_url,
            prompt=prompt_name,
            max_seconds=max_seconds,
        )
        repo = gitops.repo_root(Path.cwd())
        change = gitops.staged(repo)
        if config.generation.backend == "local":
            support.ensure_model(config.generation.model)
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

        generator = support.generation_backend(config)
        if config.generation.max_seconds > 0 and not reasoning:
            support.calibrate(generator)
        outcome = session.run(
            repo,
            generator,
            config,
            ask,
            session.Options(reasoning=reasoning, dry_run=dry_run),
            Store() if config.log.enabled else None,
        )
    if outcome.commit_sha:
        subject = (outcome.message or "").splitlines()[0]
        info(f"[{outcome.commit_sha[:7]}] {subject}")
    elif outcome.outcome == "declined":
        info("Nothing committed.")


cli.add_command(evals)


@cli.group(name="config")
def config_group() -> None:
    """Show and change the settings.

    Which model writes the messages, how long it may take, the prompt, the judge, what is
    logged: `gcllm config show` lists every setting.
    """


def _state(config: Config) -> list[str]:
    """Where things are and what is running, as the lines above the settings."""
    gen = config.generation
    made = "" if paths.config_file().exists() else " (not created: these are the defaults)"
    lines = [f"config:  {paths.config_file()}{made}", f"data:    {paths.data_dir()}"]
    chosen = "" if gen.prompt else " (the one that suits this model)"
    lines.append(f"prompt:  {gen.prompt_name}{chosen}")
    if gen.backend != "local":
        return [*lines, f"model:   {gen.model} at {gen.base_url}"]
    path = models.local_path(gen.model)
    state = "downloaded" if path.is_file() else f"not downloaded: `gcllm models pull {gen.model}`"
    lines.append(f"model:   {path} ({state})")
    backend = LocalBackend(gen.model, config.server)
    status = backend.status() if path.is_file() else None
    running = f"running (pid {status['pid']})" if status else "not running"
    lines.append(f"server:  {running}, log in {daemon.log_path()}")
    known = speed.load(gen.model)
    lines.append(
        f"speed:   reads {known.prompt_tps:.0f} and writes {known.gen_tps:.0f} tokens a second, "
        f"starts in {known.start_s:.1f} s"
    )
    if gen.max_seconds > 0:
        warm = speed.prompt_tokens(gen.max_seconds, known, cold=False)
        cold = speed.prompt_tokens(gen.max_seconds, known, cold=True)
        lines.append(
            f"budget:  {gen.max_seconds:g} s allows a prompt of {warm} tokens "
            f"({cold} when the server has to start)"
        )
    return lines


@config_group.command(name="show")
def config_show() -> None:
    """Print every setting with its current value, as TOML, and the state of the model."""
    with reported():
        config = config_module.load()
        for line in _state(config):
            click.echo(f"# {line}")
        click.echo()
        click.echo(config_module.dumps(config), nl=False)


def _set(key: str, value: str) -> Path:
    """Write one setting to config.toml, which is created if needed."""
    path = paths.config_file()
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    made = config_module.set_value(text, key, value)
    if key == "generation.prompt" and value:
        prompt_module.load(value)  # refuse a prompt that does not exist
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(made, encoding="utf-8")
    return path


@config_group.command(name="set")
@click.argument("key")
@click.argument("value")
def config_set(key: str, value: str) -> None:
    """Set KEY (as `section.name`, e.g. generation.model) to VALUE in config.toml.

    The file is rewritten: comments you added by hand are not kept.
    """
    with reported():
        path = _set(key, value)
    info(f"{key} = {value} in {path}")


@config_group.command(name="edit")
def config_edit() -> None:
    """Open config.toml in your editor, and check it afterwards."""
    path = paths.config_file()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(NEW_CONFIG, encoding="utf-8")
    click.edit(filename=str(path))
    with reported():
        config_module.load()


@config_group.command(name="path")
def config_path() -> None:
    """Print where config.toml is."""
    click.echo(paths.config_file())


@cli.group(name="prompts")
def prompts_group() -> None:
    """See, write and choose the instructions the model gets.

    A prompt says what a commit message should look like. gcllm ships a few; your own are
    Markdown files in the `prompts` directory next to config.toml. Choose one with
    `gcllm config set generation.prompt NAME`, or `--prompt NAME` for one commit.
    """


@prompts_group.command(name="list")
def prompts_list() -> None:
    """List gcllm's prompts and yours, and which one is in use."""
    with reported():
        gen = config_module.load().generation
    kinds = [("built in", prompt_module.versions()), ("yours", prompt_module.own())]
    for kind, names in kinds:
        for name in names:
            chosen = "" if gen.prompt else " (the default for this model)"
            used = f"in use{chosen}" if name == gen.prompt_name else ""
            click.echo(f"{name:<18} {kind:<9} {used}".rstrip())


@prompts_group.command(name="show")
@click.argument("name", required=False)
def prompts_show(name: str | None) -> None:
    """Print the prompt NAME (default: the one in use)."""
    with reported():
        click.echo(prompt_module.load(name or config_module.load().generation.prompt_name)[1])


@prompts_group.command(name="edit")
@click.argument("name")
@click.option("--from", "source", help="Prompt a new one starts from (default: the one in use).")
@click.option("--use", is_flag=True, help="Also make it the prompt for commit messages.")
def prompts_edit(name: str, source: str | None, use: bool) -> None:
    """Write or change your own prompt NAME, in your editor.

    A new one starts as a copy of the prompt in use, or of the one `--from` names. An edited
    prompt is logged as a new version (NAME@hash), so `gcllm evals report` keeps
    the messages of each wording apart.
    """
    with reported():
        gen = config_module.load().generation
        path, created = prompt_module.create(name, source or gen.prompt_name)
        if created:
            info(f"Created {path}")
        click.edit(filename=str(path))
        version = prompt_module.load(name)[0]
        if use:
            _set("generation.prompt", name)
    in_use = use or gen.prompt == name
    hint = "" if in_use else f": use it with `gcllm config set generation.prompt {name}`"
    info(f"{version}{' is in use' if in_use else hint}")


@cli.group(name="models")
def models_group() -> None:
    """List and download the local models."""


def _roles(config: Config, name: str) -> str:
    uses = {"generation": config.generation, "judge": config.judge}
    return ", ".join(role for role, s in uses.items() if s.backend == "local" and s.model == name)


@models_group.command(name="list")
def models_list() -> None:
    """List the models gcllm can download, and which are in use.

    Choose one with `gcllm config set generation.model NAME` (or `judge.model`). Any other
    GGUF file works too: give its path instead of a name.
    """
    with reported():
        config = config_module.load()
    for name, spec in models.CATALOG.items():
        state = "downloaded" if models.is_downloaded(name) else "not downloaded"
        line = f"{name:<12} {spec.size / 1e6:>5.0f} MB  {state:<15} {_roles(config, name)}"
        click.echo(line.rstrip())


@models_group.command(name="pull")
@click.argument("name", required=False)
def models_pull(name: str | None) -> None:
    """Download the model NAME (default: the one configured for commit messages)."""
    with reported():
        path = support.ensure_model(name or config_module.load().generation.model)
    click.echo(path)


@cli.command(hidden=True)
@click.option("--model", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--ctx", "n_ctx", default=2048, show_default=True, help="Context size in tokens.")
@click.option("--threads", default=0, show_default=True, help="CPU threads (0: automatic).")
@click.option("--idle-timeout", default=1800, show_default=True, help="Exit after N idle seconds.")
def serve(model: Path, n_ctx: int, threads: int, idle_timeout: int) -> None:
    """Run the model server in the foreground (gcllm normally starts it for you)."""
    daemon.serve(daemon.ServeOptions(model, n_ctx, threads, idle_timeout))


@cli.command()
def stop() -> None:
    """Stop the model server, freeing its memory now."""
    with reported():
        config = config_module.load()
        stopped = LocalBackend(config.generation.model, config.server).stop()
    click.echo("Stopped." if stopped else "The server was not running.")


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
    with reported():
        turn = logs.find(store.turns(), turn_id)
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
def completions(shell: str) -> None:
    """Print the shell completion script for SHELL.

    \b
    bash:  eval "$(gcllm completions bash)"     # in ~/.bashrc
    zsh:   eval "$(gcllm completions zsh)"      # in ~/.zshrc
    fish:  gcllm completions fish \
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
