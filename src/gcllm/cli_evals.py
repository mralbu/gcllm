"""`gcllm evals`: build a labelled dataset from your commits and compare models on it."""

import importlib
from dataclasses import replace
from pathlib import Path

import click

from . import cli_support as support
from . import config as config_module
from . import dataset, evaluate, gitops, harbor, importer, judge
from .cli_support import BACKENDS, info, reported
from .store import Store

COMMITTED_SOURCES = click.Choice(["gcllm", "history"])
RUBRIC_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.group(name="evals")
def evals() -> None:
    """Compare models on your own commits.

    Build a labelled dataset from the commits you made, then see how models, prompts and
    time limits do on it:

    \b
    gcllm evals import REPO...   record commits you already made
    gcllm evals run              generate a candidate for each committed change
    gcllm evals label            grade every message with the LLM judge
    gcllm evals report           compare the scores
    gcllm evals export OUT       write the dataset (JSON lines, or Harbor tasks)
    """


@evals.command(name="import")
@click.argument("repos", nargs=-1, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--author", help="Only commits by this author (default: your git user.email).")
@click.option("--all-authors", is_flag=True, help="Import commits by every author.")
@click.option("-n", "--limit", default=200, show_default=True, help="Newest N commits per REPO.")
@click.option("--since", help="Only commits after this date (as git log --since).")
def import_command(
    repos: tuple[Path, ...], author: str | None, all_authors: bool, limit: int, since: str | None
) -> None:
    """Record existing commits as turns.

    Each REPO's commits (default: the repository you are in) are logged with the messages
    you wrote for them.
    """
    with reported():
        config, store = config_module.load(), Store()
        for repo in repos or (Path(),):
            root = gitops.repo_root(repo)
            who = None if all_authors else author or gitops.user_email(root)
            options = importer.ImportOptions(author=who, limit=limit, since=since)
            report = importer.import_history(root, store, config, options)
            info(f"Commits by {who or 'every author'} in {root.name}:")
            click.echo(
                f"imported {report.imported}, already known {report.already_known}, "
                f"too large {report.too_large}, empty {report.empty}"
            )


@evals.command(name="run")
@click.option("-n", "--limit", type=int, help="Generate for at most N changes.")
@click.option("--source", type=COMMITTED_SOURCES, help="Only changes from this source.")
@click.option("--backend", type=BACKENDS, help="Inference backend.")
@click.option("--model", help="Model name, .gguf path, or remote model id.")
@click.option("--base-url", help="URL of an OpenAI-compatible server (openai backend).")
@click.option("--prompt", help="Prompt version, or the path of a .md file with your own.")
@click.option("--max-seconds", type=float, help="Time limit the diff is cut for (0: none).")
def run_command(
    limit: int | None,
    source: str | None,
    backend: str | None,
    model: str | None,
    base_url: str | None,
    prompt: str | None,
    max_seconds: float | None,
) -> None:
    """Generate a candidate for each change.

    Every committed change in the log gets a message from the model; nothing is committed.
    Run it once per model, prompt or time limit you want to compare: changes that already
    have a candidate from the same three are skipped.
    """
    with reported():
        config = support.load_config(
            backend=backend, model=model, base_url=base_url, prompt=prompt, max_seconds=max_seconds
        )
        store = Store()
        generator = support.generation_backend(config)
        wanted = evaluate.variant(generator, config.generation)
        todo, skipped = evaluate.pending(store.turns(), wanted, source)
        todo = todo[:limit] if limit is not None else todo
        if todo and config.generation.backend == "local":
            support.ensure_model(config.generation.model)
            if config.generation.max_seconds > 0:
                support.calibrate(generator)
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
                support.stop_local(generator)  # a batch job: return the model's memory when done
    click.echo(f"generated {generated}, failed {failed}, already done {skipped}")


@evals.command(name="label")
@click.option("-n", "--limit", type=int, help="Label at most N messages.")
@click.option("--source", type=click.Choice(["gcllm", "history", "eval"]), help="Only this source.")
@click.option(
    "--rubric",
    type=RUBRIC_FILE,
    help="Rubric file in Rewardkit's judge format, instead of the built-in ones.",
)
@click.option("--backend", type=BACKENDS, help="Judge backend.")
@click.option("--model", help="Judge model.")
@click.option("--base-url", help="URL of an OpenAI-compatible server (openai backend).")
@click.option("--samples", type=int, help="Judge calls per message (the median is kept).")
def label_command(
    limit: int | None,
    source: str | None,
    rubric: Path | None,
    backend: str | None,
    model: str | None,
    base_url: str | None,
    samples: int | None,
) -> None:
    """Grade logged messages with the judge.

    Messages already graded are skipped. A message that was committed is graded on its own.
    Any other message for a committed change (a rejected proposal, a draft you edited, an
    `evals run` candidate) is graded against the message that was committed.
    """
    with reported():
        config = config_module.load()
        given = {"backend": backend, "model": model, "base_url": base_url, "samples": samples}
        settings = replace(config.judge, **{k: v for k, v in given.items() if v is not None})
        config = replace(config, judge=settings)
        store = Store()
        grader = support.judge_backend(config)
        jobs = judge.jobs(store.turns(), judge.load_rubrics(rubric))
        jobs = [job for job in jobs if source is None or job.turn.source == source]
        todo, skipped = judge.pending(jobs, store.labels(), grader.model)
        todo = todo[:limit] if limit is not None else todo
        if not todo:
            click.echo(f"labelled 0, failed 0, already labelled {skipped}")
            return
        if settings.backend == "local":
            support.ensure_model(settings.model)
            # One model in memory at a time.
            support.stop_local(support.generation_backend(config))
        options = judge.Options(settings.samples, settings.max_tokens)
        labelled = failed = 0
        try:
            for index, graded in enumerate(judge.run(grader, todo, options), 1):
                where = f"[{index}/{len(todo)}] {graded.job.turn.turn_id[:8]}"
                if graded.label is None:
                    failed += 1
                    info(f"{where} failed: {graded.error}")
                    continue
                store.append_label(graded.label)
                labelled += 1
                info(f"{where} {graded.label['score']:.2f}  {graded.job.message.splitlines()[0]}")
        finally:
            support.stop_local(grader)
    click.echo(f"labelled {labelled}, failed {failed}, already labelled {skipped}")


@evals.command(name="report")
@click.option(
    "--csv",
    "csv_file",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Also write one row per graded message to this CSV file.",
)
def report_command(csv_file: Path | None) -> None:
    """Compare the judge's scores.

    One row per kind of message (accepted, edited, written by hand, eval candidate, ...),
    model, prompt and time limit.
    """
    try:
        module = importlib.import_module("gcllm.report")
    except ImportError as err:
        hint = "the report needs polars: install it with `uv tool install 'gcllm[report]'`"
        raise click.ClickException(hint) from err
    store = Store()
    judged = module.frame(store.turns(), store.labels())
    if judged.is_empty():
        raise click.ClickException("no graded messages yet: run `gcllm evals label` first")
    if csv_file:
        judged.write_csv(csv_file)
    click.echo(module.render(module.summary(judged)))


@evals.command(name="export")
@click.argument("out", type=click.Path(path_type=Path))
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["jsonl", "harbor"]),
    default="jsonl",
    show_default=True,
    help="jsonl: one record per change in the file OUT. harbor: one task per change under OUT.",
)
@click.option("--repo", "repos", multiple=True, help="Only this repository (repeatable).")
@click.option("--exclude-repo", "exclude_repos", multiple=True, help="Not this repository.")
@click.option("--source", type=COMMITTED_SOURCES, help="Only changes from this source.")
@click.option("--min-score", type=float, help="Only changes whose message scored at least this.")
@click.option("--allow-secrets", is_flag=True, help="Keep changes that may hold a credential.")
@click.option("--org", default="gcllm", show_default=True, help="harbor: organization of tasks.")
@click.option("--no-judge", is_flag=True, help="harbor: grade by the deterministic checks only.")
@click.option("--rubric", type=RUBRIC_FILE, help="harbor: rubric for the tasks' judge.")
def export_command(
    out: Path,
    fmt: str,
    repos: tuple[str, ...],
    exclude_repos: tuple[str, ...],
    source: str | None,
    min_score: float | None,
    allow_secrets: bool,
    org: str,
    no_judge: bool,
    rubric: Path | None,
) -> None:
    """Write the labelled dataset to OUT.

    The JSON lines file holds, for each change, the diff, the message that was committed and
    every other message proposed for it, with their labels. The Harbor format writes a
    benchmark task per change instead: run it with `harbor run -p OUT -a AGENT -m MODEL`.
    """
    options = harbor.Options(
        repos, exclude_repos, source, min_score, allow_secrets, org=org, judge=not no_judge
    )
    store = Store()
    with reported():
        if fmt == "harbor":
            loaded = judge.load_rubric(rubric, judge.CANDIDATE_RUBRIC)
            report = harbor.export(store, out, loaded, options)
        else:
            report = dataset.export_jsonl(store.turns(), store.labels(), out, options)
    for reason, count in sorted(report.skipped.items()):
        info(f"skipped {count}: {reason}")
    click.echo(f"exported {len(report.exported)} change(s) to {out}")
