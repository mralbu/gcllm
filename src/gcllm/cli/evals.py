"""Evaluation workflow subcommands (`gcllm evals ...`)."""

import csv
import sys
from pathlib import Path

import click

from .. import db as db_mod
from .. import evals, git, runner
from ._common import db_option, effective_db, fmt_pct, fmt_score, load_config
from .db import evals_db_group


@click.group("evals")
@db_option
def evals_group() -> None:
    """Import commits, benchmark models, hand-review drafts, judge, and report."""


evals_group.add_command(evals_db_group)


DEFAULT_REPO_IMPORT_LIMIT = 100


def _import_jsonl(database: db_mod.Database, path: Path, limit: int | None) -> int:
    added = 0
    for item in evals.iter_jsonl_commits(path, limit=limit):
        row_id = database.insert_commit(
            source="import",
            repo=item.repo,
            sha=item.sha,
            diff_stat=item.diff_stat,
            diff=item.diff,
            human_message=item.message,
            created_at=item.created_at,
        )
        if row_id is not None:
            added += 1
    return added


def _import_repos(
    database: db_mod.Database,
    targets: tuple[Path, ...],
    limit: int,
    author: str | None,
    all_authors: bool,
) -> tuple[int, str | None]:
    added = 0
    filtered_by: str | None = None
    for target in targets:
        try:
            root = git.repo_root(target)
            effective_author = None if all_authors else (author or git.user_email(root))
            filtered_by = effective_author
            for item in git.iter_history(root, limit=limit, author=effective_author):
                row_id = database.insert_commit(
                    source="import",
                    repo=item.repo,
                    sha=item.sha,
                    diff_stat=item.diff_stat,
                    diff=item.diff,
                    human_message=item.message,
                    created_at=item.created_at,
                )
                if row_id is not None:
                    added += 1
        except git.GitError as err:
            click.echo(f"gcllm: {target}: {err}", err=True)
    return added, filtered_by


@evals_group.command("import")
@click.argument("repos", nargs=-1, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--jsonl",
    "jsonl_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Import commits from a JSONL dataset file instead of git repositories.",
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    help="Max commits to import (default: 100 per repo, unlimited for --jsonl).",
)
@click.option("--author", help="Only import commits matching this author string.")
@click.option("--all-authors", is_flag=True, help="Import commits from all authors, not just you.")
@db_option
@click.pass_context
def import_cmd(
    ctx: click.Context,
    repos: tuple[Path, ...],
    jsonl_path: Path | None,
    limit: int | None,
    author: str | None,
    all_authors: bool,
) -> None:
    """Import historical commits into the SQLite dataset."""
    if jsonl_path is not None and (repos or author or all_authors):
        raise click.UsageError("--jsonl cannot be combined with REPOS, --author, or --all-authors.")
    cfg = load_config()
    filtered_by: str | None = None
    with db_mod.Database(effective_db(ctx, cfg)) as database:
        if jsonl_path is not None:
            try:
                added = _import_jsonl(database, jsonl_path, limit=limit)
            except evals.JsonlError as err:
                click.echo(f"gcllm: {err}", err=True)
                sys.exit(1)
        else:
            targets = repos or (Path.cwd(),)
            repo_limit = limit if limit is not None else DEFAULT_REPO_IMPORT_LIMIT
            added, filtered_by = _import_repos(database, targets, repo_limit, author, all_authors)
    click.echo(f"Imported {added} commit(s).")
    if added == 0 and filtered_by:
        click.echo(
            f"(Filtered by author {filtered_by!r}; pass --all-authors or --author EMAIL to widen.)",
            err=True,
        )


@evals_group.command("run")
@click.option(
    "-m",
    "--model",
    required=True,
    help="Model spec to benchmark (`llm` model, `claude[:MODEL]`, or `agy[:MODEL]`).",
)
@click.option("-p", "--prompt", "prompt_name", help="Prompt name or .md path.")
@click.option("--limit", type=int, help="Maximum number of commits to evaluate.")
@db_option
@click.pass_context
def eval_cmd(ctx: click.Context, model: str, prompt_name: str | None, limit: int | None) -> None:
    """Run MODEL across all logged commits not yet evaluated for this model and prompt."""
    cfg = load_config()
    chosen_model = runner.qualify_model(model, cfg.default_backend)
    try:
        prompt = runner.load_prompt(prompt_name or cfg.prompt.value)
    except runner.RunnerError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)

    with db_mod.Database(effective_db(ctx, cfg)) as database:
        pending = database.commits_pending_eval(chosen_model, prompt.sha, limit=limit)
        if not pending:
            click.echo("Nothing to evaluate (all commits already evaluated for this model/prompt).")
            return
        for idx, commit in enumerate(pending, start=1):
            try:
                _, draft, latency_ms, rule = evals.evaluate_commit(
                    database, commit, chosen_model, prompt
                )
            except runner.RunnerError as err:
                click.echo(f"[{idx}/{len(pending)}] error: {err}", err=True)
                continue
            mark = "PASS" if rule.passed else "FAIL"
            click.echo(f"[{idx}/{len(pending)}] {mark} ({latency_ms} ms) {draft}")


@evals_group.command("review")
@click.option("-m", "--model", help="Only review runs from this model.")
@click.option("--limit", default=25, show_default=True, help="Maximum runs to review.")
@db_option
@click.pass_context
def review_cmd(ctx: click.Context, model: str | None, limit: int) -> None:
    """Interactively hand-grade drafts for error analysis and judge calibration."""
    cfg = load_config()
    chosen_model = runner.qualify_model(model, cfg.default_backend) if model else None
    with db_mod.Database(effective_db(ctx, cfg)) as database:
        pending = database.runs_pending_grade("human", model=chosen_model, limit=limit)
        if not pending:
            click.echo("No unreviewed runs found.")
            return
        for idx, run in enumerate(pending, start=1):
            click.echo(f"\n--- [{idx}/{len(pending)}] {run.repo} | {run.model} ({run.outcome}) ---")
            click.echo(run.diff_stat)
            click.echo(f"\nReference: {run.human_message}")
            click.echo(f"Candidate: {run.draft}")
            choice = click.prompt(
                "Grade [y]es / [n]o / [d]iff / [s]kip / [q]uit",
                type=click.Choice(["y", "n", "d", "s", "q"], case_sensitive=False),
                default="s",
                show_choices=False,
            ).lower()
            if choice == "d":
                click.echo(f"\n{run.diff[:3000]}\n")
                choice = click.prompt(
                    "Grade [y]es / [n]o / [s]kip / [q]uit",
                    type=click.Choice(["y", "n", "s", "q"], case_sensitive=False),
                    default="s",
                    show_choices=False,
                ).lower()
            if choice == "q":
                break
            if choice == "s":
                continue
            note = click.prompt("Note (optional)", default="", show_default=False).strip()
            passed = choice == "y"
            database.upsert_grade(
                run_id=run.id,
                grader="human",
                passed=passed,
                score=1.0 if passed else 0.0,
                details={"note": note},
            )


@evals_group.command("judge")
@click.option(
    "-m",
    "--model",
    "judge_model",
    help="Judge model spec (`llm` model, `claude[:MODEL]`, `agy[:MODEL]`; or $GCLLM_JUDGE).",
)
@click.option("-p", "--prompt", "prompt_name", help="Judge prompt name or path.")
@click.option("--limit", type=int, help="Maximum runs to grade.")
@db_option
@click.pass_context
def judge_cmd(
    ctx: click.Context, judge_model: str | None, prompt_name: str | None, limit: int | None
) -> None:
    """Grade ungraded runs with an LLM judge and report agreement with your human reviews."""
    cfg = load_config()
    chosen = runner.qualify_model(judge_model or cfg.judge_model.value, cfg.default_backend)
    grader = f"judge:{chosen}"
    try:
        prompt = runner.load_prompt(prompt_name or cfg.judge_prompt.value)
    except runner.RunnerError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)

    with db_mod.Database(effective_db(ctx, cfg)) as database:
        pending = database.runs_pending_grade(grader, limit=limit)
        for idx, run in enumerate(pending, start=1):
            try:
                passed, score, reason = evals.judge_run(database, run, chosen, prompt)
            except runner.RunnerError as err:
                click.echo(f"[{idx}/{len(pending)}] error: {err}", err=True)
                continue
            mark = "PASS" if passed else "FAIL"
            click.echo(f"[{idx}/{len(pending)}] {mark} ({score:.2f}) {reason}")

        pairs = database.fetch_calibration_pairs(grader)
        if pairs:
            cal = evals.compute_calibration(pairs)
            click.echo(
                f"\nCalibration vs human ({cal.total} runs): "
                f"{cal.agreement * 100:.1f}% agreement "
                f"(TP={cal.tp} TN={cal.tn} FP={cal.fp} FN={cal.fn})"
            )


@evals_group.command("report")
@click.option("--csv", "csv_path", type=click.Path(path_type=Path), help="Write summary CSV.")
@db_option
@click.pass_context
def report_cmd(ctx: click.Context, csv_path: Path | None) -> None:
    """Show model x prompt summary: rule pass rate, human pass rate, judge score, latency."""
    cfg = load_config()
    with db_mod.Database(effective_db(ctx, cfg)) as database:
        summary = evals.build_report(database.fetch_report_rows())
    if not summary:
        click.echo("No runs logged yet.")
        return

    header = (
        f"{'Model':<34} {'Prompt':<18} {'N':>4} "
        f"{'Rules':>6} {'Human':>6} {'Judge':>5} {'Med ms':>7}"
    )
    click.echo(header)
    click.echo("-" * len(header))
    for item in summary:
        click.echo(
            f"{item.model:<34} {item.prompt:<18} {item.runs:>4} "
            f"{fmt_pct(item.rule_pass_rate):>6} {fmt_pct(item.human_pass_rate):>6} "
            f"{fmt_score(item.judge_score):>5} {item.median_ms:>7}"
        )

    if csv_path:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "model",
                    "prompt",
                    "runs",
                    "rule_pass_rate",
                    "human_pass_rate",
                    "judge_score",
                    "median_ms",
                ]
            )
            for item in summary:
                writer.writerow(
                    [
                        item.model,
                        item.prompt,
                        item.runs,
                        item.rule_pass_rate,
                        item.human_pass_rate,
                        item.judge_score,
                        item.median_ms,
                    ]
                )
        click.echo(f"\nWrote {csv_path}")
