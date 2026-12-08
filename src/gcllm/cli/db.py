"""Database inspection and maintenance subcommands (`gcllm evals db ...`)."""

import sys

import click

from .. import db as db_mod
from ._common import db_option, effective_db, fmt_size, load_config


def _fmt_timestamp(iso: str) -> str:
    return iso[:16].replace("T", " ")


def _first_line(text: str | None) -> str:
    if not text:
        return "-"
    lines = text.splitlines()
    return lines[0] if lines else "-"


def _commit_status(item: db_mod.CommitSummary) -> str:
    if item.source == "live" and item.latest_outcome:
        return item.latest_outcome
    return item.source


def _fmt_grade_note(grade: db_mod.GradeDetail) -> str:
    if grade.grader == "rule":
        failures = grade.details.get("failures")
        if isinstance(failures, list) and failures:
            return ", ".join(str(f) for f in failures)
        return ""
    key = "note" if grade.grader == "human" else "reason"
    return str(grade.details.get(key, "")).strip()


def _echo_run_detail(run: db_mod.RunDetail) -> None:
    prompt_label = f"{run.prompt_name}@{run.prompt_sha[:6]}"
    click.echo(
        f"  [run #{run.id}] {run.model} | {prompt_label} | {run.outcome} | {run.latency_ms} ms"
    )
    click.echo(f"    draft:  {run.draft}")
    for grade in run.grades:
        mark = "PASS" if grade.passed else "FAIL"
        note = _fmt_grade_note(grade)
        suffix = f" - {note}" if note else ""
        click.echo(f"    {grade.grader}: {mark} ({grade.score:.2f}){suffix}")


def _echo_commit_detail(detail: db_mod.CommitDetail, *, show_diff: bool) -> None:
    click.echo(f"commit:  #{detail.id} ({detail.source})")
    click.echo(f"repo:    {detail.repo}")
    click.echo(f"sha:     {detail.sha[:7] if detail.sha else '-'}")
    click.echo(f"date:    {detail.created_at}")
    click.echo(f"message: {detail.human_message if detail.human_message is not None else '-'}")
    if detail.diff_stat:
        click.echo("\ndiff stat:")
        for line in detail.diff_stat.splitlines():
            click.echo(f"  {line}")
    if detail.runs:
        click.echo(f"\nruns ({len(detail.runs)}):")
        for run in detail.runs:
            _echo_run_detail(run)
    else:
        click.echo("\nruns:    none")
    if show_diff and detail.diff:
        click.echo(f"\ndiff:\n{detail.diff}")


@click.group("db")
@db_option
def evals_db_group() -> None:
    """Inspect, edit, or clear the SQLite evaluation database."""


@evals_db_group.command("path")
@db_option
@click.pass_context
def db_path_cmd(ctx: click.Context) -> None:
    """Print the resolved path to the SQLite database."""
    click.echo(effective_db(ctx, load_config()))


@evals_db_group.command("stats")
@db_option
@click.pass_context
def db_stats_cmd(ctx: click.Context) -> None:
    """Show database size and row counts by table, model, and grader."""
    stats = db_mod.inspect_stats(effective_db(ctx, load_config()))
    status = fmt_size(stats.size_bytes) if stats.exists else "not created"
    click.echo(f"db:      {stats.path} ({status})")
    click.echo(f"commits: {stats.commits}")
    click.echo(f"runs:    {stats.runs}")
    for model, count in stats.runs_by_model:
        click.echo(f"  {model}: {count}")
    click.echo(f"grades:  {stats.grades}")
    for grader, count in stats.grades_by_grader:
        click.echo(f"  {grader}: {count}")


@evals_db_group.command("log")
@click.option(
    "-n",
    "--limit",
    default=20,
    show_default=True,
    type=click.IntRange(min=1),
    help="Maximum commits to show.",
)
@click.option("--source", type=click.Choice(["live", "import"]), help="Filter by commit source.")
@click.option("--repo", help="Filter by repository name.")
@click.option("-m", "--model", help="Only show commits evaluated by this model.")
@db_option
@click.pass_context
def db_log_cmd(
    ctx: click.Context,
    limit: int,
    source: str | None,
    repo: str | None,
    model: str | None,
) -> None:
    """Show recent recorded commits and their messages."""
    commits = db_mod.inspect_recent_commits(
        effective_db(ctx, load_config()),
        limit=limit,
        source=source,
        repo=repo,
        model=model,
    )
    if not commits:
        click.echo("No commits found.")
        return

    id_w = max(4, max(len(f"#{c.id}") for c in commits))
    repo_w = min(18, max(4, max(len(c.repo) for c in commits)))
    header = (
        f"{'ID':<{id_w}}  {'Date':<16}  {'Repo':<{repo_w}}  {'Status':<8}  {'Runs':>4}  Message"
    )
    click.echo(header)
    click.echo("-" * len(header))
    for item in commits:
        repo_label = item.repo if len(item.repo) <= repo_w else f"{item.repo[: repo_w - 1]}…"
        msg = _first_line(item.human_message or item.latest_draft)
        click.echo(
            f"{f'#{item.id}':<{id_w}}  {_fmt_timestamp(item.created_at):<16}  "
            f"{repo_label:<{repo_w}}  {_commit_status(item):<8}  {item.run_count:>4}  {msg}"
        )


@evals_db_group.command("show")
@click.argument("commit_id", type=int, required=False)
@click.option("--diff", "show_diff", is_flag=True, help="Include the full diff.")
@db_option
@click.pass_context
def db_show_cmd(ctx: click.Context, commit_id: int | None, show_diff: bool) -> None:
    """Show details, drafts, and grades for a commit (defaults to the most recent)."""
    detail = db_mod.inspect_commit_detail(effective_db(ctx, load_config()), commit_id)
    if detail is None:
        if commit_id is None:
            click.echo("No commits found.", err=True)
        else:
            click.echo(f"gcllm: commit #{commit_id} not found.", err=True)
        sys.exit(1)
    _echo_commit_detail(detail, show_diff=show_diff)


@evals_db_group.command("datasette")
@click.option("--no-open", is_flag=True, help="Do not automatically open the browser.")
@db_option
@click.pass_context
def db_datasette_cmd(ctx: click.Context, no_open: bool) -> None:
    """Inspect the database in Datasette (uses `datasette` or `uvx datasette`)."""
    path = effective_db(ctx, load_config())
    try:
        code = db_mod.open_datasette(path, open_browser=not no_open)
    except db_mod.DatabaseError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)
    if code != 0:
        sys.exit(code)


@evals_db_group.command("shell")
@db_option
@click.pass_context
def db_shell_cmd(ctx: click.Context) -> None:
    """Open an interactive `sqlite3` shell on the database."""
    path = effective_db(ctx, load_config())
    try:
        code = db_mod.open_shell(path)
    except db_mod.DatabaseError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)
    if code != 0:
        sys.exit(code)


@evals_db_group.command("clear")
@click.option("--grader", help="Delete all grades from this grader (e.g. judge:qwen3-0.6).")
@click.option("--model", help="Delete all runs (and their grades) for this model.")
@click.option("--all", "clear_all", is_flag=True, help="Delete all commits, runs, and grades.")
@click.option("-y", "--yes", is_flag=True, help="Skip confirmation prompt.")
@db_option
@click.pass_context
def db_clear_cmd(
    ctx: click.Context,
    grader: str | None,
    model: str | None,
    clear_all: bool,
    yes: bool,
) -> None:
    """Clear grades, a model's runs, or the entire evaluation database."""
    selected = sum(bool(flag) for flag in (grader, model, clear_all))
    if selected != 1:
        raise click.UsageError("Specify exactly one of --grader, --model, or --all.")

    path = effective_db(ctx, load_config())
    if not path.is_file():
        click.echo("Database does not exist; nothing to clear.")
        return

    if grader is not None:
        desc = f"all grades from grader {grader!r}"
    elif model is not None:
        desc = f"all runs and grades for model {model!r}"
    else:
        desc = "ALL commits, runs, and grades"

    if not yes and not click.confirm(f"Delete {desc} in {path}?", default=False):
        click.echo("Aborted.")
        return

    with db_mod.Database(path) as database:
        if grader is not None:
            res = database.clear_grades(grader)
        elif model is not None:
            res = database.clear_model(model)
        else:
            res = database.clear_all()
    click.echo(f"Cleared {res.commits} commit(s), {res.runs} run(s), and {res.grades} grade(s).")
