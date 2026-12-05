"""Command-line interface for gcllm."""

import csv
import sys
from importlib.resources import files
from pathlib import Path

import click
from click.shell_completion import get_completion_class

from . import config as config_mod
from . import db as db_mod
from . import evals, git, runner
from . import split as split_mod

COMPLETE_VAR = "_GCLLM_COMPLETE"
SHELLS = ("bash", "zsh", "fish")
SKILLS_DIR = Path.home() / ".claude" / "skills"


def _load_config() -> config_mod.Config:
    try:
        return config_mod.load()
    except config_mod.ConfigError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)


def _effective_db(ctx: click.Context, cfg: config_mod.Config) -> Path:
    override: Path | None = ctx.obj["db_path"]
    return override if override is not None else cfg.db_path


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:5.1f}%" if value is not None else "    -"


def _fmt_score(value: float | None) -> str:
    return f"{value:5.2f}" if value is not None else "    -"


def _fmt_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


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
            evals.record_rule_grade(database, run_id, gen.text)


@click.group(invoke_without_command=True, context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="gcllm")
@click.option("-m", "--model", help="Model name for `llm` (or $GCLLM_MODEL / config.toml).")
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
    """Draft a commit message with `llm`, confirm or edit, commit, and log the outcome."""
    ctx.ensure_object(dict)
    ctx.obj["db_path"] = db_path
    if ctx.invoked_subcommand is not None:
        return
    cfg = _load_config()
    try:
        chosen_model = model or cfg.model.value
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
            _effective_db(ctx, cfg),
            change,
            outcome,
            model=chosen_model,
            prompt=prompt,
            gen=gen,
        )


def _read_piped_stdin() -> str | None:
    if sys.stdin.isatty():
        return None
    return sys.stdin.read()


def _draft_input() -> str:
    piped = _read_piped_stdin()
    if piped is not None:
        return git.prepare_piped_diff(piped)
    root = git.repo_root(Path.cwd())
    return git.staged_change(root).prompt_input


@cli.command("draft")
@click.option("-m", "--model", help="Model name for `llm` (or $GCLLM_MODEL / config.toml).")
@click.option("-p", "--prompt", "prompt_name", help="Prompt name or .md path.")
def draft_cmd(model: str | None, prompt_name: str | None) -> None:
    """Draft a commit message to stdout from piped stdin or staged changes."""
    cfg = _load_config()
    try:
        chosen_model = model or cfg.model.value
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


@cli.command("split")
@click.option("-m", "--model", help="Model name for `llm` (or $GCLLM_MODEL / config.toml).")
@click.option("-p", "--prompt", "prompt_name", help="Split prompt name or .md path.")
@click.option("--dry-run", is_flag=True, help="Print the proposed split plan without committing.")
@click.option("-y", "--yes", is_flag=True, help="Create commits without confirmation prompt.")
def split_cmd(model: str | None, prompt_name: str | None, dry_run: bool, yes: bool) -> None:
    """Group working-tree changes into sensible atomic commits with `llm`."""
    cfg = _load_config()
    try:
        chosen_model = model or cfg.model.value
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
        outcomes = split_mod.execute_plan(root, plan, changes)
    except git.GitError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)

    for outcome in outcomes:
        short_sha = (outcome.sha or "")[:7]
        click.echo(f"Created {short_sha} {outcome.message}")


@cli.group("evals")
def evals_group() -> None:
    """Import commits, benchmark models, hand-review drafts, judge, and report."""


@evals_group.command("import")
@click.argument("repos", nargs=-1, type=click.Path(exists=True, path_type=Path))
@click.option("--limit", default=100, show_default=True, help="Max commits per repository.")
@click.option("--author", help="Only import commits matching this author string.")
@click.option("--all-authors", is_flag=True, help="Import commits from all authors, not just you.")
@click.pass_context
def import_cmd(
    ctx: click.Context,
    repos: tuple[Path, ...],
    limit: int,
    author: str | None,
    all_authors: bool,
) -> None:
    """Import historical commits into the SQLite dataset."""
    targets = repos or (Path.cwd(),)
    added = 0
    filtered_by: str | None = None
    cfg = _load_config()
    with db_mod.Database(_effective_db(ctx, cfg)) as database:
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
    click.echo(f"Imported {added} commit(s).")
    if added == 0 and filtered_by:
        click.echo(
            f"(Filtered by author {filtered_by!r}; pass --all-authors or --author EMAIL to widen.)",
            err=True,
        )


@evals_group.command("run")
@click.option("-m", "--model", required=True, help="Model name for `llm` to benchmark.")
@click.option("-p", "--prompt", "prompt_name", help="Prompt name or .md path.")
@click.option("--limit", type=int, help="Maximum number of commits to evaluate.")
@click.pass_context
def eval_cmd(ctx: click.Context, model: str, prompt_name: str | None, limit: int | None) -> None:
    """Run MODEL across all logged commits not yet evaluated for this model and prompt."""
    cfg = _load_config()
    try:
        prompt = runner.load_prompt(prompt_name or cfg.prompt.value)
    except runner.RunnerError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)

    with db_mod.Database(_effective_db(ctx, cfg)) as database:
        pending = database.commits_pending_eval(model, prompt.sha, limit=limit)
        if not pending:
            click.echo("Nothing to evaluate (all commits already evaluated for this model/prompt).")
            return
        for idx, commit in enumerate(pending, start=1):
            try:
                _, draft, latency_ms, rule = evals.evaluate_commit(database, commit, model, prompt)
            except runner.RunnerError as err:
                click.echo(f"[{idx}/{len(pending)}] error: {err}", err=True)
                continue
            mark = "PASS" if rule.passed else "FAIL"
            click.echo(f"[{idx}/{len(pending)}] {mark} ({latency_ms} ms) {draft}")


@evals_group.command("review")
@click.option("-m", "--model", help="Only review runs from this model.")
@click.option("--limit", default=25, show_default=True, help="Maximum runs to review.")
@click.pass_context
def review_cmd(ctx: click.Context, model: str | None, limit: int) -> None:
    """Interactively hand-grade drafts for error analysis and judge calibration."""
    cfg = _load_config()
    with db_mod.Database(_effective_db(ctx, cfg)) as database:
        pending = database.runs_pending_grade("human", model=model, limit=limit)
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
@click.option("-m", "--model", "judge_model", help="Judge model for `llm` (or $GCLLM_JUDGE).")
@click.option("-p", "--prompt", "prompt_name", help="Judge prompt name or path.")
@click.option("--limit", type=int, help="Maximum runs to grade.")
@click.pass_context
def judge_cmd(
    ctx: click.Context, judge_model: str | None, prompt_name: str | None, limit: int | None
) -> None:
    """Grade ungraded runs with an LLM judge and report agreement with your human reviews."""
    cfg = _load_config()
    chosen = judge_model or cfg.judge_model.value
    grader = f"judge:{chosen}"
    try:
        prompt = runner.load_prompt(prompt_name or cfg.judge_prompt.value)
    except runner.RunnerError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)

    with db_mod.Database(_effective_db(ctx, cfg)) as database:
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
@click.pass_context
def report_cmd(ctx: click.Context, csv_path: Path | None) -> None:
    """Show model x prompt summary: rule pass rate, human pass rate, judge score, latency."""
    cfg = _load_config()
    with db_mod.Database(_effective_db(ctx, cfg)) as database:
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
            f"{_fmt_pct(item.rule_pass_rate):>6} {_fmt_pct(item.human_pass_rate):>6} "
            f"{_fmt_score(item.judge_score):>5} {item.median_ms:>7}"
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


@evals_group.group("db")
def evals_db_group() -> None:
    """Inspect, edit, or clear the SQLite evaluation database."""


@evals_db_group.command("path")
@click.pass_context
def db_path_cmd(ctx: click.Context) -> None:
    """Print the resolved path to the SQLite database."""
    click.echo(_effective_db(ctx, _load_config()))


@evals_db_group.command("stats")
@click.pass_context
def db_stats_cmd(ctx: click.Context) -> None:
    """Show database size and row counts by table, model, and grader."""
    stats = db_mod.inspect_stats(_effective_db(ctx, _load_config()))
    status = _fmt_size(stats.size_bytes) if stats.exists else "not created"
    click.echo(f"db:      {stats.path} ({status})")
    click.echo(f"commits: {stats.commits}")
    click.echo(f"runs:    {stats.runs}")
    for model, count in stats.runs_by_model:
        click.echo(f"  {model}: {count}")
    click.echo(f"grades:  {stats.grades}")
    for grader, count in stats.grades_by_grader:
        click.echo(f"  {grader}: {count}")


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
        _effective_db(ctx, _load_config()),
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
@click.pass_context
def db_show_cmd(ctx: click.Context, commit_id: int | None, show_diff: bool) -> None:
    """Show details, drafts, and grades for a commit (defaults to the most recent)."""
    detail = db_mod.inspect_commit_detail(_effective_db(ctx, _load_config()), commit_id)
    if detail is None:
        if commit_id is None:
            click.echo("No commits found.", err=True)
        else:
            click.echo(f"gcllm: commit #{commit_id} not found.", err=True)
        sys.exit(1)
    _echo_commit_detail(detail, show_diff=show_diff)


@evals_db_group.command("datasette")
@click.option("--no-open", is_flag=True, help="Do not automatically open the browser.")
@click.pass_context
def db_datasette_cmd(ctx: click.Context, no_open: bool) -> None:
    """Inspect the database in Datasette (uses `datasette` or `uvx datasette`)."""
    path = _effective_db(ctx, _load_config())
    try:
        code = db_mod.open_datasette(path, open_browser=not no_open)
    except db_mod.DatabaseError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)
    if code != 0:
        sys.exit(code)


@evals_db_group.command("shell")
@click.pass_context
def db_shell_cmd(ctx: click.Context) -> None:
    """Open an interactive `sqlite3` shell on the database."""
    path = _effective_db(ctx, _load_config())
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

    path = _effective_db(ctx, _load_config())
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


@cli.group("config")
def config_group() -> None:
    """Inspect and edit gcllm configuration."""


@config_group.command("path")
def config_path_cmd() -> None:
    """Print the path to config.toml."""
    click.echo(config_mod.config_path())


@config_group.command("show")
def config_show_cmd() -> None:
    """Show effective settings and where each value came from."""
    cfg = _load_config()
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


def _confirm_overwrite(existing: list[Path]) -> bool:
    if len(existing) == 1:
        return click.confirm(f"Overwrite {existing[0]}?", default=False)
    listing = "\n".join(f"  {target}" for target in existing)
    return click.confirm(f"Overwrite existing files?\n{listing}\nProceed?", default=False)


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
    target = name if name is not None else _load_config().prompt.value
    try:
        spec = runner.load_prompt(target)
    except runner.RunnerError as err:
        click.echo(f"gcllm: {err}", err=True)
        sys.exit(1)
    click.echo(spec.text)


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
