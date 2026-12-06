# Database & inspection

All live commits, imported history, model runs, and grades are stored in a single SQLite file at `~/.local/share/gcllm/gcllm.db`.

## Selecting a database

Override the database location with:

- Top-level flag (must come **before** subcommands): `gcllm --db bench.db evals report`
- Environment variable: `GCLLM_DB=/path/to/evals.db`
- Config file: `db = "/path/to/evals.db"` in `config.toml`

## Schema overview

The database has three tables:

- **`commits`** — staged (`source='live'`) or imported (`source='import'`) commits: `(repo, sha, diff_stat, diff, human_message, created_at)`
- **`runs`** — model generations: `(commit_id, model, prompt_name, prompt_sha, draft, latency_ms, outcome)`
- **`grades`** — scores from `'rule'`, `'human'`, and `'judge:<model>'`: `(run_id, grader, passed, score, details)`

## Inspecting from the CLI

Use `gcllm evals db` to browse your data without writing SQL:

```sh
gcllm evals db path                     # print resolved DB path
gcllm evals db stats                    # file size and row counts by table, model, and grader
```

List recent commits and filter by source, repository, or model:

```sh
gcllm evals db log                      # 20 most recent commits
gcllm evals db log -n 50 --source live
gcllm evals db log --repo gcllm -m qwen3:1.7b
```

Inspect a single commit's drafts and grades (defaults to the most recent commit):

```sh
gcllm evals db show                     # latest commit
gcllm evals db show 42                  # commit #42
gcllm evals db show 42 --diff           # include the full diff
```

## Interactive exploration

Browse tables visually in [Datasette](https://datasette.io/) (uses `datasette` on your `PATH`, or falls back to `uvx datasette`):

```sh
gcllm evals db datasette
gcllm evals db datasette --no-open      # start server without opening a browser
```

Or open an interactive `sqlite3` shell (with foreign keys enabled):

```sh
gcllm evals db shell
```

## Clearing data

Delete grades from one grader, all runs (and their grades) for one model, or wipe the entire database (which also runs `VACUUM`):

```sh
gcllm evals db clear --grader judge:gemini/gemini-flash-latest
gcllm evals db clear --model qwen3:0.6b
gcllm evals db clear --all
```

Each `clear` command asks for confirmation unless you pass `-y` / `--yes`.
