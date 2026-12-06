# gcllm

Draft git commit messages via Simon Willison's [`llm`](https://llm.datasette.io/), log outcomes to
a local SQLite database, and run small-model evals and judge calibration on your own commits.

## Prerequisites

- Python 3.13+
- `git`
- [`llm`](https://llm.datasette.io/) installed on your `PATH` with whatever model plugins you use
  (e.g. `llm-gemini`, `llm-ollama`, `llm-gguf`).

## Installation

```sh
uv tool install "git+https://github.com/mralbu/gcllm"
```

## Daily usage

```sh
git add -u
gcllm                              # uses $GCLLM_MODEL, config.toml, or gemini/gemini-flash-lite-latest
gcllm -m qwen3:1.7b                # any model `llm` knows
gcllm -p ./my-prompt.md            # custom system prompt
gcllm --no-log                     # skip SQLite logging
gcllm draft                        # print a draft for staged changes without committing
git diff HEAD~1 | gcllm draft      # draft a message for any piped diff
gcllm split                        # group working-tree files into atomic commits
gcllm split --dry-run              # preview the split plan without committing
```

`gcllm` generates a draft, shows it and prompts you to **accept** (`y`), **edit** (`e`, via
`git commit -e`), or **abort** (`n`/`a`, default `n`, configurable via `default_action`), and
records whether you **accepted**, **edited**, or **aborted** the draft.

## Eval & model-selection workflow

```sh
# 1. Seed the dataset with your past commits or a JSONL benchmark file (idempotent)
gcllm evals import ~/git/repo-a ~/git/repo-b --limit 100
# Or import an external dataset (e.g. a slice of CommitBench) into an isolated DB:
# gcllm --db bench.db evals import --jsonl commitbench-100.jsonl

# 2. Benchmark candidate small models (resumable; runs deterministic format checks automatically)
gcllm evals run -m gemini/gemini-flash-lite-latest
gcllm evals run -m qwen3:0.6b
gcllm evals run -m qwen3:1.7b

# 3. Error analysis: hand-label ~25 candidates to see failure modes and build a calibration set
gcllm evals review --limit 25

# 4. Run an LLM-as-a-judge and check its agreement against your hand labels
gcllm evals judge                   # uses $GCLLM_JUDGE or gemini/gemini-flash-latest

# 5. Compare models & prompts (rules, human pass rate, judge score, median latency)
gcllm evals report
gcllm evals report --csv results.csv
```

## Configuration

Settings resolve in order: **CLI flag → env var → `config.toml` → default**.

```sh
gcllm config path             # ~/.config/gcllm/config.toml (or $GCLLM_CONFIG)
gcllm config show             # effective values and their source (default / config / env)
gcllm config init [--prompts] [-y]  # create/reset config.toml (optionally copy editable prompts)
gcllm config edit             # create starter config.toml if missing, open $EDITOR, validate
gcllm config prompt [NAME]    # print active prompt, `commit`, `judge`, `split`, or a file path
```

Supported `config.toml` keys: `model`, `prompt`, `split_prompt`, `default_action` (`y`/`yes`,
`e`/`edit`, `n`/`no`, `a`/`abort`), `judge_model`, `judge_prompt`, and `db`.
Environment variables: `GCLLM_CONFIG`, `GCLLM_MODEL`, `GCLLM_DEFAULT_ACTION`, `GCLLM_JUDGE`, and
`GCLLM_DB`.

## Shell completions & agent skill

```sh
eval "$(gcllm completions bash)"
eval "$(gcllm completions zsh)"
gcllm completions fish > ~/.config/fish/completions/gcllm.fish
```

Print or install the bundled agent skill (`SKILL.md`):

```sh
gcllm skill                   # print SKILL.md
gcllm skill --install         # install to ~/.claude/skills/gcllm/SKILL.md
```

## Data

Everything is stored in a single SQLite file at `~/.local/share/gcllm/gcllm.db` (override with
`GCLLM_DB`, `db` in `config.toml`, or `gcllm --db PATH ...`) with three tables:

- `commits` — staged/imported `(repo, sha, diff_stat, diff, human_message)`
- `runs` — model outputs `(commit_id, model, prompt_name, prompt_sha, draft, latency_ms, outcome)`
- `grades` — `'rule'`, `'human'`, and `'judge:<model>'` scores and JSON details

Inspect, query, or selectively clear the database with `gcllm evals db`:

```sh
gcllm evals db path                     # print resolved DB path
gcllm evals db stats                    # file size and row counts by table, model, and grader
gcllm evals db log [-n 20]              # recent recorded commits and messages (filter by --source/--repo/-m)
gcllm evals db show [COMMIT_ID] [--diff]  # inspect a commit's drafts and grades (defaults to latest)
gcllm evals db datasette [--no-open]    # browse in Datasette (uses `datasette` or `uvx datasette`)
gcllm evals db shell                    # open interactive `sqlite3` shell (with foreign keys on)
gcllm evals db clear --grader judge:M   # delete grades from one grader
gcllm evals db clear --model M          # delete runs (and their grades) for one model
gcllm evals db clear --all [-y]         # wipe all commits, runs, and grades and VACUUM
```

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md). Run `just check` for lint,
type checks, and tests.

## License

[MIT](LICENSE)
