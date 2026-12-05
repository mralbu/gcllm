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
gcllm                              # uses $GCLLM_MODEL or gemini/gemini-flash-lite-latest
gcllm -m qwen3:1.7b                # any model `llm` knows
gcllm -p ./my-prompt.md            # custom system prompt
gcllm --no-log                     # skip SQLite logging
```

`gcllm` generates a draft, shows it and prompts you to **accept** (`y`), **edit** (`e`, via
`git commit -e`), or **abort** (`n`/`a`, default `n`), and records whether you **accepted**,
**edited**, or **aborted** the draft.

## Eval & model-selection workflow

```sh
# 1. Seed the dataset with your past commits (idempotent)
gcllm evals import ~/git/repo-a ~/git/repo-b --limit 100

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
gcllm config edit             # create starter config.toml if missing, open $EDITOR, validate
gcllm config prompt [NAME]    # print active prompt, `commit`, `judge`, or a file path
```

## Shell completions

```sh
eval "$(gcllm completions bash)"
eval "$(gcllm completions zsh)"
gcllm completions fish > ~/.config/fish/completions/gcllm.fish
```

## Data

Everything is stored in a single SQLite file at `~/.local/share/gcllm/gcllm.db` (override with
`GCLLM_DB` or `--db`) with three tables:

- `commits` — staged/imported `(repo, sha, diff_stat, diff, human_message)`
- `runs` — model outputs `(commit_id, model, prompt_name, prompt_sha, draft, latency_ms, outcome)`
- `grades` — `'rule'`, `'human'`, and `'judge:<model>'` scores and JSON details

Query it directly with `sqlite3 ~/.local/share/gcllm/gcllm.db`.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md). Run `just check` for lint,
type checks, and tests.

## License

[MIT](LICENSE)
