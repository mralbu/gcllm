# gcllm

Draft git commit messages via Simon Willison's [`llm`](https://llm.datasette.io/) (with optional `claude` and `agy` CLI backends), split messy working trees into atomic commits, log outcomes to SQLite, and benchmark small models on your own commits.

## Prerequisites

- Python 3.13+
- `git`
- [`llm`](https://llm.datasette.io/) installed on your `PATH` with any model plugins you want to use (e.g. `llm-gemini`, `llm-ollama`, `llm-gguf`) — or another supported CLI backend (`claude` or `agy`).

## Installation

```sh
uv tool install "git+https://github.com/mralbu/gcllm"
```

## Quick start

### Draft and commit staged changes

```sh
git add -u
gcllm                              # draft, then accept (y), edit (e), or abort (n/a)
gcllm -m qwen3:1.7b                # use any model `llm` knows (default backend)
gcllm -m claude:haiku              # or prefix with `claude[:MODEL]` / `agy[:MODEL]`
gcllm draft                        # print a draft without committing or logging
git diff HEAD~1 | gcllm draft      # draft a message for any piped diff
```

### Split a working tree into atomic commits

```sh
gcllm split --dry-run              # preview file-level commit groups
gcllm split                        # confirm and create each commit in order
```

### Benchmark models on your own git history

```sh
gcllm evals import ~/git/my-repo --limit 100
gcllm evals run -m gemini/gemini-flash-lite-latest
gcllm evals run -m qwen3:1.7b
gcllm evals review --limit 25      # hand-label a sample for judge calibration
gcllm evals judge                  # grade runs and check agreement vs your labels
gcllm evals report                 # compare rules, human pass rate, judge score, latency
```

## Documentation

- [Daily usage](docs/usage.md) — committing interactively, `gcllm draft`, piped diffs, and diff filtering
- [Splitting commits](docs/split.md) — grouping working-tree changes into atomic commits with `gcllm split`
- [Evaluating models](docs/evals.md) — importing git history or JSONL datasets, benchmarking, hand review, LLM-as-a-judge, and reports
- [Configuration & prompts](docs/configuration.md) — `config.toml`, environment variables, custom prompts, shell completions, and agent skill
- [Database & inspection](docs/database.md) — browsing, Datasette, `sqlite3`, and clearing the SQLite database

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md). Run `just check` for lint, type checks, and tests.

## License

[MIT](LICENSE)
