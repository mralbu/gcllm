<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img alt="gcllm" src="assets/logo.svg" height="72">
</picture>

<p>draft git commit messages via llm, split messy diffs, and benchmark small models</p>

</div>

### Install

```sh
uv tool install "git+https://github.com/mralbu/gcllm"
```

Requires Python 3.13+, `git`, and [`llm`](https://llm.datasette.io/) on your `PATH` with any model plugins you want (e.g. `llm-gemini`, `llm-ollama`, `llm-gguf`) — or another supported CLI backend (`claude` or `agy`).

### Commit & draft

Draft commit messages for staged changes, log every outcome to SQLite, or pipe any diff:

```sh
git add -u
gcllm                              # draft, then accept (y), edit (e), or abort (n/a)
gcllm -m qwen3:1.7b                # use any model `llm` knows (default backend)
gcllm -m claude:haiku              # or prefix with `claude[:MODEL]` / `agy[:MODEL]`
gcllm draft                        # print a draft without committing or logging
git diff HEAD~1 | gcllm draft      # draft a message for any piped diff
```

### Split

Group a messy working tree into atomic commits:

```sh
gcllm split --dry-run              # preview file-level commit groups
gcllm split                        # confirm and create each commit in order
```

### Evals

Benchmark small models on your own commit history and calibrate an LLM judge:

```sh
gcllm evals import ~/git/my-repo --limit 100
gcllm evals run -m gemini/gemini-flash-lite-latest
gcllm evals run -m qwen3:1.7b
gcllm evals review --limit 25      # hand-label a sample for judge calibration
gcllm evals judge                  # grade runs and check agreement vs your labels
gcllm evals report                 # compare rules, human pass rate, judge score, latency
```

### Docs

[Website](https://mralbu.github.io/gcllm) · [Usage](docs/usage.md) · [Split](docs/split.md) · [Evals](docs/evals.md) · [Configuration](docs/configuration.md) · [Database](docs/database.md) · [Contributing](CONTRIBUTING.md) · [MIT](LICENSE)
