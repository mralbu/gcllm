---
name: gcllm
description: Draft git commit messages via `llm`, log outcomes to SQLite, and benchmark small models.
---

# gcllm

## Commands

- `gcllm [-m MODEL] [-p PROMPT] [--no-log] [--db PATH]` — Draft a commit message for staged changes, prompt to accept (`y`), edit (`e`), or abort (`n`/`a`, default `n`, configurable via `default_action`), and log the outcome (`accepted`, `edited`, or `aborted`).
- `gcllm draft [-m MODEL] [-p PROMPT]` — Draft a commit message to stdout from piped stdin (e.g. `git diff HEAD~1 | gcllm draft`) or staged changes when stdin is a TTY or `/dev/null`, without committing or logging.
- `gcllm split [-m MODEL] [-p PROMPT] [--dry-run] [-y|--yes]` — Inspect all working-tree changes (staged, unstaged, and untracked), propose a file-level sequence of atomic commits, and confirm once before resetting the index and committing each group.
- `gcllm evals import [REPOS...] [--jsonl FILE] [--limit N] [--author TEXT] [--all-authors]` — Import historical commits from git repositories (default 100 per repo) or a JSONL dataset (`diff` required; optional `repo`/`project`, `sha`/`hash`, `message`/`human_message`, `diff_stat`, `created_at`/`date`) into SQLite.
- `gcllm evals run -m MODEL [-p PROMPT] [--limit N]` — Evaluate `MODEL` on all commits not yet evaluated for `(MODEL, PROMPT)` and run deterministic Conventional Commits checks.
- `gcllm evals review [-m MODEL] [--limit 25]` — Interactively hand-label drafts (`y`/`n` + note) for error analysis and judge calibration.
- `gcllm evals judge [-m JUDGE_MODEL] [-p PROMPT] [--limit N]` — Grade ungraded runs with an LLM judge and print agreement against human reviews.
- `gcllm evals report [--csv FILE]` — Print (and optionally export) a `model x prompt` summary table.
- `gcllm evals db path | stats | log [-n 20] [--source live|import] [--repo NAME] [-m MODEL] | show [COMMIT_ID] [--diff] | datasette [--no-open] | shell | clear (--grader G | --model M | --all) [-y]` — Inspect, query, or selectively clear the SQLite evaluation database.
- `gcllm config path | show | init [--prompts] [-y] | edit [config|commit|split|judge] | prompt [NAME] [--builtin]` — Inspect, initialize/reset (optionally copying editable prompts), or edit `~/.config/gcllm/config.toml` or a prompt file in `~/.config/gcllm/prompts/`, or print an active/built-in prompt.
- `gcllm completions <bash|zsh|fish>` — Print shell completion script.
- `gcllm skill [--install] [--skills-dir DIR]` — Print (or install) this agent skill guide.

Note: `--db PATH` can be passed at the top level or on `evals` / `evals db` subcommands (e.g. `gcllm --db PATH evals db stats` or `gcllm evals db stats --db PATH`).

## Model backends

Model values (`-m`, `GCLLM_MODEL`, `GCLLM_JUDGE`, `config.toml`) use the configured `backend` (`llm` by default; configurable via `backend` in `config.toml` or `GCLLM_BACKEND`). Prefix a model spec to override the backend per model:

- `MODEL` or `llm:MODEL` — `llm -m MODEL` (default when `backend = "llm"`).
- `claude` or `claude:MODEL` — `claude -p` (non-interactive, tools disabled, no session persistence; omit `:MODEL` for Claude's default).
- `agy` or `agy:MODEL` — `agy -p` (non-interactive; omit `:MODEL` for agy's default).

## Configuration & environment variables

Settings resolve as CLI flag → env var → `config.toml` → `prompts/{commit,split,judge}.md` → default. Supported `config.toml` keys: `backend` (`llm`, `claude`, `agy`), `model`, `prompt`, `split_prompt`, `default_action` (`y`/`yes`, `e`/`edit`, `n`/`no`, `a`/`abort`), `judge_model`, `judge_prompt`, and `db`. Relative prompt paths in `config.toml` resolve from the config directory.

- `GCLLM_CONFIG`: path to `config.toml` (default: `~/.config/gcllm/config.toml`).
- `GCLLM_BACKEND`: default backend for unprefixed models (`llm`, `claude`, or `agy`; fallback: `llm`).
- `GCLLM_MODEL`: default model for `gcllm` (fallback: `gemini/gemini-flash-lite-latest` for `llm`, or the backend's default).
- `GCLLM_DEFAULT_ACTION`: default commit prompt action (`y`/`yes`, `e`/`edit`, `n`/`no`, `a`/`abort`; fallback: `n`).
- `GCLLM_JUDGE`: default model for `gcllm evals judge` (fallback: `gemini/gemini-flash-latest` for `llm`, or the backend's default).
- `GCLLM_DB`: SQLite database path (default: `~/.local/share/gcllm/gcllm.db`).
