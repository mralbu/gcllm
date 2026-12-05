---
name: gcllm
description: >-
  Local LLM commit messages, with logs, judge labels and Harbor dataset export. Use when running the `gcllm` command or answering
  questions about it.
---

# gcllm

Local LLM commit messages, with logs, judge labels and Harbor dataset export.

Install with `uv tool install 'gcllm[local]'` (or, inside the project, run it as
`uv run gcllm`). `gcllm --help` and `gcllm COMMAND --help`
list every option.

## Commands

| Command | Description |
|---|---|
| `gcllm` | Write a message for the staged changes; accept, edit, regenerate or decline it; commit |
| `gcllm --yes` | Commit the first message without asking |
| `gcllm --dry-run` | Print a message without committing |
| `gcllm --reasoning` | Let the model think first and show its reasoning (slower) |
| `gcllm --diff` / `--debug` | Print the prompt sent to the model / the raw reply and timings |
| `gcllm --backend openai --base-url URL --model ID` | Use an OpenAI-compatible server instead of the local model |
| `setup [--model NAME]` | Download the local model (also happens on first use) |
| `info` | Print the configuration, the model's location and the server's status |
| `stop` | Stop the background model server, freeing its memory |
| `serve --model PATH` | Run the model server in the foreground |
| `import [REPO] [--author A] [--all-authors] [-n N] [--since DATE]` | Record a repository's existing commits as turns, with the messages people wrote |
| `logs list [-n N] [--source S] [--outcome O]` | List the newest turns |
| `logs show TURN_ID` | Print one turn as JSON (the id may be a prefix) |
| `logs stats` | Counts, acceptance and edit rates, latency |
| `judge [-n N] [--source S] [--rubric FILE] [--samples N]` | Label turns with an LLM judge; labelled turns are skipped |
| `judge --backend openai --base-url URL --model ID` | Judge with an OpenAI-compatible server instead of the local judge model |
| `completion SHELL` | Print the completion script for bash, zsh or fish |
| `skill [--install]` | Print this file, or install it as an agent skill |

The message is printed on stdout; progress and prompts go to stderr.

## Examples

```sh
git add -u
gcllm                 # propose a message, ask, commit
gcllm --yes           # commit without asking
gcllm --dry-run       # only print the message

gcllm import ~/code/project -n 100   # start the log from commits you already wrote
gcllm judge                          # label every unlabelled message (slow on a CPU)
gcllm logs stats
```

The judge is a larger local model (`qwen3-4b`, about 2.5 GB on disk and 3 GB of memory while it
runs); `gcllm judge` stops the commit-message server first and stops its own server when done.
A rubric is a TOML file in Rewardkit's judge format (`[[criterion]]` with `description`, `type`
`binary` or `likert`, optional `name`, `weight`, `negate`; `[scoring] aggregation`
`weighted-mean` or `all-pass`).

## Files

| Path | Contents |
|---|---|
| `~/.config/gcllm/config.toml` | Settings: `[generation]`, `[server]`, `[judge]`, `[log]` |
| `~/.cache/gcllm/` | Downloaded models, the server's socket and log |
| `~/.local/share/gcllm/turns.jsonl` | One line per proposed message, with what happened to it |
| `~/.local/share/gcllm/labels.jsonl` | One line per judged message: per-criterion scores and the total |
| `~/.local/share/gcllm/snapshots/` | Pre-images and patch of each change, to rebuild it later |
