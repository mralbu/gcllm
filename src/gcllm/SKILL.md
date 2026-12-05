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
| `completion SHELL` | Print the completion script for bash, zsh or fish |
| `skill [--install]` | Print this file, or install it as an agent skill |

The message is printed on stdout; progress and prompts go to stderr.

## Examples

```sh
git add -u
gcllm                 # propose a message, ask, commit
gcllm --yes           # commit without asking
gcllm --dry-run       # only print the message
```

## Files

| Path | Contents |
|---|---|
| `~/.config/gcllm/config.toml` | Settings: `[generation]`, `[server]`, `[judge]`, `[log]` |
| `~/.cache/gcllm/` | Downloaded models, the server's socket and log |
| `~/.local/share/gcllm/turns.jsonl` | One line per proposed message, with what happened to it |
| `~/.local/share/gcllm/snapshots/` | Pre-images and patch of each change, to rebuild it later |
