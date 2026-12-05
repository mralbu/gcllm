---
name: gcllm
description: >-
  Local LLM commit messages, with logs, judge labels and Harbor dataset export. Use when running the `gcllm` command or answering
  questions about it.
---

# gcllm

Local LLM commit messages, with logs, judge labels and Harbor dataset export.

Install with `uv tool install 'gcllm[local,report]'` (or, inside the project, run it as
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
| `logs show TURN_ID` | Print one turn as JSON, with its judge labels and the judge's reasons (the id may be a prefix) |
| `logs stats` | Counts, acceptance and edit rates, latency |
| `judge [-n N] [--source S] [--rubric FILE] [--samples N]` | Label turns with an LLM judge; labelled turns are skipped |
| `judge --backend openai --base-url URL --model ID` | Judge with an OpenAI-compatible server instead of the local judge model |
| `eval [-n N] [--source S] [--backend B] [--model M]` | Generate a message for each committed change in the log, without committing (source `eval`) |
| `report [--csv FILE]` | Judge scores by kind of message and model (needs the `report` extra) |
| `export harbor OUT [--repo R] [--exclude-repo R] [--source S] [--min-score X]` | Write a Harbor dataset: one task per committed change |
| `export harbor OUT --no-judge` / `--allow-secrets` / `--org NAME` / `--rubric FILE` | Tasks graded by checks only / keep changes that may hold a credential / task name prefix / the tasks' rubric |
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

gcllm eval --model qwen3-1.7b        # what would another model have written?
gcllm judge --source eval
gcllm report                         # accepted, edited, by hand, eval candidates: mean scores
```

## Harbor dataset

`gcllm export harbor OUT` writes one task directory per change that was committed (an accepted
or edited gcllm message, or an imported commit). A task holds only the files the change
touched: its image rebuilds them in `/app` with the change staged, the instruction asks for one
commit, and `solution/` commits the message that was really used. The verifier gives 0 unless
exactly the staged change was committed in one new commit, then grades the message with
Rewardkit: `tests/checks.py` (form) and `tests/judge.toml` (the rubric `gcllm judge` uses).

```sh
gcllm export harbor ./commit-tasks --min-score 0.75   # only well-judged reference messages
harbor run -p ./commit-tasks -a oracle                 # sanity check with the reference solution
harbor run -p ./commit-tasks -a AGENT -m MODEL
```

The tasks' judge defaults to a local model served on the Docker host (`openai/qwen3:4b` at
`http://host.docker.internal:11434/v1`, Ollama's port); set `GCLLM_JUDGE`,
`GCLLM_JUDGE_BASE_URL` and `GCLLM_JUDGE_API_KEY` to use another. Changes with symbolic links or
submodules, changes that may hold a credential, and changes too large to snapshot are left out;
the command says how many and why.

The judge is a larger local model (`qwen3-4b`: 2.5 GB on disk, 3.3 GB of its own memory while it
runs, 5.7 GB resident with the model file mapped); `gcllm judge` stops the commit-message server first and stops its own server when done.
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
