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
| `gcllm --reasoning` | Let the model think first and show its reasoning (slower; no time limit) |
| `gcllm --diff` / `--debug` | Print the prompt sent to the model / the raw reply and timings |
| `gcllm --model NAME` / `--prompt NAME` / `--max-seconds N` | Another model, prompt or time limit for this commit only |
| `gcllm --backend openai --base-url URL --model ID` | Use an OpenAI-compatible server instead of the local model |
| `config show` | Every setting with its value (valid TOML), where the files are, the model's state and measured speed |
| `config set KEY VALUE` | Change one setting, e.g. `generation.model qwen3-1.7b`, `generation.max_seconds 3` |
| `config edit` / `config path` | Open `config.toml` in the editor and check it / print where it is |
| `prompts list` | gcllm's prompts and yours, and which one is in use |
| `prompts show [NAME]` | Print a prompt (default: the one in use) |
| `prompts edit NAME [--from OTHER] [--use]` | Open your prompt NAME in the editor, created as a copy of the one in use (or of OTHER); `--use` also selects it |
| `models list` | The models gcllm can download, which are downloaded and which are in use |
| `models pull [NAME]` | Download a model (default: the configured one; also happens on first use) |
| `stop` | Stop the background model server, freeing its memory |
| `logs list [-n N] [--source S] [--outcome O]` | List the newest turns |
| `logs show TURN_ID` | Print one turn as JSON, with its judge labels and the judge's reasons (the id may be a prefix) |
| `logs stats` | Counts, acceptance and edit rates, latency |
| `evals import [REPO...] [--author A] [--all-authors] [-n N] [--since DATE]` | Record existing commits as turns, with the messages people wrote |
| `evals run [-n N] [--source S] [--model M] [--prompt P] [--max-seconds N]` | Generate a candidate for each committed change, without committing; one run per model, prompt and time limit |
| `evals label [-n N] [--source S] [--rubric FILE] [--samples N]` | Grade messages with the LLM judge; graded messages are skipped |
| `evals label --backend openai --base-url URL --model ID` | Judge with an OpenAI-compatible server instead of the local judge model |
| `evals report [--csv FILE]` | Scores by kind of message, model, prompt, time limit and rubric (needs the `report` extra) |
| `evals export OUT [--repo R] [--exclude-repo R] [--source S] [--min-score X] [--allow-secrets]` | Write the dataset as JSON lines: one record per committed change |
| `evals export OUT --format harbor [--org NAME] [--no-judge] [--rubric FILE]` | Write it as Harbor tasks instead: one directory per change |
| `completions SHELL` | Print the completion script for bash, zsh or fish |
| `skill [--install]` | Print this file, or install it as an agent skill |

The message is printed on stdout; progress and prompts go to stderr.

## Examples

```sh
git add -u
gcllm                 # propose a message, ask, commit
gcllm --yes           # commit without asking
gcllm --dry-run       # only print the message

gcllm config show                              # settings, model, measured speed
gcllm config set generation.model qwen3-1.7b   # a larger model for commit messages
gcllm config set generation.max_seconds 3      # let a message take three seconds

gcllm prompts show                             # the instructions the model gets
gcllm prompts edit team --use                  # write your own, starting from those
gcllm config set generation.prompt commit-v2   # plain subjects, without a type

gcllm evals import ~/code/a ~/code/b -n 100    # start the log from commits you already wrote
gcllm evals run --model qwen3-1.7b             # what would another model have written?
gcllm evals run --prompt ./my-prompt.md        # ... or another prompt
gcllm evals label                              # grade everything not graded yet (slow on a CPU)
gcllm evals report                             # compare
gcllm evals export commits.jsonl               # the labelled dataset
```

## Models and settings

Settings live in `config.toml` (`gcllm config path`), sections `[generation]`, `[server]`,
`[judge]` and `[log]`. `[generation] model` and `[judge] model` take a name from
`gcllm models list` or the path of any GGUF file; with `backend = "openai"` they take the model
id of the server at `base_url`. Command-line options override the file for one run.

`[generation] max_seconds` (default 2) is how long a message may take. gcllm measures how fast
the machine reads and writes tokens with the model, and shows the model only as much of the
diff as it can read in that time; it says so when it cut something, and logs the whole change
anyway. `0` removes the limit. The limit applies to the local backend, not with `--reasoning`.
The first message after the server stopped also loads the model: `[server] idle_timeout`
(default 1800 seconds) keeps it loaded between commits.

## Prompts

`[generation] prompt` names the instructions the model gets (the list of files and the diff are
added by gcllm): one of the built-in prompts, one of yours, or the path of a Markdown file.
Empty (the default), it follows the model.

| Prompt | Messages |
|---|---|
| `conventional-v1` (default for `qwen3-0.6b`), `conventional-v2` (default for other models) | Conventional Commits, `type: summary`, with the types feat, fix, docs, test, refactor, perf, build, ci, style and chore; no scope, no body |
| `commit-v1` (for `qwen3-0.6b`), `commit-v2` | A plain subject that starts with a capitalized verb: `Add a retry to the download` |

Your own prompts are the Markdown files of `~/.config/gcllm/prompts/`, named by their file name
without `.md`; a name cannot be that of a built-in prompt. They are logged as `NAME@hash`, a new
version with every edit, so `evals run --prompt NAME` and `evals report` compare wordings.
Whatever the prompt, a subject that starts with a Conventional Commits type is written in lower
case (`Feat: Add x` becomes `feat: add x`) and any other subject starts with a capital.

## Evals

A message that was committed (accepted, edited, or imported from history) is graded on its own,
with the rubric `commit-v1`: accurate, names the main change, specific. Every other message for
a committed change (a regenerated or declined proposal, a draft that was edited, an `evals run`
candidate) is graded against the committed one with `candidate-v1`: accurate, describes the
same change as the reference, specific. `--rubric FILE` uses your own rubric for everything: a
TOML file in Rewardkit's judge format (`[[criterion]]` with `description`, `type` `binary` or
`likert`, optional `name`, `weight`, `negate`; `[scoring] aggregation` `weighted-mean` or
`all-pass`; `[judge] reference` if the criteria compare with the committed message).

The judge is a larger local model (`qwen3-4b`: 2.5 GB on disk, 3.3 GB of its own memory while it
runs, 5.7 GB resident with the model file mapped); `gcllm evals label` stops the commit-message
server first and stops its own server when done.

`evals export OUT` writes one JSON object per line: `change` (file list and diff), `message`
(what was committed) with its `label`, and `candidates` (every other message, with `model`,
`prompt`, `max_seconds`, `seconds` and `label`). Changes that were never committed or that may
hold a credential are left out; the command says how many and why.

## Harbor dataset

`gcllm evals export OUT --format harbor` writes one task directory per committed change. A task
holds only the files the change touched: its image rebuilds them in `/app` with the change
staged, the instruction asks for one commit, and `solution/` commits the message that was
really used. The verifier gives 0 unless exactly the staged change was committed in one new
commit, then grades the message with Rewardkit: `tests/checks.py` (form) and `tests/judge.toml`
(the `candidate-v1` rubric, with the committed message in `tests/reference.txt`).

```sh
gcllm evals export ./commit-tasks --format harbor --min-score 0.75
harbor run -p ./commit-tasks -a oracle                 # sanity check with the reference solution
harbor run -p ./commit-tasks -a AGENT -m MODEL
```

The tasks' judge defaults to a local model served on the Docker host (`openai/qwen3:4b` at
`http://host.docker.internal:11434/v1`, Ollama's port); set `GCLLM_JUDGE`,
`GCLLM_JUDGE_BASE_URL` and `GCLLM_JUDGE_API_KEY` to use another. Changes with symbolic links or
submodules and changes too large to snapshot are also left out.

## Files

| Path | Contents |
|---|---|
| `~/.config/gcllm/config.toml` | Settings: `[generation]`, `[server]`, `[judge]`, `[log]` |
| `~/.cache/gcllm/` | Downloaded models, the server's socket and log, the measured speeds |
| `~/.local/share/gcllm/turns.jsonl` | One line per proposed message, with what happened to it |
| `~/.local/share/gcllm/labels.jsonl` | One line per judged message: per-criterion scores and the total |
| `~/.local/share/gcllm/snapshots/` | Pre-images and patch of each change, to rebuild it later |
