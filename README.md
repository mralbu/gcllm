# gcllm

[![CI](https://github.com/mralbu/gcllm/actions/workflows/ci.yml/badge.svg)](https://github.com/mralbu/gcllm/actions/workflows/ci.yml)

Commit messages written by a small language model that runs on your own machine, with a local
log of every proposal, LLM-as-a-judge labels, and export to [Harbor](https://harborframework.com)
datasets built from your own commits.

```console
$ git add -u
$ gcllm
✓ Staged: 2 file(s), +14 -3
  Generating commit message...

Response (1.2 s):
feat: add a retry to the model download

Commit with this message? [y]es / [e]dit / [r]egenerate / [n]o: y
[3f2a91c] feat: add a retry to the model download
```

Nothing leaves the machine: the model, the log and the judge are all local unless you point
gcllm at a remote server yourself.

## Installation

```sh
uv tool install "gcllm[local,report] @ git+https://github.com/mralbu/gcllm"
gcllm models pull  # downloads the model (639 MB), also happens on first use
```

- `local` runs GGUF models in-process through `llama-cpp-python`. Where no prebuilt wheel
  exists for your platform, installing it compiles llama.cpp, which needs a C/C++ compiler and
  takes a couple of minutes.
- `report` adds polars for `gcllm evals report`.
- Without `local`, gcllm can use any OpenAI-compatible server instead (Ollama, `llama-server`,
  LM Studio): see [Configuration](#configuration).

It needs Python 3.13 or later, git, and a Unix system (developed and tested on Linux; macOS
should work, Windows does not: the model server listens on a Unix socket).

## Hardware

gcllm is meant for machines without a GPU. Measured on a 4-core x86 virtual machine, CPU only:

| | Model | On disk | Own memory | Resident | Time |
|---|---|---|---|---|---|
| Commit messages | Qwen3 0.6B (Q8) | 0.64 GB | 1.0 GB | 1.65 GB | 0.6 to 1.8 s per message with the server running |
| Judge | Qwen3 4B (Q4_K_M) | 2.5 GB | 3.3 GB | 5.7 GB | about 25 s per message |

"Own memory" is what the server allocates and the system cannot take back while it runs.
"Resident" is what a process monitor shows: it adds the model file, which stays mapped after
loading and which the system reclaims when it needs the memory. On a machine with 4 GB the
commit-message model is comfortable and the judge is not: point `[judge]` at a smaller model
(`qwen3-1.7b`, a weaker judge) or at another machine's OpenAI-compatible server.

The model for commit messages stays loaded in a background server for half an hour after its
last use (`idle_timeout`), then the memory is returned; `gcllm stop` returns it at once. The
judge runs only during `gcllm evals label`, which first stops the other server so that only one
model is in memory, and stops its own when it is done.

## Two seconds

A message may take `max_seconds`, 2 by default. On a CPU the time goes into reading the diff:
this machine reads 350 to 550 tokens a second with the small model, depending on what else is
running, and writes about 45, so a diff that fills the 2048-token context takes four to six
seconds. gcllm therefore measures how fast your machine runs the model (once before the first
message, then with every message), works out how many tokens fit in nine tenths of the time
(the machine may be busier than when it was measured), and shows the model that much: the list
of files, then as much of each file's diff as fits. When it cut something it says so, and the
log keeps the whole change for the judge and for later evals. `gcllm config show` prints the
measured speed and the prompt size it allows.

What that bought here, on eleven real commits of 1 to 21 files:

| | Time, from typing `gcllm` to the message |
|---|---|
| Server running | 0.6 to 1.8 s (median 1.6 s) |
| Server stopped, model file still in the system's cache | 1.6 to 1.9 s (median 1.7 s) |
| Very first use | 4.3 s, of which 2.3 s measure the machine |
| Server stopped, model file not in the cache (after a reboot) | several seconds more, to read 0.64 GB from disk |

So the limit held in these runs whether or not the server was loaded, as long as the model
file was in the system's cache; a restarted server reads less of the diff to make up for its
start, which is why the server stays loaded for half an hour. It is a target, not a guarantee:
a start after a reboot cannot be made to fit, a model that returns nothing usable is asked
again, and a machine that got busy since the last measurement is slower than planned. Two
seconds are also not free: a commit with a long diff is described from its beginning. See
[what the limit costs](#what-the-benchmark-says) below, and choose:

```sh
gcllm config set generation.max_seconds 4    # more of the diff, slower
gcllm config set generation.max_seconds 0    # no limit: all that fits the context
gcllm --max-seconds 0                        # for one commit
gcllm config set server.idle_timeout 300     # give the memory back sooner
```

The limit applies to the local backend (gcllm does not know how fast another server is) and
not to `--reasoning`, which takes about ten times longer whatever the diff.

## Usage

| Command | What it does |
|---|---|
| `gcllm` | Propose a message for the staged changes; accept, edit, regenerate or decline; commit |
| `gcllm --yes` / `--dry-run` | Commit without asking / only print the message |
| `gcllm --reasoning` | Let the model think first (about ten times slower) |
| `gcllm config show` / `set KEY VALUE` / `edit` / `path` | See and change the settings |
| `gcllm prompts list` / `show [NAME]` / `edit NAME` | The instructions the model gets, and writing your own |
| `gcllm models list` / `pull [NAME]` | The local models, and downloading one |
| `gcllm stop` | Stop the model server now |
| `gcllm logs list` / `show ID` / `stats` | Inspect the log |
| `gcllm evals import [REPO...]` | Add repositories' existing commits to the log |
| `gcllm evals run` | Generate a candidate for each logged change, without committing |
| `gcllm evals label` | Grade every ungraded message with the judge model |
| `gcllm evals report` | Scores by kind of message, model, prompt and time limit |
| `gcllm evals export OUT` | Write the labelled dataset: JSON lines, or Harbor tasks |
| `gcllm completions SHELL` | Shell completion for bash, zsh or fish |

`gcllm COMMAND --help` lists every option. `gcllm skill` prints a Markdown guide to the CLI for
people and coding agents (an [agent skill](https://docs.claude.com/en/docs/claude-code/skills)),
and `gcllm skill --install` installs it into `~/.claude/skills/gcllm/`.

## Models

```console
$ gcllm models list
qwen3-0.6b     639 MB  downloaded      generation
qwen3-1.7b    1834 MB  not downloaded
qwen3-4b      2497 MB  not downloaded  judge
$ gcllm config set generation.model qwen3-1.7b
$ gcllm models pull
```

Two settings name a model: `generation.model` writes the commit messages and `judge.model`
grades them. Each takes a name from the list above or the path of any GGUF file you have.
`--model` overrides it for one run, which is how `gcllm evals run` compares models. To use a
model served by something else (Ollama, `llama-server`, LM Studio, a remote machine), set
`generation.backend` or `judge.backend` to `openai` and `base_url` to its address; `model` is
then that server's name for it:

```sh
gcllm --backend openai --model qwen3:0.6b                  # once, Ollama's default address
gcllm config set generation.backend openai                 # for good
gcllm config set generation.base_url http://127.0.0.1:8080/v1
```

## Prompts

What a message looks like is decided by the prompt: the instructions the model gets before the
change. It is a setting, `generation.prompt`, and you can write your own.

By default messages follow [Conventional Commits](https://www.conventionalcommits.org):
`type: summary`, where the type says what kind of change it is.

| Type | The change |
|---|---|
| `feat` | adds a feature |
| `fix` | corrects a bug |
| `docs` | touches documentation only |
| `test` | touches tests only |
| `refactor` | restructures code that behaves the same |
| `perf` | makes code faster |
| `build` | is about dependencies or the build system |
| `ci` | is about continuous integration |
| `style` | is formatting only |
| `chore` | is anything else |

The summary is one imperative phrase in lower case, the whole line at most 72 characters,
without a period. gcllm puts the case right itself (`Feat: Add x` becomes `feat: add x`). The
default asks for no scope (`fix(ci):`), no `!` for a breaking change and no body: a model
this small guesses them. Add them when you edit the message (`e`), or ask for them in a prompt
of your own and measure what you get.

```console
$ gcllm prompts list
commit-v1          built in
commit-v2          built in
conventional-v1    built in  in use (the default for this model)
conventional-v2    built in
$ gcllm prompts show                      # the text of the one in use
$ gcllm prompts edit team --use           # write your own, starting from the one in use
$ gcllm config set generation.prompt commit-v2
$ gcllm --prompt commit-v2                # for one commit
```

| Prompt | Messages | For |
|---|---|---|
| `conventional-v1` | `feat: add a retry to the model download` | `qwen3-0.6b`: it names example verbs, which the smallest model needs |
| `conventional-v2` | the same | every other model: larger ones take the example verbs for types (`add: ...`) |
| `commit-v1`, `commit-v2` | `Add a retry to the model download` | the same pair, for repositories without types |

Left empty, `generation.prompt` follows the model. Your own prompts are Markdown files in
`~/.config/gcllm/prompts/`: `gcllm prompts edit NAME` creates one as a copy of the prompt in
use (or of `--from OTHER`) and opens it in your editor; `generation.prompt` then takes its
name. The path of any other `.md` file works too. A prompt holds the instructions only: gcllm
adds the list of files and the diff.

A prompt of yours is logged as `NAME@hash`, a new one every time you edit it, so the evals keep
the messages of each wording apart: `gcllm evals run --prompt team`, then
`gcllm evals label` and `gcllm evals report`, tell you whether an edit helped. That is worth
doing: models this small follow short, plain instructions, repeat examples word for word, and
change their answers with the wording more than one would expect (the two wordings that ship
were the best of seven tried on the commits [below](#what-the-benchmark-says)). The server
remembers the prompt while it runs, so a long one costs time only on the first message.

## The log

Every proposed message is appended to `~/.local/share/gcllm/turns.jsonl`: the prompt the model
saw, its reply, the settings, how long it took, and what you did with it (`accepted`, `edited`,
`regenerated`, `declined`). Regenerations of the same change share a `session_id`. Next to it,
`snapshots/` keeps what is needed to rebuild each change later: the earlier version of every
touched file and the staged patch (changes over 2 MB are logged without a snapshot).

`gcllm evals import` gives the log a head start from history: each commit becomes a turn whose
message is the one a person wrote (`outcome = "human"`). By default it takes your own commits
(your git `user.email`), the newest 200 of each repository you name.

The files are readable by you only, and hold source code from your repositories: treat them
like the repositories themselves. Set `enabled = false` under `[log]` to turn logging off.

## Evals: your commits as a benchmark

```sh
gcllm evals import ~/code/a ~/code/b    # 1. collect changes with messages you wrote
gcllm evals run                         # 2. what does the configured model write for them?
gcllm evals run --model qwen3-1.7b      #    ... and another model
gcllm evals run --prompt ./mine.md      #    ... and another prompt
gcllm evals run --max-seconds 0         #    ... and without the time limit
gcllm evals label                       # 3. grade everything (a local judge)
gcllm evals report                      # 4. compare
gcllm evals export commits.jsonl        # 5. keep the labelled dataset
```

`evals run` covers every committed change in the log, so runs are compared on the same
changes. A run is identified by its model, prompt and time limit: repeating one only fills in
what is missing. None of this needs Harbor or Docker.

The judge answers each criterion of a rubric with a one-sentence reason and a verdict, as JSON
constrained by a schema; `labels.jsonl` gets one record per message with per-criterion scores
and their weighted mean. Two rubrics are built in:

- `commit-v1` grades a message on its own: is it *accurate* (says nothing the diff does not
  contain, weight 2), does it name the *main change*, is it *specific*. It is used for the
  messages that were committed: yours, and the proposals you accepted.
- `candidate-v1` grades a message against the one that was committed for the same change: is it
  *accurate* (weight 2), does it describe the *same change* as the reference, even in other
  words or with less detail (weight 2), is it *specific*. It is used for everything else:
  proposals you regenerated or declined, drafts you edited, and `evals run` candidates.

Rubrics are TOML files in [Rewardkit's judge format](https://docs.harborframework.com/rewardkit/judge-criteria);
pass your own with `--rubric`. Labels are keyed by message, rubric text and judge model, so
running `gcllm evals label` again only grades what is new.

`gcllm evals report` groups the graded messages by what happened to them (accepted, edited
before and after your edit, regenerated, declined, written by hand, eval candidate), model,
prompt, time limit and rubric, with the mean score, the pass rate of each criterion and the
median time a message took. Scores from the two rubrics are not comparable with each other;
the criteria they share are. `--csv FILE` writes one row per graded message for your own
analysis.

`gcllm evals export OUT` writes one JSON object per committed change: the file list and diff,
the committed message and its label, and every other message proposed for it with its model,
prompt, time limit, seconds and label. `--repo`, `--source` and `--min-score` select;
changes that look like they hold a credential are left out unless you pass `--allow-secrets`.

### What the benchmark says

Twelve commits of one repository (5 to 21 files each, so every one is longer than two seconds
of reading), each candidate graded by Qwen3 4B against the message that was really committed
(`candidate-v1`), on the 4-core machine above:

| Model | Prompt | Time limit | Score | Accurate | Same change | Specific | Median time |
|---|---|---|---|---|---|---|---|
| Qwen3 1.7B | `commit-v2` | none | 0.87 | 1.00 | 0.75 | 0.83 | 5.8 s |
| Qwen3 1.7B | `conventional-v2` | none | 0.72 | 0.75 | 0.67 | 0.75 | 5.3 s |
| Qwen3 0.6B | `commit-v1` | 4 s | 0.68 | 0.67 | 0.75 | 0.58 | 2.4 s |
| Qwen3 0.6B | `commit-v1` | none | 0.67 | 0.67 | 0.67 | 0.67 | 3.0 s |
| Qwen3 1.7B | `commit-v2` | 4 s | 0.57 | 0.67 | 0.42 | 0.67 | 2.7 s |
| Qwen3 0.6B | `conventional-v1` | none | 0.53 | 0.50 | 0.50 | 0.67 | 3.0 s |
| Qwen3 1.7B | `commit-v2` | 2 s | 0.48 | 0.67 | 0.25 | 0.58 | 1.3 s |
| Qwen3 0.6B | `commit-v2` | none | 0.45 | 0.58 | 0.25 | 0.58 | 3.1 s |
| Qwen3 0.6B | `commit-v2` | 2 s | 0.43 | 0.50 | 0.33 | 0.50 | 1.5 s |
| Qwen3 1.7B | `conventional-v2` | 2 s | 0.42 | 0.50 | 0.25 | 0.58 | 1.4 s |
| Qwen3 0.6B | `commit-v1` | 2 s | 0.40 | 0.42 | 0.33 | 0.50 | 1.8 s |
| **Qwen3 0.6B** | **`conventional-v1`** | **2 s (the default)** | **0.35** | 0.33 | 0.25 | 0.58 | 1.5 s |

Time is the model's alone, without starting `gcllm`. What it shows:

- **Two seconds cost quality on large commits.** With `commit-v1` the small model scored 0.35,
  0.52 and 0.40 in three runs that differed in how much of the limit was used (1.3, 2.0 and
  1.8 s); without a limit the same model and prompt score 0.67. The model describes what it
  read, and in two seconds it reads the file list and the first few hundred tokens of a diff.
  Commits that fit in the time lose nothing.
- **Four seconds buy it back** for the small model: 0.68, the same as no limit, in 2.4 s. (The
  rows with a limit were measured while the budget was still cautious, which is why their
  times are well under the limit; they would read a little more now.)
- **The larger model is better only when it may take its time**: 0.87 and never inaccurate, at
  about 6 s a message here. Under a limit it is slower at reading, sees less, and loses.
- **The prompt has to suit the model.** `commit-v1` names example verbs, which the 0.6B model
  needs (0.67 against 0.45 with `commit-v2`) and the 1.7B model copies (0.07 in an earlier
  run). The same holds for the two `conventional` prompts. That is why the default prompt
  follows the model.
- **A type costs a little.** The `conventional` prompts score 0.05 to 0.15 below the plain
  ones in the same conditions: the model has one more thing to get right, and the judge fails
  a message whose type is wrong ("feat: fix ..."). The form holds: every message of the default
  was `type: summary` here, and 46 of the 48 across the four rows. The type is less reliable.
  It matched the one of the commit's author in 8 of 11 commits for the default and 9 of 11 for
  the 1.7B model without a limit, but 9 of those 11 commits are `feat`, and `feat` is what the
  models answer most: they tell `ci` and `docs` changes apart, and rarely say `fix`,
  `refactor` or `chore`. Read the type before you accept; `gcllm config set generation.prompt
  commit-v1` goes back to plain subjects.

Twelve commits of one repository are a smoke test: a difference of 0.1 is noise, as the three
runs of `commit-v1` show. The hand-written messages score 0.92 on the other rubric, which is
not comparable. Import a few hundred of your own commits before believing any of this for
your work.

A judge this small is a rough instrument. In a spot check, the 4B judge scored hand-written
messages 1.0 and the same messages moved onto other commits 0.2, where a 1.7B judge could not
tell them apart; that is 15 judgments, not a calibration. Each label keeps the judge's reasons:
read some with `gcllm logs show ID`, and look at what your accepted and declined messages score,
before trusting an average.

## Harbor datasets

Optional: gcllm does not use Harbor itself. The export is for running the same changes as
agent tasks in a benchmark harness.

```sh
gcllm evals export ./commit-tasks --format harbor --min-score 0.75
harbor run -p ./commit-tasks -a oracle             # the reference solution should score 1
harbor run -p ./commit-tasks -a AGENT -m MODEL
```

Each committed change becomes one [Harbor task](https://docs.harborframework.com/tasks/overview):

```
project-1a2b3c4d/
├── instruction.md            commit the staged changes in /app with a good message
├── task.toml                 metadata: repository, outcome, judge score, the model's candidates
├── environment/
│   ├── Dockerfile
│   └── fixture/              the touched files as they were, the staged patch, setup.sh
├── solution/                 solve.sh commits message.txt, the message that was really used
└── tests/
    ├── test.sh               scores 0 unless exactly the staged change was committed, once
    ├── checks.py             Rewardkit checks: subject length, body separation, no leftovers
    ├── judge.toml            the `candidate-v1` rubric, run by Rewardkit's judge
    ├── reference.txt         the message that was really committed, for the judge to compare
    └── change.diff           the change as the judge sees it
```

The task holds only the files the change touched, not the repository. The reference message is
always one a person committed (written, accepted or edited), never a judge's suggestion.

The tasks' judge is reached through an OpenAI-compatible endpoint. By default that is a local
model on the Docker host, `openai/qwen3:4b` at `http://host.docker.internal:11434/v1` (Ollama's
port); `GCLLM_JUDGE`, `GCLLM_JUDGE_BASE_URL` and `GCLLM_JUDGE_API_KEY` in the environment of
`harbor run` choose another. `--no-judge` exports tasks graded by the deterministic checks
alone.

Left out, with a count and the reason: changes that were never committed, changes with symbolic
links or submodules, and changes that look like they hold a credential (key and token patterns,
files such as `.env` or `*.pem`). The check for credentials is a pattern match: read a dataset
before you publish it.

## Configuration

```sh
gcllm config show                              # every setting and its value, and what is running
gcllm config set generation.max_seconds 3      # change one
gcllm config edit                              # or edit the file
```

The file is `~/.config/gcllm/config.toml`, every key optional. The main ones, with their
defaults:

```toml
[generation]
backend = "local"            # or "openai": any OpenAI-compatible server
model = "qwen3-0.6b"         # a name from `gcllm models list`, or the path of a .gguf file
base_url = "http://127.0.0.1:11434/v1"   # openai backend
api_key_env = ""             # name of the environment variable holding the key, if any
prompt = ""                  # see `gcllm prompts list`; empty: what suits the model
max_seconds = 2.0            # time a message may take; 0: no limit
temperature = 0.7
max_tokens = 64
style_examples = 0           # recent subjects shown to the model; small models copy them

[server]
n_ctx = 2048                 # context in tokens; about 230 MB of memory per 2048 (0.6B model)
n_threads = 0                # 0: automatic (all of up to 4 logical CPUs, else half, at most 8)
idle_timeout = 1800          # seconds before the model server exits

[judge]
backend = "local"
model = "qwen3-4b"
samples = 1                  # judge calls per message; the median is kept

[log]
enabled = true
snapshots = true
```

### Shell completion

```sh
eval "$(gcllm completions bash)"   # ~/.bashrc
eval "$(gcllm completions zsh)"    # ~/.zshrc
gcllm completions fish > ~/.config/fish/completions/gcllm.fish
```

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
