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

Response:
Add a retry to the model download

Commit with this message? [y]es / [e]dit / [r]egenerate / [n]o: y
[3f2a91c] Add a retry to the model download
```

Nothing leaves the machine: the model, the log and the judge are all local unless you point
gcllm at a remote server yourself.

## Installation

```sh
uv tool install "gcllm[local,report] @ git+https://github.com/mralbu/gcllm"
gcllm setup        # downloads the model (639 MB), also happens on first use
```

- `local` runs GGUF models in-process through `llama-cpp-python`. Where no prebuilt wheel
  exists for your platform, installing it compiles llama.cpp, which needs a C/C++ compiler and
  takes a couple of minutes.
- `report` adds polars for `gcllm report`.
- Without `local`, gcllm can use any OpenAI-compatible server instead (Ollama, `llama-server`,
  LM Studio): see [Configuration](#configuration).

It needs Python 3.13 or later, git, and a Unix system (developed and tested on Linux; macOS
should work, Windows does not: the model server listens on a Unix socket).

## Hardware

gcllm is meant for machines without a GPU. Measured on a 4-core x86 virtual machine, CPU only:

| | Model | On disk | Own memory | Resident | Time |
|---|---|---|---|---|---|
| Commit messages | Qwen3 0.6B (Q8) | 0.64 GB | 1.0 GB | 1.65 GB | 1.7 s for the first message, 0.5 s for the next ones |
| Judge | Qwen3 4B (Q4_K_M) | 2.5 GB | 3.3 GB | 5.7 GB | 20 to 75 s per message |

"Own memory" is what the server allocates and the system cannot take back while it runs.
"Resident" is what a process monitor shows: it adds the model file, which stays mapped after
loading and which the system reclaims when it needs the memory. On a machine with 4 GB the
commit-message model is comfortable and the judge is not: point `[judge]` at a smaller model
(`qwen3-1.7b`, a weaker judge) or at another machine's OpenAI-compatible server.

The model for commit messages stays loaded in a background server for five minutes after its
last use (`idle_timeout`), then the memory is returned; `gcllm stop` returns it at once. The
judge runs only during `gcllm judge`, which first stops the other server so that only one model
is in memory, and stops its own when it is done.

Long diffs are the slow case: this CPU reads about 250 tokens per second with the small model,
so a diff that fills the default 2048-token context takes about 8 seconds, and one that fills
the judge's 4096 tokens takes the judge several minutes. Diffs that do not fit are clipped, lock files
are summarized, and files that cannot get a useful share are only named.

## Usage

| Command | What it does |
|---|---|
| `gcllm` | Propose a message for the staged changes; accept, edit, regenerate or decline; commit |
| `gcllm --yes` / `--dry-run` | Commit without asking / only print the message |
| `gcllm --reasoning` | Let the model think first (about ten times slower) |
| `gcllm import [REPO]` | Add a repository's existing commits to the log |
| `gcllm logs list` / `show ID` / `stats` | Inspect the log |
| `gcllm judge` | Label unlabelled messages with the judge model |
| `gcllm eval` | Generate a message for each logged change, without committing |
| `gcllm report` | Judge scores by kind of message and model |
| `gcllm export harbor OUT` | Write a Harbor dataset |
| `gcllm info` / `setup` / `stop` | Status, model download, stop the server |

`gcllm COMMAND --help` lists every option. `gcllm skill` prints a Markdown guide to the CLI for
people and coding agents (an [agent skill](https://docs.claude.com/en/docs/claude-code/skills)),
and `gcllm skill --install` installs it into `~/.claude/skills/gcllm/`.

## The log

Every proposed message is appended to `~/.local/share/gcllm/turns.jsonl`: the prompt the model
saw, its reply, the settings, how long it took, and what you did with it (`accepted`, `edited`,
`regenerated`, `declined`). Regenerations of the same change share a `session_id`. Next to it,
`snapshots/` keeps what is needed to rebuild each change later: the earlier version of every
touched file and the staged patch (changes over 2 MB are logged without a snapshot).

`gcllm import` gives the log a head start from history: each commit becomes a turn whose message
is the one a person wrote (`outcome = "human"`). By default it takes your own commits (your git
`user.email`), newest 200.

The files are readable by you only, and hold source code from your repositories: treat them
like the repositories themselves. Set `enabled = false` under `[log]` to turn logging off.

## Judging, evaluating, reporting

```sh
gcllm import ~/code/project        # 1. collect changes with known-good messages
gcllm judge                        # 2. label them (the built-in rubric, a local judge)
gcllm eval --model qwen3-1.7b      # 3. what would another model have written for them?
gcllm judge --source eval          # 4. label those candidates
gcllm report                       # 5. compare
```

The judge answers each criterion of a rubric with a one-sentence reason and a verdict, as JSON
constrained by a schema; `labels.jsonl` gets one record per message with per-criterion scores
and their weighted mean. The built-in rubric asks whether the message is *accurate* (says
nothing the diff does not contain, weight 2), names the *main change*, and is *specific*.
Rubrics are TOML files in [Rewardkit's judge format](https://docs.harborframework.com/rewardkit/judge-criteria);
pass your own with `--rubric`. Labels are keyed by turn, rubric text and judge model, so
running `gcllm judge` again only grades what is new.

`gcllm report` groups the judged messages by what happened to them (accepted, edited before and
after your edit, regenerated, declined, written by hand, eval candidate) and by model, with the
mean score, the pass rate of each criterion and the median time a message took to generate.
`gcllm eval` covers every committed change in the log, so two models run this way are compared
on the same changes. None of this needs Harbor or Docker. `--csv FILE` writes one row per judged message
for your own analysis.

A judge this small is a rough instrument. In a spot check, the 4B judge scored hand-written
messages 1.0 and the same messages moved onto other commits 0.2, where a 1.7B judge could not
tell them apart; that is 15 judgments, not a calibration. On 24 further messages it rejected
wrong ones but its three criteria always agreed with each other, and it passed true but thin
messages such as "Add benchmarks". Each label keeps the judge's reasons: read some with
`gcllm logs show ID`, and look at what your accepted and declined messages score, before
trusting an average.

## Harbor datasets

Optional: gcllm does not use Harbor itself. The export is for running the same changes as
agent tasks in a benchmark harness.

```sh
gcllm export harbor ./commit-tasks --min-score 0.75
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
    ├── judge.toml            the rubric `gcllm judge` uses, run by Rewardkit's judge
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

`~/.config/gcllm/config.toml`, every key optional (defaults shown):

```toml
[generation]
backend = "local"            # or "openai": any OpenAI-compatible server
model = "qwen3-0.6b"         # qwen3-0.6b, qwen3-1.7b, qwen3-4b, or the path of a .gguf file
base_url = "http://127.0.0.1:11434/v1"   # openai backend
api_key_env = ""             # name of the environment variable holding the key, if any
temperature = 0.7
max_tokens = 96
style_examples = 0           # recent subjects shown to the model; small models copy them

[server]
n_ctx = 2048                 # context in tokens; about 230 MB of memory per 2048 (0.6B model)
n_threads = 0                # 0: automatic (all of up to 4 logical CPUs, else half, at most 8)
idle_timeout = 300           # seconds before the model server exits

[judge]
backend = "local"
model = "qwen3-4b"
samples = 1                  # judge calls per message; the median is kept

[log]
enabled = true
snapshots = true
```

To use Ollama instead of the built-in runtime:

```sh
gcllm --backend openai --model qwen3:0.6b
```

### Shell completion

```sh
eval "$(gcllm completion bash)"   # ~/.bashrc
eval "$(gcllm completion zsh)"    # ~/.zshrc
gcllm completion fish > ~/.config/fish/completions/gcllm.fish
```

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
