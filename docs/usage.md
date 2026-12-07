# Daily usage

`gcllm` drafts [Conventional Commit](https://www.conventionalcommits.org/) messages from your git diff using [`llm`](https://llm.datasette.io/) by default, with optional `claude` and `agy` CLI backends.

## Draft and commit staged changes

Stage your changes as usual, then run `gcllm`:

```sh
git add -u
gcllm
```

`gcllm` prints the draft and asks what to do:

```text
feat: add retry backoff to webhook delivery

Commit? [y]es / [e]dit / [n]o / [a]bort [n]:
```

- **`y`** — commit immediately with the drafted message.
- **`e`** — open the draft in your git editor (`git commit -e`) so you can tweak it before committing.
- **`n`** or **`a`** — abort without committing (default; see [Configuration](configuration.md) to change `default_action`).

Every run is recorded in your local SQLite database along with whether you **accepted**, **edited**, or **aborted** the draft, plus a deterministic format check. Pass `--no-log` to skip logging a single commit:

```sh
gcllm --no-log
```

## Pick a model, backend, or prompt

Override the configured model or prompt for a single command:

```sh
gcllm -m qwen3:1.7b
gcllm -p ./my-prompt.md
```

By default, `gcllm` delegates to `llm`, so any model name `llm` recognizes works (cloud or local via `llm-gemini`, `llm-ollama`, `llm-gguf`, etc.).

To route a command to another supported CLI backend, prefix the model spec:

```sh
gcllm -m claude               # Claude CLI default model
gcllm -m claude:haiku         # specific Claude model
gcllm -m agy                  # agy CLI default model
gcllm -m agy:gemini-flash     # specific agy model
gcllm -m llm:qwen3:1.7b       # explicit `llm` override
```

To switch the default backend for unprefixed models, set `backend` in `config.toml` or `GCLLM_BACKEND` (see [Configuration](configuration.md)).

## Print a draft without committing

Use `gcllm draft` to write a commit message directly to stdout without committing or logging.

From staged changes:

```sh
gcllm draft
```

From any piped diff:

```sh
git diff HEAD~1 | gcllm draft
git show abc1234 | gcllm draft -m qwen3:1.7b
```

This is useful in scripts, editor integrations, or when you want to preview a message before staging.

## What gets sent to the model

To keep prompts fast and focused, `gcllm` automatically:

- Sends `git diff --staged --stat` alongside the diff.
- Excludes noisy generated files (`*.lock`, `*lock.json`, `*lock.yaml`, `go.sum`, `*.min.js`, `*.min.css`, `*.map`, `*.snap`).
- Caps diff input at 24,000 characters.
- Strips `<think>...</think>` blocks and Markdown code fences from the model's reply.
