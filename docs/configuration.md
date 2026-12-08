# Configuration & prompts

`gcllm` works out of the box with sensible defaults. When you want to pin a local model, change the default commit action, or customize prompts, configure it via `config.toml` or environment variables.

## Precedence

Settings resolve in order from highest to lowest priority:

**CLI flag → environment variable → `config.toml` → built-in default**

## Managing `config.toml`

By default, the config file lives at `~/.config/gcllm/config.toml` (respecting `$XDG_CONFIG_HOME`, or overridden with `$GCLLM_CONFIG`).

```sh
gcllm config path             # print resolved path to config.toml
gcllm config show             # print effective values and where each came from
gcllm config init             # create a starter config.toml (asks before overwriting)
gcllm config init -y          # overwrite without confirmation
gcllm config edit             # open config.toml in $EDITOR and validate on save
gcllm config edit commit      # copy (if needed) and open prompts/commit.md in $EDITOR
```

## Settings reference

| `config.toml` key | Environment variable | Default | Description |
| --- | --- | --- | --- |
| `backend` | `GCLLM_BACKEND` | `llm` | Default CLI backend for unprefixed models: `llm`, `claude`, or `agy`. Prefix any model with `llm:`, `claude:`, or `agy:` to override. |
| `model` | `GCLLM_MODEL` | `gemini/gemini-flash-lite-latest` | Default model for `gcllm`, `draft`, and `split` (defaults to the backend's own default for `claude`/`agy`). |
| `prompt` | — | `commit` | Built-in prompt name or path to a `.md` file for commit drafting. |
| `split_prompt` | — | `split` | Built-in prompt name or path to a `.md` file for `gcllm split`. |
| `default_action` | `GCLLM_DEFAULT_ACTION` | `y` | Default choice at the commit prompt: `y`/`yes`, `e`/`edit`, `n`/`no`, or `a`/`abort`. |
| `judge_model` | `GCLLM_JUDGE` | `gemini/gemini-flash-latest` | Default model for `gcllm evals judge` (defaults to the backend's own default for `claude`/`agy`). |
| `judge_prompt` | — | `judge` | Built-in prompt name or path to a `.md` file for judging. |
| `db` | `GCLLM_DB` | `~/.local/share/gcllm/gcllm.db` | Path to the SQLite database. |
| *(config path)* | `GCLLM_CONFIG` | `~/.config/gcllm/config.toml` | Path to `config.toml` itself. |

Example `config.toml`:

```toml
model = "qwen3:1.7b"
default_action = "e"
judge_model = "gemini/gemini-flash-latest"
```

## Customizing prompts

`gcllm` ships with three built-in prompts: `commit`, `split`, and `judge`.

The quickest way to customize one without touching `config.toml` is `gcllm config edit`:

```sh
gcllm config edit commit      # creates ~/.config/gcllm/prompts/commit.md if missing and opens $EDITOR
gcllm config edit split       # same for split.md
gcllm config edit judge       # same for judge.md
```

Files placed at `~/.config/gcllm/prompts/{commit,split,judge}.md` are **auto-discovered** whenever the corresponding key is not overridden in `config.toml`. Delete the file to revert to the built-in default. Relative prompt paths in `config.toml` (such as `prompt = "prompts/commit.md"`) resolve from the config directory.

Inspect any active or bundled built-in prompt:

```sh
gcllm config prompt                   # active commit prompt
gcllm config prompt split             # active split prompt
gcllm config prompt judge             # active judge prompt
gcllm config prompt commit --builtin  # bundled default commit prompt
gcllm config prompt ./my.md           # any local file
```

To copy all three built-in prompts into `~/.config/gcllm/prompts/` and wire `config.toml` to them with relative paths:

```sh
gcllm config init --prompts
```

Edit those Markdown files freely. Because `gcllm` hashes each prompt's contents (`prompt_sha`), your eval reports automatically track results per prompt version (`commit@a1b2c3`).

## Shell completions

Enable tab completion for your shell:

```sh
# bash (add to ~/.bashrc)
eval "$(gcllm completions bash)"

# zsh (add to ~/.zshrc)
eval "$(gcllm completions zsh)"

# fish
gcllm completions fish > ~/.config/fish/completions/gcllm.fish
```

## Agent skill

`gcllm` bundles a concise `SKILL.md` guide for coding agents:

```sh
gcllm skill                   # print SKILL.md to stdout
gcllm skill --install         # install to ~/.claude/skills/gcllm/SKILL.md
gcllm skill --install --skills-dir /custom/path
```
