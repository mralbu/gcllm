# gcllm

[![CI](https://github.com/mralbu/gcllm/actions/workflows/ci.yml/badge.svg)](https://github.com/mralbu/gcllm/actions/workflows/ci.yml)

Local LLM commit messages, with logs, judge labels and Harbor dataset export.

## Installation

```sh
uv tool install git+https://github.com/mralbu/gcllm
```

## Usage

```sh
gcllm --help
gcllm hello Ada
```

`gcllm skill` prints a Markdown guide to the CLI for people and coding agents
(an [agent skill](https://docs.claude.com/en/docs/claude-code/skills)), and
`gcllm skill --install` installs it into `~/.claude/skills/gcllm/`.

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
