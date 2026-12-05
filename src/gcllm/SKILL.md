---
name: gcllm
description: >-
  Local LLM commit messages, with logs, judge labels and Harbor dataset export. Use when running the `gcllm` command or answering
  questions about it.
---

# gcllm

Local LLM commit messages, with logs, judge labels and Harbor dataset export.

Install with `uv tool install gcllm` (or, inside the project, run it as
`uv run gcllm`). `gcllm --help` and `gcllm COMMAND --help`
list every option.

## Commands

| Command | Description |
|---|---|
| `hello [NAME]` | Print a greeting for NAME (default: world) |
| `completion SHELL` | Print the completion script for bash, zsh or fish |
| `skill [--install]` | Print this file, or install it as an agent skill |

## Examples

```sh
gcllm hello
gcllm hello Ada
```
