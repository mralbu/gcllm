# Splitting commits

When you have several unrelated changes in your working tree, `gcllm split` inspects all of them and proposes a sequence of atomic commits grouped by file.

## Preview a split plan

Start with `--dry-run` to see how `gcllm` would group your changes without touching git:

```sh
gcllm split --dry-run
```

Example output:

```text
Proposed split (2 commits, 840 ms):

1. refactor: extract diff filtering helper
   - src/gcllm/git.py
   - tests/test_git.py
   Why: Moves noise-file exclusion into a shared helper with its unit tests.

2. docs: document split workflow
   - docs/split.md
   Why: Standalone documentation update.
```

## Create the commits

Run `gcllm split` without `--dry-run` to review the plan and confirm once before creating the commits:

```sh
gcllm split
```

Pass `-y` / `--yes` to skip the confirmation prompt:

```sh
gcllm split -y
```

You can also pick a different model or custom split prompt:

```sh
gcllm split -m gemini/gemini-flash-latest
gcllm split -p ./my-split-prompt.md
```

## How it works

1. Inspects **all** working-tree changes — staged, unstaged, and untracked files (excluding diff contents for lock and minified files).
2. Asks the model for a structured plan with a Conventional Commit message, file list, and short rationale per commit.
3. Validates that every changed file is assigned to **exactly one** commit (no missing, duplicated, or invented paths) and warns if any message fails the format check.
4. After you confirm, resets the git index (`git reset`) and stages and commits each group in order.

## Notes and limitations

- **File-level grouping:** `gcllm split` assigns whole files to commits; it does not split individual hunks within a single file.
- **Index is reset:** Any partial staging you had before confirming is replaced by the planned file groups. Your working-tree file contents are untouched.
- **Merge conflicts:** `gcllm split` refuses to run if the repository has unresolved merge conflicts.
