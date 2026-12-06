# Evaluating models

`gcllm` includes a lightweight evaluation loop so you can test small/local models and custom prompts on your own git history (or an external dataset), hand-label a sample, and calibrate an LLM judge.

## Workflow overview

1. **Import** past commits into SQLite.
2. **Run** candidate models across those commits (with automatic format checks).
3. **Review** a sample by hand to spot failure modes and build a calibration set.
4. **Judge** all runs with a stronger model and check its agreement with your hand labels.
5. **Report** side-by-side metrics across models and prompts.

---

## 1. Import commits

Import your own commits from one or more local git repositories (default: 100 non-merge commits per repo, filtered to your `git config user.email`):

```sh
gcllm evals import ~/git/repo-a ~/git/repo-b --limit 100
```

Running `evals import` with no repository paths imports from the current repository. Re-running it is idempotent — already-imported `(repo, sha)` pairs are skipped.

To include commits from other authors:

```sh
gcllm evals import ~/git/repo-a --all-authors
gcllm evals import ~/git/repo-a --author "someone@example.com"
```

### Importing a JSONL dataset

You can also import an external benchmark (such as a slice of CommitBench). Use `--db` before the subcommand to keep it in a separate database:

```sh
gcllm --db bench.db evals import --jsonl commitbench-100.jsonl
gcllm --db bench.db evals import --jsonl commitbench-100.jsonl --limit 50
```

Each line must be a JSON object with a non-empty `diff` string. Optional fields:

| Field | Alias | Notes |
| --- | --- | --- |
| `diff` | — | **Required.** Unified diff text (capped at 24,000 chars). |
| `repo` | `project` | Defaults to the JSONL filename stem. |
| `sha` | `hash` | Used to deduplicate re-imports. |
| `message` | `human_message` | Reference commit message for review and judging. |
| `diff_stat` | — | Optional diff summary shown to the model and judge. |
| `created_at` | `date` | ISO timestamp. |

## 2. Benchmark candidate models

Run one or more models across all commits not yet evaluated for that `(model, prompt)` pair:

```sh
gcllm evals run -m gemini/gemini-flash-lite-latest
gcllm evals run -m qwen3:0.6b
gcllm evals run -m qwen3:1.7b -p ./my-prompt.md --limit 50
```

Runs are resumable — if you interrupt or add more commits later, re-running only evaluates the missing commits.

Every draft is automatically scored with deterministic **rule checks**:

- Single line (no multi-line body)
- No Markdown code fences (`` ``` ``)
- Subject length ≤ 72 characters
- No trailing period
- Valid Conventional Commits prefix (`feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, optional `(scope)` and `!`)

## 3. Hand-review drafts

Hand-label a small sample (e.g. 25 drafts) to understand real failure modes and create a ground-truth set for judge calibration:

```sh
gcllm evals review --limit 25
gcllm evals review -m qwen3:1.7b --limit 25
```

For each draft, `gcllm` shows the diff stat, reference message, and candidate message, then prompts:

- **`y`** — pass
- **`n`** — fail
- **`d`** — display the diff (up to 3,000 chars) and re-prompt
- **`s`** — skip (default)
- **`q`** — quit

After `y` or `n`, you can enter an optional one-line note describing why it passed or failed.

## 4. Grade with an LLM judge

Score all ungraded runs with a judge model (defaults to `judge_model` / `$GCLLM_JUDGE` / `gemini/gemini-flash-latest`):

```sh
gcllm evals judge
gcllm evals judge -m gemini/gemini-flash-latest -p ./my-judge.md --limit 50
```

The judge evaluates three binary criteria:

- **`accurate`** (weight 2) — says nothing the diff does not contain; type and claims match the diff.
- **`main_change`** (weight 2) — captures the primary purpose of the change, consistent with the reference message.
- **`specific`** (weight 1) — concrete enough to tell what changed.

A run **passes** if both `accurate` and `main_change` are true; its score is the weighted average `(2*accurate + 2*main_change + specific) / 5`.

When you have hand-reviewed runs in the database, `evals judge` automatically prints calibration stats comparing the judge against your human labels:

```text
Calibration vs human (25 runs): 88.0% agreement (TP=16 TN=6 FP=2 FN=1)
```

## 5. Compare models and prompts

Print a summary table grouped by `(model, prompt@sha)`:

```sh
gcllm evals report
gcllm evals report --csv results.csv
```

Columns:

- **N** — number of runs
- **Rules** — percentage passing all deterministic format checks
- **Human** — percentage passing your hand reviews
- **Judge** — mean judge score (`0.00`–`1.00`)
- **Med ms** — median generation latency in milliseconds
