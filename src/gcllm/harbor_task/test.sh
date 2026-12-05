#!/bin/bash
# Verifier. The agent must have added exactly one commit, holding exactly the staged change;
# then Rewardkit grades the commit message (checks.py, and judge.toml if the task has one).
set -uo pipefail
app=${GCLLM_APP:-/app}
tests=${GCLLM_TESTS:-/tests}
logs=${GCLLM_LOGS:-/logs/verifier}
rewardkit=${GCLLM_REWARDKIT:-python -m rewardkit}
mkdir -p "$logs"

fail() {
    echo "FAILED: $1"
    echo '{"reward": 0.0}' > "$logs/reward.json"
    exit 0
}

head=$(git -C "$app" rev-parse --verify --quiet HEAD) || fail "the repository has no commit"
parent=$(git -C "$app" rev-parse --verify --quiet "HEAD^") || fail "no commit was added"
[ "$parent" = "$(cat "$tests/expected_base")" ] \
    || fail "expected exactly one new commit on top of the existing one"
[ "$(git -C "$app" rev-parse "$head^{tree}")" = "$(cat "$tests/expected_tree")" ] \
    || fail "the commit does not hold exactly the staged changes"

mkdir -p "$app/.gcllm"
git -C "$app" log -1 --format=%B "$head" > "$app/.gcllm/message.txt"
cp "$tests/change.diff" "$app/.gcllm/change.diff"
exec $rewardkit "$tests" --workspace "$app" --output "$logs/reward.json"
