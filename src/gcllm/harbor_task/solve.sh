#!/bin/bash
# Reference solution: commit the staged changes with the message that was really used.
set -euo pipefail
git -C "${GCLLM_APP:-/app}" commit --quiet -F "$(dirname "$0")/message.txt"
