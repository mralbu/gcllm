#!/bin/sh
# Rebuild the repository: the touched files as they were, committed, then the change staged.
# Usage: setup.sh [DIRECTORY]   (default /app)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
app=${1:-/app}
mkdir -p "$app"
cd "$app"
git init --quiet --initial-branch=main
git config user.name "Dev"
git config user.email "dev@example.com"
git config core.autocrlf false
git config core.fileMode false
if [ -d "$here/pre" ]; then
    cp -R "$here/pre/." .
    git add --all --force
fi
@EXECUTABLES@
GIT_AUTHOR_NAME=Dev GIT_AUTHOR_EMAIL=dev@example.com GIT_AUTHOR_DATE=2000-01-01T00:00:00Z \
GIT_COMMITTER_NAME=Dev GIT_COMMITTER_EMAIL=dev@example.com \
GIT_COMMITTER_DATE=2000-01-01T00:00:00Z \
    git commit --quiet --allow-empty --no-verify --no-gpg-sign -m "Earlier work"
git apply --index "$here/staged.patch"
