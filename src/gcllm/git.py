"""Git helpers: staged diffs, interactive commit with outcome detection, and history import."""

import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

MAX_DIFF_CHARS = 24_000
NOISE_EXCLUDES: tuple[str, ...] = (
    ":!*.lock",
    ":!*lock.json",
    ":!*lock.yaml",
    ":!go.sum",
    ":!*.min.js",
    ":!*.min.css",
    ":!*.map",
    ":!*.snap",
)


class GitError(Exception):
    """A git command failed or the repository has nothing staged."""


@dataclass(frozen=True)
class StagedChange:
    repo: str
    diff_stat: str
    diff: str

    @property
    def prompt_input(self) -> str:
        combined = f"{self.diff_stat}\n\n{self.diff}" if self.diff_stat else self.diff
        return combined[:MAX_DIFF_CHARS]


@dataclass(frozen=True)
class CommitOutcome:
    committed: bool
    sha: str | None
    message: str | None


@dataclass(frozen=True)
class HistoricalCommit:
    repo: str
    sha: str
    created_at: str
    diff_stat: str
    diff: str
    message: str


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and proc.returncode != 0:
        msg = proc.stderr.strip() or f"git {' '.join(args)} failed"
        raise GitError(msg)
    return proc


def repo_root(path: Path) -> Path:
    """Return the top-level directory of the git repository containing `path`."""
    out = _git(path, "rev-parse", "--show-toplevel").stdout.strip()
    return Path(out)


def head_sha(repo: Path) -> str | None:
    """Return the current HEAD commit SHA, or None on an unborn branch."""
    proc = _git(repo, "rev-parse", "--verify", "HEAD", check=False)
    return proc.stdout.strip() if proc.returncode == 0 else None


def staged_change(repo: Path) -> StagedChange:
    """Read the staged `--stat` and filtered diff, raising GitError if nothing is staged."""
    quiet = _git(repo, "diff", "--staged", "--quiet", check=False)
    if quiet.returncode == 0:
        raise GitError("nothing staged")
    stat = _git(repo, "diff", "--staged", "--stat").stdout.strip()
    diff = _git(
        repo,
        "diff",
        "--staged",
        "--no-color",
        "--no-ext-diff",
        "--",
        ".",
        *NOISE_EXCLUDES,
    ).stdout
    return StagedChange(repo=repo.name, diff_stat=stat, diff=diff[:MAX_DIFF_CHARS])


def commit(
    repo: Path,
    draft: str,
    *,
    edit: bool = True,
    extra_args: tuple[str, ...] = (),
) -> CommitOutcome:
    """Run `git commit` with `draft` (opening the editor when `edit=True`) and report outcome."""
    before = head_sha(repo)
    cmd = ["git", "-C", str(repo), "commit"]
    if edit:
        cmd.append("-e")
    cmd.extend(["-m", draft, *extra_args])
    proc = subprocess.run(cmd, check=False)
    after = head_sha(repo)
    if proc.returncode != 0 or after is None or after == before:
        return CommitOutcome(committed=False, sha=None, message=None)
    final_msg = _git(repo, "log", "-1", "--pretty=%B").stdout.strip()
    return CommitOutcome(committed=True, sha=after, message=final_msg)


def user_email(repo: Path) -> str | None:
    """Return git `user.email` configured for `repo`, if any."""
    proc = _git(repo, "config", "user.email", check=False)
    email = proc.stdout.strip()
    return email or None


def iter_history(
    repo: Path,
    limit: int = 100,
    author: str | None = None,
) -> Iterator[HistoricalCommit]:
    """Yield non-merge commits from `repo`, newest first, with stat and filtered diff."""
    root = repo_root(repo)
    args = ["log", "--no-merges", f"-n{limit}", "--format=%H%x1f%aI%x1f%B%x1e"]
    if author:
        args.extend(["--fixed-strings", f"--author={author}"])
    raw = _git(root, *args).stdout
    for record in raw.split("\x1e"):
        record = record.strip()
        if not record:
            continue
        sha, created_at, message = record.split("\x1f", 2)
        stat = _git(root, "show", "--stat", "--format=", sha).stdout.strip()
        diff = _git(
            root,
            "show",
            "--format=",
            "--no-color",
            "--no-ext-diff",
            sha,
            "--",
            ".",
            *NOISE_EXCLUDES,
        ).stdout
        if not diff.strip():
            continue
        yield HistoricalCommit(
            repo=root.name,
            sha=sha,
            created_at=created_at,
            diff_stat=stat,
            diff=diff[:MAX_DIFF_CHARS],
            message=message.strip(),
        )
