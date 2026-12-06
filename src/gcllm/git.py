"""Git helpers: staged diffs, interactive commit with outcome detection, and history import."""

import fnmatch
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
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


@dataclass(frozen=True)
class FileChange:
    path: str
    status: str
    diff: str
    old_path: str | None = None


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


def prepare_piped_diff(raw: str) -> str:
    """Validate and cap a diff read from stdin for prompt input."""
    if not raw.strip():
        raise GitError("empty diff on stdin")
    return raw[:MAX_DIFF_CHARS]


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


def _is_noise_file(rel_path: str) -> bool:
    name = Path(rel_path).name
    return any(
        fnmatch.fnmatch(name, pat[2:]) or fnmatch.fnmatch(rel_path, pat[2:])
        for pat in NOISE_EXCLUDES
    )


def _parse_porcelain_z(raw: str) -> list[tuple[str, str, str | None]]:
    """Parse `git status --porcelain=v1 -z -uall` output into `(status, path, old_path)` tuples."""
    tokens = raw.split("\x00")
    entries: list[tuple[str, str, str | None]] = []
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        idx += 1
        if not token:
            continue
        xy = token[:2]
        path = token[3:]
        if "U" in xy or xy in {"AA", "DD"}:
            raise GitError(f"unresolved merge conflict in {path}")
        old_path: str | None = None
        if ("R" in xy or "C" in xy) and idx < len(tokens):
            old_path = tokens[idx]
            idx += 1
        entries.append((xy.strip() or "M", path, old_path))
    return entries


def _read_file_preview(repo: Path, rel_path: str, max_bytes: int) -> str:
    target = repo / rel_path
    if not target.is_file():
        return "(not a regular file)"
    raw = target.read_bytes()[:max_bytes]
    if b"\x00" in raw:
        return "(binary file)"
    return raw.decode("utf-8", errors="replace")


def _file_diff(
    repo: Path,
    status: str,
    rel_path: str,
    old_path: str | None,
    *,
    has_head: bool,
) -> str:
    if _is_noise_file(rel_path):
        return "(diff omitted: generated or lock file)"
    if status == "??":
        return f"(untracked file)\n{_read_file_preview(repo, rel_path, MAX_DIFF_CHARS)}"
    pathspecs = [old_path, rel_path] if old_path else [rel_path]
    base_args = ["diff", "HEAD"] if has_head else ["diff", "--staged"]
    diff = _git(repo, *base_args, "--no-color", "--no-ext-diff", "--", *pathspecs).stdout
    if not diff.strip() and not has_head:
        return _read_file_preview(repo, rel_path, MAX_DIFF_CHARS)
    return diff[:MAX_DIFF_CHARS]


def working_tree_changes(repo: Path) -> list[FileChange]:
    """Return all staged, unstaged, and untracked file changes in `repo`."""
    raw = _git(repo, "status", "--porcelain=v1", "-z", "-uall").stdout
    parsed = _parse_porcelain_z(raw)
    if not parsed:
        raise GitError("working tree is clean")
    has_head = head_sha(repo) is not None
    return [
        FileChange(
            path=path,
            status=status,
            diff=_file_diff(repo, status, path, old_path, has_head=has_head),
            old_path=old_path,
        )
        for status, path, old_path in parsed
    ]


def unstage_all(repo: Path) -> None:
    """Clear the index without modifying the working tree."""
    if head_sha(repo) is None:
        _git(repo, "read-tree", "--empty")
    else:
        _git(repo, "reset", "--quiet")


def stage_files(repo: Path, paths: Sequence[str]) -> None:
    """Stage exact paths (including additions, modifications, and deletions)."""
    if not paths:
        raise GitError("no files to stage")
    _git(repo, "add", "-A", "--", *paths)


def user_email(repo: Path) -> str | None:
    """Return git `user.email` configured for `repo`, if any."""
    proc = _git(repo, "config", "user.email", check=False)
    email = proc.stdout.strip()
    return email or None


def _to_utc_iso(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).astimezone(UTC).isoformat(timespec="seconds")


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
            created_at=_to_utc_iso(created_at),
            diff_stat=stat,
            diff=diff[:MAX_DIFF_CHARS],
            message=message.strip(),
        )
