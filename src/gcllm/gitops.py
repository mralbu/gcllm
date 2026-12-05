"""Everything gcllm asks of git: staged changes, pre-images, history and committing."""

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


class GitError(Exception):
    """git failed, or the working directory is not usable (no repo, nothing staged)."""


@dataclass(frozen=True)
class FileChange:
    path: str
    added: int  # -1 for a binary file
    removed: int
    status: str  # A, M, D, R, C, T as git reports it
    old_path: str | None = None

    @property
    def binary(self) -> bool:
        return self.added < 0


@dataclass(frozen=True)
class Change:
    """One set of changes to describe: the staged index, or a commit from history."""

    repo_name: str
    repo_id: str  # hash of the repository's root commit: stable across clones
    base: str  # commit (or the empty tree) the change applies to
    files: tuple[FileChange, ...]
    patch: str  # full patch with binary data, as `git apply` needs it
    diff: str  # the textual diff shown to the model, one line of context

    @property
    def lines_added(self) -> int:
        return sum(max(f.added, 0) for f in self.files)

    @property
    def lines_removed(self) -> int:
        return sum(max(f.removed, 0) for f in self.files)


def git(repo: Path, *args: str, check: bool = True, binary: bool = False) -> str:
    """Run git in `repo` and return its output."""
    cmd = ["git", "-c", "core.quotepath=off", "-C", str(repo), *args]
    try:
        done = subprocess.run(cmd, capture_output=True, check=False)
    except FileNotFoundError as err:
        raise GitError("git is not installed") from err
    if check and done.returncode != 0:
        raise GitError(done.stderr.decode("utf-8", "replace").strip() or f"git {args[0]} failed")
    if binary:
        return done.stdout.decode("latin-1")
    return done.stdout.decode("utf-8", "replace")


def repo_root(cwd: Path) -> Path:
    try:
        return Path(git(cwd, "rev-parse", "--show-toplevel").strip())
    except GitError as err:
        raise GitError("not inside a git repository") from err


def head(repo: Path) -> str | None:
    """The current commit, or None before the first commit."""
    out = git(repo, "rev-parse", "--verify", "--quiet", "HEAD", check=False).strip()
    return out or None


def repo_id(repo: Path) -> str:
    """A stable, anonymous id: a hash of the oldest root commit (of the path if there is none)."""
    roots = git(repo, "rev-list", "--max-parents=0", "HEAD", check=False).split()
    seed = sorted(roots)[0] if roots else str(repo.resolve())
    return hashlib.sha256(seed.encode()).hexdigest()[:16]


def _changes(numstat: str, name_status: str) -> tuple[FileChange, ...]:
    """Join `--numstat -z` and `--name-status -z` output (same order) into file changes."""
    statuses: list[tuple[str, str | None]] = []
    fields = [f for f in name_status.split("\0") if f]
    i = 0
    while i < len(fields):
        code = fields[i][0]
        renamed = code in "RC"
        statuses.append((code, fields[i + 1] if renamed else None))
        i += 3 if renamed else 2
    files: list[FileChange] = []
    fields = numstat.split("\0")
    i = 0
    while i < len(fields) and fields[i]:
        added, removed, path = fields[i].split("\t", 2)
        if not path:  # rename or copy: the old and new paths follow as separate fields
            path = fields[i + 2]
            i += 2
        i += 1
        status, old = statuses[len(files)] if len(files) < len(statuses) else ("M", None)
        files.append(
            FileChange(
                path=path,
                added=-1 if added == "-" else int(added),
                removed=-1 if removed == "-" else int(removed),
                status=status,
                old_path=old,
            )
        )
    return tuple(files)


def _change(repo: Path, base: str, target: tuple[str, ...]) -> Change:
    """The change from `base` to `target` (`--cached`, or a commit)."""
    spec = (*target, "-M", "--no-color", "--no-ext-diff")
    files = _changes(
        git(repo, "diff", *spec, "--numstat", "-z"),
        git(repo, "diff", *spec, "--name-status", "-z"),
    )
    return Change(
        repo_name=repo.name,
        repo_id=repo_id(repo),
        base=base,
        files=files,
        patch=git(repo, "diff", *spec, "--binary", "--full-index", binary=True),
        diff=git(repo, "diff", *spec, "-U1"),
    )


def staged(repo: Path) -> Change:
    """The staged changes."""
    change = _change(repo, head(repo) or EMPTY_TREE, ("--cached",))
    if not change.files:
        raise GitError("nothing staged: use `git add` first")
    return change


def commit_change(repo: Path, sha: str) -> Change:
    """The change a commit made relative to its first parent."""
    parents = git(repo, "rev-list", "--parents", "-n", "1", sha).split()[1:]
    base = parents[0] if parents else EMPTY_TREE
    return _change(repo, base, (base, sha))


def pre_image(repo: Path, base: str, path: str) -> bytes | None:
    """The content of `path` at `base`, or None if it did not exist there."""
    if base == EMPTY_TREE:
        return None
    try:
        return git(repo, "cat-file", "blob", f"{base}:{path}", binary=True).encode("latin-1")
    except GitError:
        return None


def file_mode(repo: Path, base: str, path: str) -> str | None:
    """The git mode of `path` at `base`: 100644, 100755, 120000 (link) or 160000 (submodule)."""
    if base == EMPTY_TREE:
        return None
    out = git(repo, "ls-tree", base, "--", path, check=False).split()
    return out[0] if out else None


def recent_subjects(repo: Path, count: int, before: str = "HEAD") -> list[str]:
    """Subject lines of the latest commits reachable from `before`, newest first."""
    if count <= 0:
        return []
    out = git(repo, "log", f"-n{count}", "--no-merges", "--format=%s", before, check=False)
    return [line for line in out.splitlines() if line.strip()]


def commit(repo: Path, message: str) -> str:
    """Commit the staged changes with `message` and return the new commit's id."""
    git(repo, "commit", "--quiet", "-m", message)
    sha = head(repo)
    assert sha is not None  # a commit was just created
    return sha


@dataclass(frozen=True)
class HistoryEntry:
    sha: str
    timestamp: str  # ISO 8601 author date
    message: str


def history(repo: Path, author: str | None, limit: int, since: str | None) -> list[HistoryEntry]:
    """Non-merge commits, newest first, optionally by one author."""
    args = ["log", "--no-merges", "--format=%H%x1f%aI%x1f%B%x1e", f"-n{limit}"]
    if author:
        args.append(f"--author={author}")
    if since:
        args.append(f"--since={since}")
    entries = []
    for record in git(repo, *args, check=False).split("\x1e"):
        parts = record.strip("\n").split("\x1f")
        if len(parts) == 3 and parts[2].strip():
            entries.append(HistoryEntry(parts[0], parts[1], parts[2].strip()))
    return entries


def user_email(repo: Path) -> str | None:
    return git(repo, "config", "user.email", check=False).strip() or None
