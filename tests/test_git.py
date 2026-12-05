"""Tests for git helpers against real temporary git repositories."""

import subprocess
from pathlib import Path

import pytest

from gcllm import git


def _init_repo(path: Path) -> Path:
    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Tester"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.com"], check=True)
    return path


def test_staged_change_filters_noise_and_errors_when_empty(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    with pytest.raises(git.GitError, match="nothing staged"):
        git.staged_change(repo)

    (repo / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (repo / "uv.lock").write_text("huge lockfile\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    change = git.staged_change(repo)
    assert change.repo == repo.name
    assert "app.py" in change.diff
    assert "huge lockfile" not in change.diff


def test_iter_history_and_head_sha(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    assert git.head_sha(repo) is None
    assert git.user_email(repo) == "test@example.com"

    (repo / "a.txt").write_text("one\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "feat: add a"], check=True)

    (repo / "b.txt").write_text("two\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "b.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "feat: add b"], check=True)

    assert git.head_sha(repo) is not None
    commits = list(git.iter_history(repo, limit=10, author="test@example.com"))
    assert [c.message for c in commits] == ["feat: add b", "feat: add a"]
    assert all("diff --git" in c.diff for c in commits)


def test_iter_history_handles_plus_in_author_email(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    email = "1636597+mralbu@users.noreply.github.com"
    subprocess.run(["git", "-C", str(repo), "config", "user.email", email], check=True)
    (repo / "x.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "x.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "feat: add x"], check=True)

    commits = list(git.iter_history(repo, limit=10, author=email))
    assert [c.message for c in commits] == ["feat: add x"]


def test_commit_without_editor_creates_commit(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "hello.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "hello.txt"], check=True)

    outcome = git.commit(repo, "feat: add hello", edit=False)
    assert outcome.committed is True
    assert outcome.sha is not None
    assert outcome.message == "feat: add hello"
    assert git.head_sha(repo) == outcome.sha
