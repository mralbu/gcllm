"""Tests for git helpers against real temporary git repositories."""

import os
import subprocess
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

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


@given(
    items=st.lists(
        st.tuples(
            st.sampled_from(["M ", " M", "A ", "D ", "??", "R "]),
            st.from_regex(r"[a-z][a-z0-9_ /-]{0,20}\.[a-z]{1,4}", fullmatch=True),
        ),
        min_size=1,
        max_size=6,
    )
)
def test_parse_porcelain_z_roundtrip(items: list[tuple[str, str]]) -> None:
    chunks: list[str] = []
    expected: list[tuple[str, str, str | None]] = []
    for idx, (xy, path) in enumerate(items):
        chunks.append(f"{xy} {path}\x00")
        old_path: str | None = None
        if "R" in xy:
            old_path = f"orig_{idx}.txt"
            chunks.append(f"{old_path}\x00")
        expected.append((xy.strip(), path, old_path))

    assert git._parse_porcelain_z("".join(chunks)) == expected


def test_working_tree_changes_unborn_branch_and_noise_files(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    with pytest.raises(git.GitError, match="working tree is clean"):
        git.working_tree_changes(repo)

    (repo / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (repo / "uv.lock").write_text("huge lockfile\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "app.py"], check=True)

    changes = git.working_tree_changes(repo)
    by_path = {c.path: c for c in changes}
    assert set(by_path) == {"app.py", "uv.lock"}
    assert "print('hi')" in by_path["app.py"].diff
    assert "omitted" in by_path["uv.lock"].diff

    with pytest.raises(git.GitError, match="unresolved merge conflict"):
        git._parse_porcelain_z("UU conflict.py\x00")


@given(raw=st.text())
def test_prepare_piped_diff_properties(raw: str) -> None:
    if not raw.strip():
        with pytest.raises(git.GitError, match="empty diff on stdin"):
            git.prepare_piped_diff(raw)
    else:
        prepared = git.prepare_piped_diff(raw)
        assert prepared == raw[: git.MAX_DIFF_CHARS]
        assert len(prepared) <= git.MAX_DIFF_CHARS


def test_prepare_piped_diff_truncates_large_input() -> None:
    oversized = "a" * (git.MAX_DIFF_CHARS + 500)
    assert len(git.prepare_piped_diff(oversized)) == git.MAX_DIFF_CHARS


def test_unstage_all_works_on_unborn_branch(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    target = repo / "new.py"
    target.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "new.py"], check=True)

    git.unstage_all(repo)

    assert target.read_text(encoding="utf-8") == "x = 1\n"
    with pytest.raises(git.GitError, match="nothing staged"):
        git.staged_change(repo)


@given(
    dt=st.datetimes(
        min_value=datetime(2000, 1, 1),
        max_value=datetime(2100, 1, 1),
        timezones=st.integers(min_value=-12, max_value=14).map(
            lambda h: timezone(timedelta(hours=h))
        ),
    )
)
def test_to_utc_iso_preserves_instant_in_utc(dt: datetime) -> None:
    normalized = git._to_utc_iso(dt.isoformat(timespec="seconds"))
    assert normalized.endswith("+00:00")
    assert datetime.fromisoformat(normalized) == dt.replace(microsecond=0).astimezone(UTC)


def test_iter_history_normalizes_timestamps_to_utc(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "tz.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "tz.txt"], check=True)
    env = {**os.environ, "GIT_AUTHOR_DATE": "2026-06-01T20:00:00-03:00"}
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "feat: add tz"], check=True, env=env)

    commits = list(git.iter_history(repo, limit=1))
    assert len(commits) == 1
    assert commits[0].created_at == "2026-06-01T23:00:00+00:00"
