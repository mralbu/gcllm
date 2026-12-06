"""Tests for commit split planning, validation, and execution."""

import subprocess
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gcllm import git, runner, split

_FILE_PATH = st.from_regex(r"[a-z][a-z0-9_/-]{0,20}\.[a-z]{1,4}", fullmatch=True)
_UNIQUE_FILES = st.lists(_FILE_PATH, min_size=1, max_size=8, unique=True)


def _init_repo(path: Path) -> Path:
    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Tester"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.com"], check=True)
    return path


def test_load_builtin_split_prompt() -> None:
    spec = runner.load_prompt("split")
    assert spec.name == "split"
    assert "Conventional Commits" in spec.text
    assert "do not over-split" in spec.text


@given(
    files=_UNIQUE_FILES,
    data=st.data(),
)
def test_validate_plan_accepts_any_valid_partition(files: list[str], data: st.DataObject) -> None:
    num_groups = data.draw(st.integers(min_value=1, max_value=len(files)))
    # Assign each file to a group, ensuring every group gets at least one file.
    groups: list[list[str]] = [[files[i]] for i in range(num_groups)]
    for path in files[num_groups:]:
        target = data.draw(st.integers(min_value=0, max_value=num_groups - 1))
        groups[target].append(path)

    raw = {
        "commits": [
            {
                "message": f"feat: update group {idx}",
                "files": group,
                "rationale": f"Group {idx} changes belong together.",
            }
            for idx, group in enumerate(groups, start=1)
        ]
    }
    commits, warnings = split.validate_plan(raw, files)
    assert len(commits) == num_groups
    assert warnings == ()
    assigned = [path for item in commits for path in item.files]
    assert sorted(assigned) == sorted(files)


@given(files=st.lists(_FILE_PATH, min_size=2, max_size=8, unique=True))
def test_validate_plan_rejects_omitted_files(files: list[str]) -> None:
    raw = {
        "commits": [
            {"message": "feat: partial change", "files": files[:-1], "rationale": "partial"}
        ]
    }
    with pytest.raises(split.SplitError, match="omitted"):
        split.validate_plan(raw, files)


@given(files=_UNIQUE_FILES)
def test_validate_plan_rejects_duplicate_files(files: list[str]) -> None:
    raw = {
        "commits": [
            {"message": "feat: first", "files": files, "rationale": "all"},
            {"message": "chore: dup", "files": [files[0]], "rationale": "dup"},
        ]
    }
    with pytest.raises(split.SplitError, match="multiple commits"):
        split.validate_plan(raw, files)


@given(files=_UNIQUE_FILES)
def test_validate_plan_rejects_unknown_files(files: list[str]) -> None:
    raw = {
        "commits": [
            {
                "message": "feat: with ghost",
                "files": [*files, "nonexistent/ghost_file.txt"],
                "rationale": "extra",
            }
        ]
    }
    with pytest.raises(split.SplitError, match="unknown file"):
        split.validate_plan(raw, files)


@given(
    files=_UNIQUE_FILES,
    diff_len=st.integers(min_value=0, max_value=5000),
)
def test_format_split_input_lists_every_file(files: list[str], diff_len: int) -> None:
    changes = [git.FileChange(path=path, status="M", diff="+" + ("x" * diff_len)) for path in files]
    formatted = split.format_split_input(changes, max_chars=2000)
    for path in files:
        assert path in formatted


def test_validate_plan_malformed_and_format_warning() -> None:
    with pytest.raises(split.SplitError, match="non-empty `commits`"):
        split.validate_plan({"commits": []}, ["a.py"])
    with pytest.raises(split.SplitError, match="must be an object"):
        split.validate_plan({"commits": ["bad"]}, ["a.py"])
    with pytest.raises(split.SplitError, match="empty `message`"):
        split.validate_plan({"commits": [{"message": "  ", "files": ["a.py"]}]}, ["a.py"])
    with pytest.raises(split.SplitError, match="at least one file"):
        split.validate_plan({"commits": [{"message": "feat: ok", "files": []}]}, ["a.py"])

    commits, warnings = split.validate_plan(
        {"commits": [{"message": "Updated a.", "files": ["a.py"], "rationale": "test"}]},
        ["a.py"],
    )
    assert len(commits) == 1
    assert len(warnings) == 1
    assert "not_conventional" in warnings[0]


def test_execute_plan_handles_staged_unstaged_untracked_deletes_and_renames(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    (repo / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "old.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (repo / "remove.py").write_text("unused = True\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "chore: initial"], check=True)

    # Create mixed working-tree changes: staged edit, staged rename, unstaged delete, untracked doc.
    (repo / "keep.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "keep.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "mv", "old.py", "new.py"], check=True)
    (repo / "remove.py").unlink()
    (repo / "docs.md").write_text("# Notes\n", encoding="utf-8")

    changes = git.working_tree_changes(repo)
    assert {c.path for c in changes} == {"keep.py", "new.py", "remove.py", "docs.md"}

    plan = split.SplitPlan(
        commits=(
            split.PlannedCommit(
                message="refactor: rename old module and drop unused file",
                files=("new.py", "remove.py"),
                rationale="Cleanup modules first.",
            ),
            split.PlannedCommit(
                message="feat: update keep value and document notes",
                files=("keep.py", "docs.md"),
                rationale="Feature update with docs.",
            ),
        ),
        latency_ms=150,
    )
    outcomes = split.execute_plan(repo, plan, changes)
    assert len(outcomes) == 2
    assert all(o.committed and o.sha is not None for o in outcomes)

    # Working tree should now be completely clean.
    with pytest.raises(git.GitError, match="working tree is clean"):
        git.working_tree_changes(repo)

    log = subprocess.run(
        ["git", "-C", str(repo), "log", "--pretty=%s", "-n", "2"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert log == [
        "feat: update keep value and document notes",
        "refactor: rename old module and drop unused file",
    ]


def test_execute_plan_on_unborn_branch(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    (repo / "a.py").write_text("a = 1\n", encoding="utf-8")
    (repo / "b.py").write_text("b = 2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "a.py"], check=True)

    changes = git.working_tree_changes(repo)
    plan = split.SplitPlan(
        commits=(
            split.PlannedCommit(message="feat: add a", files=("a.py",), rationale="a"),
            split.PlannedCommit(message="feat: add b", files=("b.py",), rationale="b"),
        ),
        latency_ms=50,
    )
    seen: list[str | None] = []
    outcomes = split.execute_plan(repo, plan, changes, on_commit=lambda o: seen.append(o.message))
    assert len(outcomes) == 2
    assert seen == ["feat: add a", "feat: add b"]
    with pytest.raises(git.GitError, match="working tree is clean"):
        git.working_tree_changes(repo)


def test_execute_plan_does_not_stage_copy_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged_calls: list[list[str]] = []
    monkeypatch.setattr(git, "unstage_all", lambda _repo: None)
    monkeypatch.setattr(git, "stage_files", lambda _repo, paths: staged_calls.append(list(paths)))
    monkeypatch.setattr(
        git,
        "commit",
        lambda _repo, msg, *, edit=False: git.CommitOutcome(committed=True, sha="abc", message=msg),
    )

    changes = [
        git.FileChange(path="orig.py", status="M", diff="+1"),
        git.FileChange(path="copy.py", status="C", diff="+1", old_path="orig.py"),
    ]
    plan = split.SplitPlan(
        commits=(
            split.PlannedCommit(message="feat: add copy", files=("copy.py",), rationale="copy"),
            split.PlannedCommit(message="fix: update orig", files=("orig.py",), rationale="orig"),
        ),
        latency_ms=10,
    )
    split.execute_plan(tmp_path, plan, changes)
    assert staged_calls == [["copy.py"], ["orig.py"]]


def test_execute_plan_reports_partial_progress_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(git, "unstage_all", lambda _repo: None)
    monkeypatch.setattr(git, "stage_files", lambda _repo, _paths: None)
    calls = 0

    def flaky_commit(_repo: Path, msg: str, *, edit: bool = False) -> git.CommitOutcome:
        nonlocal calls
        calls += 1
        if calls == 1:
            return git.CommitOutcome(committed=True, sha="1111111", message=msg)
        return git.CommitOutcome(committed=False, sha=None, message=None)

    monkeypatch.setattr(git, "commit", flaky_commit)
    changes = [
        git.FileChange(path="a.py", status="A", diff="+a"),
        git.FileChange(path="b.py", status="A", diff="+b"),
    ]
    plan = split.SplitPlan(
        commits=(
            split.PlannedCommit(message="feat: add a", files=("a.py",), rationale="a"),
            split.PlannedCommit(message="feat: add b", files=("b.py",), rationale="b"),
        ),
        latency_ms=10,
    )
    reported: list[str | None] = []
    with pytest.raises(git.GitError, match=r"commit 2/2 failed \(1 already created\)"):
        split.execute_plan(tmp_path, plan, changes, on_commit=lambda o: reported.append(o.message))
    assert reported == ["feat: add a"]
