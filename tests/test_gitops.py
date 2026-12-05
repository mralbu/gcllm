from pathlib import Path

import pytest

from gcllm import gitops

from .conftest import run_git


def test_staged_reports_every_kind_of_change(repo: Path) -> None:
    (repo / "app.py").write_text("def main():\n    return 2\n")
    (repo / "added.py").write_text("x = 1\ny = 2\n")
    (repo / "blob.bin").write_bytes(bytes(range(256)) * 4)
    run_git(repo, "mv", "notes.txt", "docs.txt")
    run_git(repo, "add", "--all")
    change = gitops.staged(repo)
    by_path = {f.path: f for f in change.files}
    assert (by_path["app.py"].status, by_path["app.py"].added, by_path["app.py"].removed) == (
        "M",
        1,
        1,
    )
    assert by_path["added.py"].status == "A"
    assert by_path["blob.bin"].binary
    assert (by_path["docs.txt"].status, by_path["docs.txt"].old_path) == ("R", "notes.txt")
    assert change.lines_added == 3
    assert change.base == gitops.head(repo)
    assert "+    return 2" in change.diff
    assert "GIT binary patch" in change.patch


def test_staged_with_nothing_staged(repo: Path) -> None:
    with pytest.raises(gitops.GitError, match="nothing staged"):
        gitops.staged(repo)


def test_staged_before_the_first_commit(tmp_path: Path) -> None:
    run_git(tmp_path, "init", "--quiet")
    (tmp_path / "a.txt").write_text("a\n")
    run_git(tmp_path, "add", "--all")
    change = gitops.staged(tmp_path)
    assert change.base == gitops.EMPTY_TREE
    assert gitops.pre_image(tmp_path, change.base, "a.txt") is None


def test_repo_root_outside_a_repository(tmp_path: Path) -> None:
    with pytest.raises(gitops.GitError, match="not inside a git repository"):
        gitops.repo_root(tmp_path)


def test_commit_and_history(repo: Path) -> None:
    (repo / "app.py").write_text("def main():\n    return 3\n")
    run_git(repo, "add", "--all")
    before = gitops.head(repo)
    sha = gitops.commit(repo, "Return three\n\nBecause two was wrong.")
    assert sha != before
    assert gitops.recent_subjects(repo, 5) == ["Return three", "Add app"]
    entries = gitops.history(repo, "ada@example.com", 10, None)
    assert [e.message.splitlines()[0] for e in entries] == ["Return three", "Add app"]
    assert gitops.history(repo, "someone@else", 10, None) == []
    change = gitops.commit_change(repo, sha)
    assert change.base == before
    assert [f.path for f in change.files] == ["app.py"]
    assert gitops.pre_image(repo, change.base, "app.py") == b"def main():\n    return 1\n"
    root = gitops.commit_change(repo, entries[-1].sha)
    assert root.base == gitops.EMPTY_TREE


def test_repo_id_is_the_same_in_a_clone(repo: Path, tmp_path: Path) -> None:
    clone = tmp_path / "clone"
    run_git(tmp_path, "clone", "--quiet", str(repo), str(clone))
    assert gitops.repo_id(clone) == gitops.repo_id(repo)
