import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from gcllm import gitops
from gcllm.store import Store, Turn, new_id, now

from .conftest import run_git


def turn(**changes: object) -> Turn:
    base = Turn(
        turn_id=new_id(),
        session_id=new_id(),
        seq=0,
        timestamp=now(),
        source="gcllm",
        repo_name="project",
        repo_id="abc",
        base="0" * 40,
        files=["a.py"],
        lines_added=1,
        lines_removed=0,
        prompt="Diff:\n+x",
        truncated=False,
        message="Add x",
        outcome="accepted",
    )
    return replace(base, **changes)


@given(st.text(), st.text(), st.sampled_from(["accepted", "declined", "regenerated"]))
def test_turns_round_trip(message: str, prompt: str, outcome: str) -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp))
        first = turn(message=message, prompt=prompt, outcome=outcome)
        second = turn(message="other", params={"seed": 3})
        store.append_turn(first)
        store.append_turn(second)
        assert list(store.turns()) == [first, second]


def test_files_are_private(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    store.append_turn(turn())
    assert store.turns_file.stat().st_mode & 0o777 == 0o600
    assert store.root.stat().st_mode & 0o777 == 0o700


def test_fields_from_a_newer_version_are_ignored(tmp_path: Path) -> None:
    store = Store(tmp_path)
    record = asdict(turn()) | {"added_in_a_newer_version": 1}
    store.turns_file.write_text(json.dumps(record) + "\n")
    assert next(iter(store.turns())).message == "Add x"


def test_labels_round_trip(tmp_path: Path) -> None:
    store = Store(tmp_path)
    assert list(store.labels()) == []
    store.append_label({"turn_id": "t", "score": 1.0})
    assert list(store.labels()) == [{"turn_id": "t", "score": 1.0}]


def rebuild(members: dict[str, bytes], target: Path) -> None:
    """Recreate the pre-image as a repository and stage the snapshot's patch in it."""
    target.mkdir()
    run_git(target, "init", "--quiet")
    for name, data in members.items():
        if name.startswith("pre/"):
            path = target / name.removeprefix("pre/")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    (target / "staged.patch").write_bytes(members["staged.patch"])
    run_git(target, "add", "--all", "--", ".", ":!staged.patch")
    subprocess.run(["git", "-C", str(target), "apply", "--index", "staged.patch"], check=True)


def test_a_snapshot_rebuilds_the_staged_change(repo: Path, tmp_path: Path) -> None:
    (repo / "app.py").write_text("def main():\n    return 2\n")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "new.py").write_text("x = 1\n")
    (repo / "blob.bin").write_bytes(bytes(range(256)))
    run_git(repo, "rm", "--quiet", "notes.txt")
    run_git(repo, "add", "--all")
    change = gitops.staged(repo)
    store = Store(tmp_path / "data")
    name = store.save_snapshot(repo, change, "session", limit=1_000_000)
    assert name == "session.tar.gz"
    members = store.load_snapshot(name)
    assert set(members) == {"staged.patch", "manifest.json", "pre/app.py", "pre/notes.txt"}
    rebuilt = tmp_path / "rebuilt"
    rebuild(members, rebuilt)
    assert (rebuilt / "app.py").read_text() == "def main():\n    return 2\n"
    assert (rebuilt / "pkg" / "new.py").read_text() == "x = 1\n"
    assert (rebuilt / "blob.bin").read_bytes() == bytes(range(256))
    assert not (rebuilt / "notes.txt").exists()


def test_a_snapshot_over_the_limit_is_not_saved(repo: Path, tmp_path: Path) -> None:
    (repo / "app.py").write_text("x" * 5000)
    run_git(repo, "add", "--all")
    store = Store(tmp_path / "data")
    assert store.save_snapshot(repo, gitops.staged(repo), "s", limit=100) is None
    assert not store.snapshots_dir.exists()
