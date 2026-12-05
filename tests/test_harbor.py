import os
import subprocess
import sys
import tomllib
import types
from dataclasses import replace
from pathlib import Path

import pytest
from click.testing import CliRunner

from gcllm import gitops, harbor, importer, judge, session
from gcllm.cli import APP_NAME, cli
from gcllm.config import Config
from gcllm.harbor import Options
from gcllm.store import Store

from .conftest import FakeBackend, run_git

RUBRIC = judge.load_rubric(name=judge.CANDIDATE_RUBRIC)
BINARY = bytes(range(256))


@pytest.fixture
def busy(repo: Path) -> Path:
    """A repository whose last commit modifies, adds, deletes, renames and changes modes."""
    (repo / "tool.sh").write_text("#!/bin/sh\necho one\n")
    (repo / "tool.sh").chmod(0o755)
    (repo / "run.sh").write_text("#!/bin/sh\necho run\n")
    (repo / "logo.bin").write_bytes(BINARY)
    (repo / "old name.txt").write_text("kept\n" * 20)
    (repo / ".gitignore").write_text("*.log\n")
    (repo / "kept.log").write_text("tracked although ignored\n")
    run_git(repo, "add", "--all", "--force")
    run_git(repo, "commit", "--quiet", "-m", "Add tools")
    (repo / "app.py").write_text("def main():\n    return 2\n")
    (repo / "new.py").write_text("VALUE = 1\n")
    (repo / "notes.txt").unlink()
    (repo / "old name.txt").rename(repo / "new name.txt")
    (repo / "tool.sh").write_text("#!/bin/sh\necho two\n")
    (repo / "run.sh").chmod(0o755)
    (repo / "logo.bin").write_bytes(BINARY[::-1])
    (repo / "kept.log").write_text("changed\n")
    run_git(repo, "add", "--all", "--force")
    run_git(repo, "commit", "--quiet", "-m", "Rework the tools\n\nSeveral kinds of change.")
    return repo


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def import_all(repo: Path, store: Store) -> None:
    importer.import_history(repo, store, Config(), importer.ImportOptions())


def export(store: Store, out: Path, **options: object) -> harbor.Report:
    return harbor.export(store, out, RUBRIC, replace(Options(), **options))


def newest_task(out: Path, store: Store) -> Path:
    return out / harbor.task_name(list(store.turns())[-1])


def test_every_commit_becomes_a_task(busy: Path, store: Store, tmp_path: Path) -> None:
    import_all(busy, store)
    report = export(store, tmp_path / "out")
    assert len(report.exported) == 3
    assert not report.skipped
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(report.exported)
    task = newest_task(tmp_path / "out", store)
    found = sorted(str(p.relative_to(task)) for p in task.rglob("*") if p.is_file())
    assert found == [
        "environment/Dockerfile",
        "environment/fixture/pre/app.py",
        "environment/fixture/pre/kept.log",
        "environment/fixture/pre/logo.bin",
        "environment/fixture/pre/notes.txt",
        "environment/fixture/pre/old name.txt",
        "environment/fixture/pre/run.sh",
        "environment/fixture/pre/tool.sh",
        "environment/fixture/setup.sh",
        "environment/fixture/staged.patch",
        "instruction.md",
        "solution/message.txt",
        "solution/solve.sh",
        "task.toml",
        "tests/change.diff",
        "tests/checks.py",
        "tests/expected_base",
        "tests/expected_tree",
        "tests/judge.toml",
        "tests/reference.txt",
        "tests/reward.toml",
        "tests/test.sh",
    ]
    for script in harbor.SCRIPTS:
        assert os.access(task / script, os.X_OK)


def test_task_toml_describes_the_change(busy: Path, store: Store, tmp_path: Path) -> None:
    import_all(busy, store)
    turn = list(store.turns())[-1]
    store.append_label({"turn_id": turn.turn_id, "target": "message", "score": 0.25})
    store.append_label({"turn_id": turn.turn_id, "target": "message", "score": 0.75})
    export(store, tmp_path / "out", org="ada")
    task = newest_task(tmp_path / "out", store)
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["task"]["name"] == f"ada/project-{turn.session_id[:8]}"
    assert config["verifier"]["environment_mode"] == "shared"
    assert config["verifier"]["env"]["REWARDKIT_JUDGE"].startswith("${GCLLM_JUDGE:-")
    wanted = {"source": "history", "outcome": "human", "repo": "project", "files": 8}
    assert wanted.items() <= config["metadata"].items()
    assert config["metadata"]["reference_score"] == 0.75  # the latest label wins
    assert "candidates" not in config["metadata"]
    assert (task / "solution/message.txt").read_text() == (
        "Rework the tools\n\nSeveral kinds of change.\n"
    )
    assert (task / "tests/judge.toml").read_text() == RUBRIC.text
    # The rubric compares the agent's message with the one that was committed.
    assert 'reference = "/tests/reference.txt"' in RUBRIC.text
    assert (task / "tests/reference.txt").read_text() == (
        "Rework the tools\n\nSeveral kinds of change.\n"
    )
    assert (task / "tests/change.diff").read_text().startswith("Files changed:\n- ")
    assert "Write the commit message" not in (task / "tests/change.diff").read_text()


def test_the_fixture_rebuilds_the_commit(busy: Path, store: Store, tmp_path: Path) -> None:
    """Building the task's repository and committing gives the files of the real commit."""
    import_all(busy, store)
    export(store, tmp_path / "out")
    task = newest_task(tmp_path / "out", store)
    app = tmp_path / "app"
    base, tree = harbor.build(task / "environment/fixture", app)
    assert (task / "tests/expected_base").read_text().strip() == base
    assert (task / "tests/expected_tree").read_text().strip() == tree
    # Only the touched files exist, and the index holds exactly what the real commit has.
    real = dict(
        line.split("\t")[::-1] for line in run_git(busy, "ls-tree", "-r", "HEAD").splitlines()
    )
    rebuilt = dict(line.split("\t")[::-1] for line in run_git(app, "ls-files", "-s").splitlines())
    rebuilt = {path: entry.rsplit(" ", 1)[0] for path, entry in rebuilt.items()}
    real = {path: entry.replace(" blob ", " ") for path, entry in real.items()}
    del real[".gitignore"]  # the commit did not touch it, so the task does not carry it
    assert rebuilt == real
    assert rebuilt["tool.sh"].startswith("100755")
    assert rebuilt["run.sh"].startswith("100755")
    assert "notes.txt" not in rebuilt
    assert run_git(app, "log", "--format=%s") == "Earlier work\n"
    status = run_git(app, "status", "--porcelain").splitlines()
    assert len(status) == 8
    assert all(line[1] == " " for line in status)  # everything is staged, nothing else differs


@pytest.fixture
def trial(busy: Path, store: Store, tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    """A task, its repository built in a scratch directory, and the verifier's environment."""
    import_all(busy, store)
    export(store, tmp_path / "out")
    task = newest_task(tmp_path / "out", store)
    app = tmp_path / "app"
    harbor.build(task / "environment/fixture", app)
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GCLLM_APP": str(app),
        "GCLLM_TESTS": str(task / "tests"),
        "GCLLM_LOGS": str(tmp_path / "logs"),
        "GCLLM_REWARDKIT": "echo rewardkit",  # stands in for the grader, which is not installed
    }
    return task, app, env


def verify(task: Path, env: dict[str, str]) -> tuple[str, str | None]:
    done = subprocess.run([str(task / "tests/test.sh")], env=env, capture_output=True, check=True)
    reward = Path(env["GCLLM_LOGS"]) / "reward.json"
    return done.stdout.decode(), reward.read_text() if reward.exists() else None


def test_the_reference_solution_reaches_the_grader(
    trial: tuple[Path, Path, dict[str, str]],
) -> None:
    task, app, env = trial
    subprocess.run([str(task / "solution/solve.sh")], env=env, check=True)
    out, reward = verify(task, env)
    assert out.strip() == (
        f"rewardkit {task / 'tests'} --workspace {app} --output {env['GCLLM_LOGS']}/reward.json"
    )
    assert reward is None  # the grader writes it
    assert (app / ".gcllm/message.txt").read_text() == (
        "Rework the tools\n\nSeveral kinds of change.\n\n"
    )
    assert (app / ".gcllm/change.diff").read_bytes() == (task / "tests/change.diff").read_bytes()


def commit(app: Path, *args: str) -> None:
    run_git(app, "-c", "user.name=Agent", "-c", "user.email=agent@example.com", "commit", *args)


def test_no_commit_scores_zero(trial: tuple[Path, Path, dict[str, str]]) -> None:
    task, _app, env = trial
    out, reward = verify(task, env)
    assert "no commit was added" in out
    assert reward == '{"reward": 0.0}\n'


def test_a_commit_with_other_content_scores_zero(trial: tuple[Path, Path, dict[str, str]]) -> None:
    task, app, env = trial
    (app / "app.py").write_text("def main():\n    return 3\n")
    commit(app, "--quiet", "--all", "-m", "Return three")
    out, reward = verify(task, env)
    assert "does not hold exactly the staged changes" in out
    assert reward == '{"reward": 0.0}\n'


def test_two_commits_score_zero(trial: tuple[Path, Path, dict[str, str]]) -> None:
    task, app, env = trial
    commit(app, "--quiet", "-m", "Rework the tools")
    commit(app, "--quiet", "--allow-empty", "-m", "Another one")
    assert "exactly one new commit" in verify(task, env)[0]


def test_amending_the_base_commit_scores_zero(trial: tuple[Path, Path, dict[str, str]]) -> None:
    task, app, env = trial
    commit(app, "--quiet", "--amend", "-m", "Everything at once")
    assert "no commit was added" in verify(task, env)[0]


def test_the_base_commit_does_not_depend_on_the_users_git_settings(
    trial: tuple[Path, Path, dict[str, str]], tmp_path: Path
) -> None:
    task, _app, env = trial
    settings = tmp_path / "gitconfig"
    settings.write_text("[user]\n\tname = Someone Else\n[commit]\n\tgpgsign = true\n")
    again = tmp_path / "again"
    command = ["sh", str(task / "environment/fixture/setup.sh"), str(again)]
    subprocess.run(command, env={**env, "GIT_CONFIG_GLOBAL": str(settings)}, check=True)
    assert run_git(again, "rev-parse", "HEAD") == (task / "tests/expected_base").read_text()


def test_a_first_commit_can_be_exported(tmp_path: Path, store: Store) -> None:
    repo = tmp_path / "fresh"
    repo.mkdir()
    run_git(repo, "init", "--quiet")
    run_git(repo, "config", "user.name", "Ada")
    run_git(repo, "config", "user.email", "ada@example.com")
    (repo / "README.md").write_text("# Fresh\n")
    run_git(repo, "add", "--all")
    run_git(repo, "commit", "--quiet", "-m", "Start the project")
    import_all(repo, store)
    export(store, tmp_path / "out")
    task = newest_task(tmp_path / "out", store)
    assert not (task / "environment/fixture/pre").exists()
    harbor.build(task / "environment/fixture", tmp_path / "app")
    assert run_git(tmp_path / "app", "ls-files") == "README.md\n"


def staged_session(repo: Path, store: Store, *asks: session.Decision) -> None:
    (repo / "app.py").write_text("def main():\n    return 2\n")
    run_git(repo, "add", "--all")
    queue = list(asks)
    backend = FakeBackend("Update app", "Return two")
    session.run(repo, backend, Config(), lambda _c: queue.pop(0), store=store)


def test_a_gcllm_session_keeps_its_candidates(repo: Path, store: Store, tmp_path: Path) -> None:
    edit = session.Decision("edit", "Return 2 from main")
    staged_session(repo, store, session.Decision("regenerate"), edit)
    first, second = store.turns()
    store.append_label({"turn_id": first.turn_id, "target": "message", "score": 0.5})
    store.append_label({"turn_id": second.turn_id, "target": "final_message", "score": 1.0})
    report = export(store, tmp_path / "out")
    assert len(report.exported) == 1
    task = tmp_path / "out" / report.exported[0]
    assert (task / "solution/message.txt").read_text() == "Return 2 from main\n"
    metadata = tomllib.loads((task / "task.toml").read_text())["metadata"]
    assert metadata["reference_score"] == 1.0
    assert metadata["candidates"] == [
        {"message": "Update app", "outcome": "regenerated", "model": "fake-model", "score": 0.5},
        {"message": "Return two", "outcome": "edited", "model": "fake-model"},
    ]


def test_a_declined_change_has_no_reference(repo: Path, store: Store, tmp_path: Path) -> None:
    staged_session(repo, store, session.Decision("decline"))
    report = export(store, tmp_path / "out")
    assert (report.exported, dict(report.skipped)) == ([], {"not committed": 1})


def test_a_change_without_its_snapshot_is_left_out(
    busy: Path, store: Store, tmp_path: Path
) -> None:
    import_all(busy, store)
    first, second, _third = store.turns()
    (store.snapshots_dir / (first.snapshot or "")).unlink()
    (store.snapshots_dir / (second.snapshot or "")).write_bytes(b"not an archive")
    report = export(store, tmp_path / "out")
    assert (len(report.exported), dict(report.skipped)) == (1, {"no snapshot": 2})


def test_filters(busy: Path, store: Store, tmp_path: Path) -> None:
    import_all(busy, store)
    turn = list(store.turns())[-1]
    store.append_label({"turn_id": turn.turn_id, "target": "message", "score": 0.5})
    out = tmp_path / "out"
    assert dict(export(store, out, source="gcllm").skipped) == {"other source": 3}
    assert dict(export(store, out, repos=("elsewhere",)).skipped) == {"other repository": 3}
    assert dict(export(store, out, exclude_repos=("project",)).skipped) == {
        "excluded repository": 3
    }
    assert dict(export(store, out, min_score=0.75).skipped) == {
        "not judged yet": 2,
        "score below the minimum": 1,
    }
    assert len(export(store, out, min_score=0.5, repos=("project",)).exported) == 1


def test_a_change_with_a_credential_is_left_out(repo: Path, store: Store, tmp_path: Path) -> None:
    (repo / "settings.py").write_text('TOKEN = "ghp_' + "a1B2" * 9 + '"\n')
    run_git(repo, "add", "--all")
    run_git(repo, "commit", "--quiet", "-m", "Add settings")
    (repo / ".env").write_text("DEBUG=1\n")
    run_git(repo, "add", "--all")
    run_git(repo, "commit", "--quiet", "-m", "Add environment file")
    import_all(repo, store)
    report = export(store, tmp_path / "out")
    assert (len(report.exported), dict(report.skipped)) == (1, {"may hold a secret": 2})
    assert len(export(store, tmp_path / "all", allow_secrets=True).exported) == 3


def test_a_symbolic_link_is_left_out(repo: Path, store: Store, tmp_path: Path) -> None:
    (repo / "link").symlink_to("app.py")
    run_git(repo, "add", "--all")
    run_git(repo, "commit", "--quiet", "-m", "Add a link")
    (repo / "link").unlink()
    run_git(repo, "add", "--all")
    run_git(repo, "commit", "--quiet", "-m", "Remove the link")
    import_all(repo, store)
    report = export(store, tmp_path / "out")
    assert dict(report.skipped) == {"has a symbolic link or submodule": 2}


def test_a_snapshot_that_does_not_apply_is_left_out(
    busy: Path, store: Store, tmp_path: Path
) -> None:
    import_all(busy, store)
    turn = list(store.turns())[-1]
    item = harbor.Item([turn], turn)
    task = harbor.task_files(item, store.load_snapshot(turn.snapshot or ""), RUBRIC, Options(), {})
    task["environment/fixture/pre/app.py"] = b"something else\n"
    root = tmp_path / "out" / "broken"
    assert not harbor._export_one(root, task)
    assert not root.exists()


def test_without_a_judge_only_the_checks_grade(busy: Path, store: Store, tmp_path: Path) -> None:
    import_all(busy, store)
    export(store, tmp_path / "out", judge=False)
    task = newest_task(tmp_path / "out", store)
    for name in ("judge.toml", "reward.toml", "reference.txt"):
        assert not (task / "tests" / name).exists()
    assert "env" not in tomllib.loads((task / "task.toml").read_text())["verifier"]


def test_exporting_again_replaces_the_task(busy: Path, store: Store, tmp_path: Path) -> None:
    import_all(busy, store)
    export(store, tmp_path / "out")
    task = newest_task(tmp_path / "out", store)
    (task / "stale.txt").write_text("left over")
    export(store, tmp_path / "out")
    assert not (task / "stale.txt").exists()
    assert (task / "task.toml").exists()


@pytest.fixture
def checks(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """The task's checks.py, loaded with a stand-in for Rewardkit's decorator."""
    stub = types.ModuleType("rewardkit")
    stub.criterion = lambda function: function  # ty: ignore[missing-attribute]
    monkeypatch.setitem(sys.modules, "rewardkit", stub)
    module = types.ModuleType("checks")
    exec(compile(harbor.template("checks.py"), "checks.py", "exec"), module.__dict__)  # noqa: S102
    return module


@pytest.mark.parametrize(
    ("message", "passed"),
    [
        ("Return two", {"subject_fits", "body_is_separated", "plain_message"}),
        (
            "Return two\n\nBecause one was wrong.",
            {"subject_fits", "body_is_separated", "plain_message"},
        ),
        ("x" * 73, {"body_is_separated", "plain_message"}),
        ("Return two\nBecause one was wrong.", {"subject_fits", "plain_message"}),
        ('"Return two"', {"subject_fits", "body_is_separated"}),
        ("<think>hm</think>\n\nReturn two", {"subject_fits", "body_is_separated"}),
        ("```\nReturn two\n```", {"subject_fits"}),
        ("", set()),
    ],
)
def test_checks(checks: types.ModuleType, tmp_path: Path, message: str, passed: set[str]) -> None:
    (tmp_path / ".gcllm").mkdir()
    (tmp_path / ".gcllm/message.txt").write_text(message + "\n")
    names = ("subject_fits", "body_is_separated", "plain_message")
    assert {name for name in names if getattr(checks, name)(tmp_path)} == passed


def test_cli_exports_and_reports(
    busy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(busy)
    runner = CliRunner()
    assert (
        runner.invoke(cli, ["evals", "import", "--all-authors"], prog_name=APP_NAME).exit_code == 0
    )
    out = tmp_path / "dataset"
    export = ["evals", "export", str(out), "--format", "harbor"]
    result = runner.invoke(cli, [*export, "--repo", "project"], prog_name=APP_NAME)
    assert (result.exit_code, result.stdout) == (0, f"exported 3 change(s) to {out}\n")
    assert len(list(out.glob("*/task.toml"))) == 3
    result = runner.invoke(cli, [*export, "--source", "gcllm"], prog_name=APP_NAME)
    assert result.stdout == f"exported 0 change(s) to {out}\n"
    assert "skipped 3: other source" in result.stderr
    assert gitops.head(busy)
