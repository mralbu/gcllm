import subprocess
from pathlib import Path

import pytest

from gcllm.backends import BackendError, Budget, Request, Result


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep every test away from the user's real config, cache and data."""
    home = tmp_path / "home"
    for var, sub in (
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_DATA_HOME", "data"),
    ):
        monkeypatch.setenv(var, str(home / sub))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    home.mkdir()
    return home


def run_git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)
    return done.stdout.decode()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A git repository with one commit."""
    path = tmp_path / "project"
    path.mkdir()
    run_git(path, "init", "--quiet", "--initial-branch=main")
    run_git(path, "config", "user.name", "Ada")
    run_git(path, "config", "user.email", "ada@example.com")
    (path / "app.py").write_text("def main():\n    return 1\n")
    (path / "notes.txt").write_text("first\n")
    run_git(path, "add", "--all")
    run_git(path, "commit", "--quiet", "-m", "Add app")
    return path


class FakeBackend:
    """A backend that answers from a script: strings are replies, exceptions are raised."""

    name = "fake"
    model = "fake-model"

    def __init__(self, *replies: str | Exception, budget: int | None = None) -> None:
        self.replies = list(replies)
        self.requests: list[Request] = []
        self.budget = budget

    def prompt_budget(self, max_seconds: float, cold: bool | None = None) -> Budget | None:
        return Budget(self.budget) if self.budget and max_seconds > 0 else None

    def generate(self, request: Request) -> Result:
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return Result(text=reply, model=self.model, latency_ms=5, prompt_tokens=10)


__all__ = ["BackendError", "FakeBackend", "run_git"]
