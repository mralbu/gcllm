import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from gcllm import daemon, speed
from gcllm.backends import BackendError, Budget, Request
from gcllm.backends.local import LocalBackend, call
from gcllm.config import ServerConfig
from gcllm.speed import Speed


class EchoEngine:
    def complete(self, request: dict[str, Any]) -> dict[str, Any]:
        user = request["messages"][-1]["content"]
        if user == "too long":
            return {"ok": False, "code": "context", "error": "does not fit"}
        return {
            "ok": True,
            "text": f"echo {user}",
            "prompt_tokens": 3,
            "completion_tokens": 20,
            "prompt_evaluated": 800,
            "prompt_ms": 1000,
            "completion_ms": 250,
        }


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.gguf"
    path.write_bytes(b"GGUF")
    return path


@pytest.fixture
def server(model: Path) -> Iterator[Path]:
    """A server with a fake engine, running in a thread."""
    options = daemon.ServeOptions(model, n_ctx=2048, n_threads=1, idle_timeout=30)
    thread = threading.Thread(target=daemon.serve, args=(options, EchoEngine()), daemon=True)
    thread.start()
    path = daemon.socket_path(model, 2048)
    for _ in range(200):
        if daemon.is_alive(path):
            break
        thread.join(0.01)
    yield path
    if daemon.is_alive(path):
        call(path, {"op": "shutdown"}, timeout=5)
    thread.join(5)
    assert not thread.is_alive()


def backend(model: Path) -> LocalBackend:
    return LocalBackend(str(model), ServerConfig(n_ctx=2048, start_timeout=5))


def test_ping_and_generate(server: Path, model: Path) -> None:
    assert server.stat().st_mode & 0o777 == 0o600
    local = backend(model)
    status = local.status()
    assert status is not None
    assert status["model"] == "tiny.gguf"
    result = local.generate(Request("system", "hello", max_tokens=8))
    assert (result.text, result.prompt_tokens, result.model) == ("echo hello", 3, "tiny.gguf")
    assert (result.prompt_evaluated, result.prompt_ms, result.completion_ms) == (800, 1000, 250)
    assert result.latency_ms >= 0


def test_the_backend_learns_its_speed_and_budgets_from_it(server: Path, model: Path) -> None:
    local = backend(model)
    before = local.prompt_budget(2.0)
    assert before == Budget(speed.prompt_tokens(2.0, Speed()) or 0, warm=True)
    assert local.prompt_budget(0) is None
    local.generate(Request("system", "hello", max_tokens=8))
    known = speed.load(str(model))
    assert (known.prompt_tps, known.gen_tps) == (800, 80)  # as the engine reported them
    assert known.start_s == Speed().start_s  # the server was already running
    after = local.prompt_budget(2.0)
    assert before is not None
    assert after is not None
    assert after.tokens > before.tokens
    # A reply held to a JSON schema (the judge's) is written at another speed: not learned from.
    local.generate(Request("system", "hello", max_tokens=8, json_schema={"type": "object"}))
    assert speed.load(str(model)) == known


def test_the_budget_allows_for_a_start_when_the_server_is_not_running(model: Path) -> None:
    local = backend(model)
    stopped, running = local.prompt_budget(60.0), local.prompt_budget(60.0, cold=False)
    assert stopped is not None
    assert running is not None
    assert (stopped.warm, running.warm) == (False, True)
    assert stopped.tokens < running.tokens
    assert stopped == local.prompt_budget(60.0, cold=True)


def test_a_prompt_that_does_not_fit_is_reported_as_such(server: Path, model: Path) -> None:
    with pytest.raises(BackendError) as raised:
        backend(model).generate(Request("system", "too long", max_tokens=8))
    assert raised.value.code == "context"


def test_bad_requests_get_an_error_and_the_server_keeps_running(server: Path) -> None:
    assert call(server, {"op": "dance"}, timeout=5)["ok"] is False
    assert call(server, {"op": "generate"}, timeout=5)["ok"] is False
    assert call(server, {"op": "ping"}, timeout=5)["ok"] is True


def test_stop_shuts_the_server_down_and_removes_the_socket(server: Path, model: Path) -> None:
    local = backend(model)
    assert local.stop() is True
    for _ in range(200):
        if not server.exists():
            break
        threading.Event().wait(0.01)
    assert not server.exists()
    assert local.status() is None
    assert local.stop() is False


def test_the_server_exits_when_idle(model: Path) -> None:
    options = daemon.ServeOptions(model, n_ctx=1024, n_threads=1, idle_timeout=0.05)
    daemon.serve(options, EchoEngine())  # returns instead of serving forever
    assert not daemon.socket_path(model, 1024).exists()


def test_a_second_server_for_the_same_model_steps_aside(server: Path, model: Path) -> None:
    options = daemon.ServeOptions(model, n_ctx=2048, n_threads=1, idle_timeout=30)
    daemon.serve(options, EchoEngine())  # returns at once: the first one is alive
    assert daemon.is_alive(server)


def test_sockets_differ_by_model_and_context(model: Path, tmp_path: Path) -> None:
    other = tmp_path / "other.gguf"
    paths = {
        daemon.socket_path(model, 2048),
        daemon.socket_path(model, 4096),
        daemon.socket_path(other, 2048),
    }
    assert len(paths) == 3
    assert all(len(str(p)) <= daemon.MAX_SOCKET_PATH for p in paths)


def test_start_fails_clearly_without_the_model(tmp_path: Path) -> None:
    local = LocalBackend("qwen3-0.6b", ServerConfig())
    with pytest.raises(BackendError, match="not downloaded"):
        local.generate(Request("s", "u", max_tokens=1))


def test_default_threads_is_positive() -> None:
    assert 1 <= daemon.default_threads() <= 8
