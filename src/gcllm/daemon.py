"""The local model server: keeps a GGUF model loaded and answers over a Unix socket.

One request per connection, one JSON object per line in each direction. The server exits
after `idle_timeout` seconds without a request, so the model only occupies memory while it
is in use.
"""

import contextlib
import hashlib
import importlib
import json
import os
import socket
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from . import paths

MAX_SOCKET_PATH = 100  # sun_path is 104 bytes on macOS, 108 on Linux
MAX_REQUEST = 8 << 20


@dataclass(frozen=True)
class ServeOptions:
    model_path: Path
    n_ctx: int
    n_threads: int
    idle_timeout: float  # seconds; must be positive


class Engine(Protocol):
    """What the server needs from a loaded model."""

    def complete(self, request: dict[str, Any]) -> dict[str, Any]: ...


def default_threads() -> int:
    """One thread per physical core is fastest for llama.cpp; assume two logical per core."""
    logical = os.cpu_count() or 1
    return logical if logical <= 4 else min(logical // 2, 8)


def socket_path(model_path: Path, n_ctx: int) -> Path:
    """The socket of the server for this model and context size."""
    key = hashlib.sha256(f"{model_path.resolve()}|{n_ctx}".encode()).hexdigest()[:12]
    path = paths.cache_dir() / "run" / f"{key}.sock"
    if len(str(path)) > MAX_SOCKET_PATH:
        path = Path(tempfile.gettempdir()) / f"gcllm-{os.getuid()}" / f"{key}.sock"
    return path


def log_path() -> Path:
    return paths.cache_dir() / "server.log"


class LlamaEngine:
    """llama.cpp through the `llama-cpp-python` binding."""

    def __init__(self, options: ServeOptions) -> None:
        # Imported by name: the binding is an optional extra, absent from most environments.
        llama_cpp: Any = importlib.import_module("llama_cpp")
        self.binding = llama_cpp
        self.n_ctx = options.n_ctx
        self.llm = llama_cpp.Llama(
            model_path=str(options.model_path),
            n_ctx=options.n_ctx,
            n_batch=256,
            n_threads=options.n_threads or default_threads(),
            verbose=False,
        )

    def _counters(self) -> tuple[int, float, int, float] | None:
        """llama.cpp's running totals: prompt tokens read and generated tokens, with their times."""
        try:
            perf = self.binding.llama_perf_context(self.llm.ctx)
            return (perf.n_p_eval, perf.t_p_eval_ms, perf.n_eval, perf.t_eval_ms)
        except (AttributeError, TypeError, ValueError):
            return None  # a binding without these counters: the split is just not reported

    def complete(self, request: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "messages": request["messages"],
            "max_tokens": request["max_tokens"],
            "temperature": request.get("temperature", 0.7),
            "top_k": request.get("top_k", 40),
            "top_p": request.get("top_p", 0.9),
        }
        if request.get("seed") is not None:
            kwargs["seed"] = request["seed"]
        if request.get("json_schema") is not None:
            kwargs["response_format"] = {"type": "json_object", "schema": request["json_schema"]}
        before = self._counters()
        try:
            reply = self.llm.create_chat_completion(**kwargs)
        except ValueError as err:  # llama-cpp-python raises this when the prompt does not fit
            return {"ok": False, "code": "context", "error": str(err)}
        after = self._counters()
        usage = reply.get("usage") or {}
        answer = {
            "ok": True,
            "text": reply["choices"][0]["message"]["content"] or "",
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }
        if before and after:
            answer["prompt_evaluated"] = after[0] - before[0]
            answer["prompt_ms"] = int(after[1] - before[1])
            answer["completion_ms"] = int(after[3] - before[3])
        return answer


def read_line(conn: socket.socket) -> bytes:
    """Read up to the first newline (or the end of the stream)."""
    chunks = []
    size = 0
    while size < MAX_REQUEST:
        chunk = conn.recv(65536)
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
        if b"\n" in chunk:
            break
    return b"".join(chunks).split(b"\n", 1)[0]


def is_alive(path: Path) -> bool:
    """Whether a server is accepting connections on `path`."""
    if not path.exists():
        return False
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        try:
            probe.connect(str(path))
        except OSError:
            return False
    return True


def _answer(engine: Engine, options: ServeOptions, request: dict[str, Any]) -> dict[str, Any]:
    op = request.get("op")
    if op == "ping":
        return {
            "ok": True,
            "pid": os.getpid(),
            "model": options.model_path.name,
            "n_ctx": options.n_ctx,
        }
    if op == "shutdown":
        return {"ok": True, "shutdown": True}
    if op == "generate":
        started = time.monotonic()
        reply = engine.complete(request)
        reply["latency_ms"] = int((time.monotonic() - started) * 1000)
        return reply
    return {"ok": False, "code": "error", "error": f"unknown op {op!r}"}


def _handle(conn: socket.socket, engine: Engine, options: ServeOptions) -> bool:
    """Answer one connection. Returns False when the server was asked to stop."""
    conn.settimeout(30)
    try:
        line = read_line(conn)
        if not line:  # a liveness probe: connected and left
            return True
        try:
            reply = _answer(engine, options, json.loads(line))
        except (ValueError, KeyError, TypeError) as err:
            reply = {"ok": False, "code": "error", "error": f"bad request: {err}"}
        conn.sendall(json.dumps(reply).encode() + b"\n")
    except OSError:
        return True  # the client went away; keep serving
    return not reply.get("shutdown")


def serve(options: ServeOptions, engine: Engine | None = None) -> None:
    """Serve until idle for `options.idle_timeout` seconds or asked to shut down."""
    path = socket_path(options.model_path, options.n_ctx)
    if is_alive(path):
        return  # another server already has this model loaded
    paths.private_dir(path.parent)
    path.unlink(missing_ok=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(path))
        path.chmod(0o600)
        server.listen(8)  # clients may connect now; they wait while the model loads
        try:
            engine = engine or LlamaEngine(options)
            server.settimeout(options.idle_timeout)
            running = True
            while running:
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    break
                with conn:
                    running = _handle(conn, engine, options)
        finally:
            with contextlib.suppress(OSError):
                path.unlink()
