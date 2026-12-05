"""The managed local backend: talks to `gcllm serve`, starting it when it is not running."""

import importlib.util
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .. import daemon, models, paths
from ..config import ServerConfig
from . import BackendError, Request, Result


def call(path: Path, request: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Send one request to the server at `path` and return its reply."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(str(path))
        conn.sendall(json.dumps(request).encode() + b"\n")
        line = daemon.read_line(conn)
    if not line:
        raise BackendError(f"the model server stopped without answering (see {daemon.log_path()})")
    return json.loads(line)


class LocalBackend:
    name = "local"

    def __init__(self, model: str, server: ServerConfig) -> None:
        self.model = model
        self.server = server

    def model_path(self) -> Path:
        try:
            return models.local_path(self.model)
        except models.ModelError as err:
            raise BackendError(str(err)) from err

    def socket_path(self) -> Path:
        return daemon.socket_path(self.model_path(), self.server.n_ctx)

    def status(self) -> dict[str, Any] | None:
        """The running server's answer to a ping, or None if it is not running."""
        path = self.socket_path()
        if not daemon.is_alive(path):
            return None
        try:
            return call(path, {"op": "ping"}, timeout=self.server.start_timeout)
        except (OSError, ValueError, BackendError):
            return None

    def stop(self) -> bool:
        """Ask the server to exit. Returns whether one was running."""
        path = self.socket_path()
        if not daemon.is_alive(path):
            return False
        try:
            call(path, {"op": "shutdown"}, timeout=self.server.start_timeout)
        except (OSError, ValueError, BackendError):
            return False
        return True

    def start(self) -> None:
        """Start the server in the background and wait until it accepts connections."""
        model_path = self.model_path()
        if not model_path.is_file():
            raise BackendError(f"model {self.model} is not downloaded: run `gcllm setup`")
        if importlib.util.find_spec("llama_cpp") is None:
            raise BackendError(
                "the local backend needs llama-cpp-python: install it with "
                "`uv tool install 'gcllm[local]'`, or use an OpenAI-compatible server "
                "(--backend openai)"
            )
        path = self.socket_path()
        paths.private_dir(paths.cache_dir())
        cmd = [sys.executable, "-m", "gcllm", "serve", "--model", str(model_path)]
        cmd += ["--ctx", str(self.server.n_ctx), "--threads", str(self.server.n_threads)]
        cmd += ["--idle-timeout", str(self.server.idle_timeout)]
        with daemon.log_path().open("ab") as log:
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,  # survive the terminal that started it
            )
        deadline = time.monotonic() + self.server.start_timeout
        while time.monotonic() < deadline:
            if daemon.is_alive(path):
                return
            if process.poll() is not None:
                break
            time.sleep(0.05)
        raise BackendError(f"the model server did not start (see {daemon.log_path()})")

    def generate(self, request: Request) -> Result:
        path = self.socket_path()
        if not daemon.is_alive(path):
            self.start()
        payload = {
            "op": "generate",
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_k": request.top_k,
            "top_p": request.top_p,
            "seed": request.seed,
            "json_schema": request.json_schema,
        }
        try:
            reply = call(path, payload, timeout=600)
        except (OSError, ValueError) as err:
            raise BackendError(f"the model server failed: {err}") from err
        if not reply.get("ok"):
            raise BackendError(reply.get("error", "generation failed"), reply.get("code", "error"))
        return Result(
            text=reply["text"],
            model=self.model_path().name,
            latency_ms=int(reply.get("latency_ms", 0)),
            prompt_tokens=int(reply.get("prompt_tokens", 0)),
            completion_tokens=int(reply.get("completion_tokens", 0)),
        )
