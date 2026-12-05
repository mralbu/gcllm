import hashlib
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gcllm import config, models, prompt
from gcllm.backends import BackendError, Request, create
from gcllm.backends.openai import OpenAIBackend


class Handler(BaseHTTPRequestHandler):
    seen: ClassVar[list[dict[str, Any]]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        body["_auth"] = self.headers.get("Authorization")
        Handler.seen.append(body)
        if body["model"] == "broken":
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error": "prompt exceeds the context size"}')
            return
        reply = {
            "choices": [{"message": {"content": "Add thing"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2},
        }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def api() -> Iterator[str]:
    Handler.seen = []
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()
    thread.join(5)


def test_openai_backend_sends_the_request_and_reads_the_reply(api: str) -> None:
    backend = OpenAIBackend("some-model", api, api_key="secret")
    schema = {"type": "object"}
    result = backend.generate(Request("sys", "usr", max_tokens=9, seed=4, json_schema=schema))
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("Add thing", 7, 2)
    (sent,) = Handler.seen
    assert sent["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    assert (sent["max_tokens"], sent["seed"], sent["_auth"]) == (9, 4, "Bearer secret")
    assert sent["response_format"]["json_schema"]["schema"] == schema


def test_openai_backend_reports_context_overflow(api: str) -> None:
    with pytest.raises(BackendError) as raised:
        OpenAIBackend("broken", api).generate(Request("s", "u", max_tokens=1))
    assert raised.value.code == "context"


def test_openai_backend_unreachable_server() -> None:
    backend = OpenAIBackend("m", "http://127.0.0.1:9/v1", timeout=2)
    with pytest.raises(BackendError, match="cannot reach"):
        backend.generate(Request("s", "u", max_tokens=1))


def test_openai_backend_rejects_other_schemes() -> None:
    with pytest.raises(BackendError, match="http"):
        OpenAIBackend("m", "file:///etc/passwd")


def test_create(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_KEY", "k")
    server = config.ServerConfig()
    remote = create("openai", "m", "http://localhost:1/v1", "MY_KEY", server)
    assert isinstance(remote, OpenAIBackend)
    assert remote.api_key == "k"
    assert create("local", "qwen3-0.6b", "", "", server).name == "local"
    with pytest.raises(BackendError, match="unknown backend"):
        create("cloud", "m", "", "", server)


def test_resolve_models(tmp_path: Path) -> None:
    assert models.resolve("qwen3-0.6b") == models.CATALOG["qwen3-0.6b"]
    mine = tmp_path / "mine.gguf"
    mine.write_bytes(b"GGUF")
    assert models.resolve(str(mine)) == mine
    assert models.local_path(str(mine)) == mine
    assert not models.is_downloaded("qwen3-0.6b")
    with pytest.raises(models.ModelError, match="unknown model"):
        models.resolve("gpt-9")


class FakeResponse:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.headers = {"Content-Length": str(len(data))}

    def read(self, size: int) -> bytes:
        chunk, self.data = self.data[:size], self.data[size:]
        return chunk

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        pass


def spec_for(data: bytes, sha: str | None = None) -> models.ModelSpec:
    digest = sha or hashlib.sha256(data).hexdigest()
    return models.ModelSpec("tiny", "https://example.com/tiny.gguf", digest, len(data))


def test_download_verifies_and_reports_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    data = b"x" * 3000
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: FakeResponse(data))
    monkeypatch.setattr(models, "CHUNK", 1024)
    seen: list[tuple[int, int]] = []
    path = models.download(spec_for(data), lambda done, total: seen.append((done, total)))
    assert path.read_bytes() == data
    assert seen == [(1024, 3000), (2048, 3000), (3000, 3000)]
    monkeypatch.setattr(models.urllib.request, "urlopen", None)  # a second call must not download
    assert models.download(spec_for(data)) == path


def test_download_discards_a_file_with_the_wrong_checksum(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: FakeResponse(b"bad"))
    with pytest.raises(models.ModelError, match="checksum mismatch"):
        models.download(spec_for(b"bad", sha="0" * 64))
    assert list(models.paths.models_dir().iterdir()) == []


def test_download_refuses_plain_http() -> None:
    spec = models.ModelSpec("tiny", "http://example.com/tiny.gguf", "0" * 64, 1)
    with pytest.raises(models.ModelError, match="refusing"):
        models.download(spec)


def test_config_overrides_and_errors() -> None:
    parsed = config.parse(
        '[generation]\nmodel = "x.gguf"\ntemperature = 1\n[server]\nn_ctx = 4096\n'
    )
    assert (parsed.generation.model, parsed.generation.temperature) == ("x.gguf", 1)
    assert parsed.server.n_ctx == 4096
    assert parsed.judge == config.JudgeConfig()
    assert config.load() == config.Config()
    for bad in ('[generation]\nmodle = "x"', "[server]\nn_ctx = true", "[nope]\na = 1", "x = ["):
        with pytest.raises(config.ConfigError):
            config.parse(bad)


SETTINGS = st.builds(
    config.Config,
    generation=st.builds(
        config.GenerationConfig,
        model=st.text(min_size=1, max_size=20),
        temperature=st.floats(0, 2),
        max_seconds=st.floats(0, 60),
        style_examples=st.integers(0, 10),
    ),
    server=st.builds(config.ServerConfig, n_ctx=st.integers(256, 32768)),
    log=st.builds(config.LogConfig, enabled=st.booleans()),
)


@given(SETTINGS)
def test_settings_survive_being_written_and_read(settings: config.Config) -> None:
    assert config.parse(config.dumps(settings)) == settings


def test_set_value_changes_one_setting_and_keeps_the_others() -> None:
    text = config.set_value("", "generation.model", "qwen3-1.7b")
    text = config.set_value(text, "generation.max_seconds", "3")
    text = config.set_value(text, "log.snapshots", "False")
    text = config.set_value(text, "server.n_ctx", "4096")
    made = config.parse(text)
    assert (made.generation.model, made.generation.max_seconds) == ("qwen3-1.7b", 3.0)
    assert (made.log.snapshots, made.server.n_ctx) == (False, 4096)
    assert made.judge == config.JudgeConfig()
    assert "[judge]" not in text  # only what was set is written


@pytest.mark.parametrize(
    ("key", "value", "problem"),
    [
        ("generation.modle", "x", "unknown setting 'generation.modle'"),
        ("model", "x", "unknown setting 'model'"),
        ("server.n_ctx", "big", "server.n_ctx must be int"),
        ("log.enabled", "maybe", "log.enabled must be bool"),
    ],
)
def test_set_value_refuses_what_would_not_load(key: str, value: str, problem: str) -> None:
    with pytest.raises(config.ConfigError, match=problem):
        config.set_value("", key, value)


def test_the_prompt_follows_the_model_unless_one_is_set() -> None:
    assert config.GenerationConfig().prompt_name == "conventional-v1"
    assert config.GenerationConfig(model="qwen3-1.7b").prompt_name == "conventional-v2"
    assert config.GenerationConfig(model="/some/other.gguf").prompt_name == "conventional-v2"
    assert config.GenerationConfig(model="qwen3-1.7b", prompt="commit-v1").prompt_name == (
        "commit-v1"
    )
    for spec in models.CATALOG.values():
        assert spec.prompt in prompt.versions()


def test_a_remote_backend_has_no_time_budget(api: str) -> None:
    assert OpenAIBackend("m", api).prompt_budget(2.0) is None


def test_config_is_read_from_the_config_file() -> None:
    path = config.paths.config_file()
    path.parent.mkdir(parents=True)
    path.write_text("[log]\nenabled = false\n")
    assert config.load().log.enabled is False
