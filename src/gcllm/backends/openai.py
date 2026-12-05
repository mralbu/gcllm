"""Any server that speaks the OpenAI chat completions API (Ollama, llama-server, LM Studio)."""

import json
import time
import urllib.error
import urllib.request
from typing import Any

from . import BackendError, Budget, Request, Result


class OpenAIBackend:
    name = "openai"

    def __init__(self, model: str, base_url: str, api_key: str = "", timeout: float = 300) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise BackendError(f"base_url must start with http:// or https://, got {base_url!r}")
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.timeout = timeout

    def prompt_budget(self, max_seconds: float, cold: bool | None = None) -> Budget | None:
        return None  # gcllm does not know how fast someone else's server is

    def _body(self, request: Request) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
        }
        if request.seed is not None:
            body["seed"] = request.seed
        if request.json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": request.json_schema, "strict": True},
            }
        return body

    def generate(self, request: Request) -> Result:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(self._body(request)).encode()
        http = urllib.request.Request(self.url, data=data, headers=headers)  # noqa: S310
        started = time.monotonic()
        try:
            with urllib.request.urlopen(http, timeout=self.timeout) as response:  # noqa: S310
                reply = json.load(response)
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "replace")[:300]
            code = "context" if "context" in detail.lower() else "error"
            raise BackendError(f"{self.url} answered {err.code}: {detail}", code) from err
        except (OSError, ValueError) as err:
            raise BackendError(f"cannot reach {self.url}: {err}") from err
        try:
            text = reply["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as err:
            raise BackendError(f"unexpected reply from {self.url}") from err
        usage = reply.get("usage") or {}
        return Result(
            text=text,
            model=self.model,
            latency_ms=int((time.monotonic() - started) * 1000),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )
