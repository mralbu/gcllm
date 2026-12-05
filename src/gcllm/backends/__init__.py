"""Inference backends: one interface for generating commit messages and for judging."""

import os
from dataclasses import dataclass, field
from typing import Any, Protocol


class BackendError(Exception):
    """The backend could not produce a reply."""

    def __init__(self, message: str, code: str = "error") -> None:
        super().__init__(message)
        self.code = code  # "context" when the prompt does not fit the context window


@dataclass(frozen=True)
class Request:
    system: str
    user: str
    max_tokens: int
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    seed: int | None = None
    json_schema: dict[str, Any] | None = None  # constrain the reply to this JSON schema


@dataclass(frozen=True)
class Result:
    text: str
    model: str
    latency_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    name: str
    model: str

    def generate(self, request: Request) -> Result: ...


def create(backend: str, model: str, base_url: str, api_key_env: str, server: Any) -> Backend:
    """Build the backend named in the configuration (`server` is a `ServerConfig`)."""
    if backend == "local":
        from .local import LocalBackend

        return LocalBackend(model, server)
    if backend == "openai":
        from .openai import OpenAIBackend

        key = os.environ.get(api_key_env, "") if api_key_env else ""
        return OpenAIBackend(model, base_url, key)
    raise BackendError(f"unknown backend {backend!r}: use local or openai")
