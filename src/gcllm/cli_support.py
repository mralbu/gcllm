"""What the command groups share: settings, backends, the model download and error reporting."""

import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import click

from . import config as config_module
from . import gitops, judge, models, paths, speed
from .backends import Backend, BackendError, create
from .backends.local import LocalBackend
from .config import Config, ConfigError

APP_NAME = "gcllm"
ERRORS = (
    gitops.GitError,
    BackendError,
    models.ModelError,
    ConfigError,
    LookupError,
    judge.RubricError,
)
BACKENDS = click.Choice(["local", "openai"])


def info(text: str) -> None:
    """Progress and status go to stderr; stdout carries only results."""
    click.echo(text, err=True)


@contextmanager
def reported() -> Generator[None]:
    """Turn the errors gcllm knows into one-line messages instead of tracebacks."""
    try:
        yield
    except ERRORS as err:
        raise click.ClickException(str(err)) from err


def load_config(**overrides: Any) -> Config:
    """The settings, with `[generation]` values given on the command line (None: not given)."""
    config = config_module.load()
    given = {key: value for key, value in overrides.items() if value is not None}
    return replace(config, generation=replace(config.generation, **given))


def generation_backend(config: Config) -> Backend:
    gen = config.generation
    return create(gen.backend, gen.model, gen.base_url, gen.api_key_env, config.server)


def judge_backend(config: Config) -> Backend:
    """The judge's backend. A local judge gets its own short-lived server."""
    settings = config.judge
    server = replace(config.server, n_ctx=settings.n_ctx, idle_timeout=60)
    return create(settings.backend, settings.model, settings.base_url, settings.api_key_env, server)


def stop_local(backend: Backend) -> None:
    if isinstance(backend, LocalBackend):
        backend.stop()


def calibrate(backend: Backend) -> None:
    """Measure a local model's speed the first time it is used: time limits depend on it."""
    if isinstance(backend, LocalBackend) and not speed.known(backend.model):
        info("  Measuring how fast this machine runs the model (once)...")
        speed.calibrate(backend)


def ensure_model(model: str) -> Path:
    """Download a catalog model on first use, with a progress bar."""
    spec = models.resolve(model)
    if isinstance(spec, Path) or models.is_downloaded(model):
        return models.local_path(model)
    info(f"Downloading the model (one-time) to {paths.models_dir()}/")
    info(f"  {spec.url} ({spec.size / 1e6:.0f} MB)")
    with click.progressbar(length=spec.size, file=sys.stderr) as bar:
        return models.download(spec, lambda done, _total: bar.update(done - bar.pos))
