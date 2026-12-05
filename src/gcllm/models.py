"""The GGUF models gcllm knows how to fetch, and the download itself."""

import hashlib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import paths

CHUNK = 1 << 20


class ModelError(Exception):
    """A model could not be found, downloaded or verified."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    sha256: str
    size: int  # bytes
    prompt: str = "conventional-v2"  # the prompt that suits it (see the README's benchmark)

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


CATALOG = {
    spec.name: spec
    for spec in (
        ModelSpec(
            "qwen3-0.6b",
            "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf",
            "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
            639_446_688,
            # The smallest model does better with examples of first words, which larger
            # models take for types ("add: ...").
            prompt="conventional-v1",
        ),
        ModelSpec(
            "qwen3-1.7b",
            "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf",
            "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
            1_834_426_016,
        ),
        ModelSpec(
            "qwen3-4b",
            "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
            "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
            2_497_280_256,
        ),
    )
}

Progress = Callable[[int, int], None]


def resolve(model: str) -> Path | ModelSpec:
    """A catalog entry, or the path of a GGUF file the user already has."""
    if model in CATALOG:
        return CATALOG[model]
    path = Path(model).expanduser()
    if path.suffix == ".gguf" and path.is_file():
        return path
    known = ", ".join(sorted(CATALOG))
    raise ModelError(f"unknown model {model!r}: use one of {known}, or the path of a .gguf file")


def default_prompt(model: str) -> str:
    """The prompt version to use with `model` when the settings name none."""
    return CATALOG[model].prompt if model in CATALOG else ModelSpec.prompt


def local_path(model: str) -> Path:
    """Where the model's file is (or will be) on disk."""
    found = resolve(model)
    return found if isinstance(found, Path) else paths.models_dir() / found.filename


def is_downloaded(model: str) -> bool:
    return local_path(model).is_file()


def download(spec: ModelSpec, progress: Progress | None = None) -> Path:
    """Download a catalog model into the cache, verifying its checksum."""
    target = paths.models_dir() / spec.filename
    if target.is_file():
        return target
    if not spec.url.startswith("https://"):
        raise ModelError(f"refusing to download from {spec.url}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    digest = hashlib.sha256()
    done = 0
    try:
        with urllib.request.urlopen(spec.url, timeout=60) as response, partial.open("wb") as out:  # noqa: S310
            total = int(response.headers.get("Content-Length") or spec.size)
            while chunk := response.read(CHUNK):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
    except OSError as err:
        partial.unlink(missing_ok=True)
        raise ModelError(f"download failed: {err}") from err
    if digest.hexdigest() != spec.sha256:
        partial.unlink(missing_ok=True)
        raise ModelError(f"checksum mismatch for {spec.filename}: the download was discarded")
    partial.replace(target)
    return target
