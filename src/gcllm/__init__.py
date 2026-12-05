"""Local LLM commit messages, with logs, judge labels and Harbor dataset export."""

from importlib.metadata import version

from .core import greet

__version__ = version("gcllm")
__all__ = ["__version__", "greet"]
