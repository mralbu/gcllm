"""Draft git commit messages via llm, log outcomes in SQLite, and run small-model evals."""

from importlib.metadata import version

__version__ = version("gcllm")
__all__ = ["__version__"]
