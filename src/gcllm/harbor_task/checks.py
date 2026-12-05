"""Deterministic checks on the commit message (Rewardkit programmatic criteria)."""

from pathlib import Path

from rewardkit import criterion  # ty: ignore[import-not-found]

SUBJECT_LIMIT = 72


def _lines(workspace: Path) -> list[str]:
    path = workspace / ".gcllm" / "message.txt"
    return path.read_text(encoding="utf-8", errors="replace").strip().splitlines()


@criterion
def subject_fits(workspace: Path) -> bool:
    """The first line is not empty and has at most 72 characters."""
    lines = _lines(workspace)
    return bool(lines) and 0 < len(lines[0].strip()) <= SUBJECT_LIMIT


@criterion
def body_is_separated(workspace: Path) -> bool:
    """A message with a body has an empty line after the first one."""
    lines = _lines(workspace)
    return bool(lines) and (len(lines) == 1 or not lines[1].strip())


@criterion
def plain_message(workspace: Path) -> bool:
    """No reasoning block, code fence or surrounding quotes left over from a model reply."""
    lines = _lines(workspace)
    if not lines:
        return False
    text = "\n".join(lines)
    quoted = lines[0][0] in "\"'`" and lines[0][-1] in "\"'`"
    return "<think>" not in text and "```" not in text and not quoted
