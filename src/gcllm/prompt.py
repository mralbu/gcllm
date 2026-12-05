"""Turn a change into a prompt, and a model reply into a commit message."""

import re
from dataclasses import dataclass
from importlib.resources import files

from .gitops import Change, FileChange

PROMPT_VERSION = "commit-v1"
CHARS_PER_TOKEN = 2.5  # code tokenizes densely; measured on Qwen3 with diffs
RESERVED_TOKENS = 700  # system prompt, file list, style examples and the reply
MIN_FILE_CHARS = 400
NOISE = re.compile(
    r"(^|/)(uv\.lock|poetry\.lock|Pipfile\.lock|package-lock\.json|yarn\.lock|pnpm-lock\.yaml"
    r"|Cargo\.lock|go\.sum|composer\.lock|Gemfile\.lock)$|\.min\.(js|css)$|\.map$|\.snap$"
)
THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
PREFIX = re.compile(r"^(commit message|commit|subject|message)\s*:\s*", re.IGNORECASE)


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    truncated: bool


@dataclass(frozen=True)
class Reply:
    message: str  # empty when the model produced no usable message
    reasoning: str


def system_prompt(version: str = PROMPT_VERSION) -> str:
    return files("gcllm").joinpath("prompts", f"{version}.md").read_text(encoding="utf-8").strip()


def split_files(diff: str) -> list[str]:
    """Split a unified diff into one chunk per file."""
    chunks = re.split(r"(?m)^(?=diff --git )", diff)
    return [c for c in chunks if c.strip()]


def _strip_headers(chunk: str) -> str:
    """Drop the header lines that carry no meaning for the model."""
    keep = [
        line
        for line in chunk.splitlines()
        if not line.startswith(("index ", "similarity index", "new file mode", "old mode"))
        and not line.startswith(("new mode", "deleted file mode"))
    ]
    return "\n".join(keep)


def _clip(chunk: str, limit: int) -> tuple[str, bool]:
    if len(chunk) <= limit:
        return chunk, False
    lines = chunk.splitlines()
    kept: list[str] = []
    size = 0
    for line in lines:
        if size + len(line) + 1 > limit:
            break
        kept.append(line)
        size += len(line) + 1
    kept.append(f"[... {len(lines) - len(kept)} more lines not shown]")
    return "\n".join(kept), True


def compact(diff: str, budget_chars: int) -> tuple[str, bool]:
    """Fit a diff into about `budget_chars`.

    Lock files are summarized. When the rest is still too long, as many files as can get a
    useful share are shown (clipped if needed) and the others are only named.
    """
    chunks = []
    for chunk in split_files(diff):
        header = chunk.splitlines()[0]
        path = header.rsplit(" b/", 1)[-1]
        if NOISE.search(path):
            chunks.append(f"{header}\n[generated or lock file: content not shown]")
        else:
            chunks.append(_strip_headers(chunk))
    if sum(len(c) for c in chunks) <= budget_chars:
        return "\n".join(chunks), False
    shown = max(budget_chars // MIN_FILE_CHARS, 1)
    named = [f"{c.splitlines()[0]}\n[diff not shown]" for c in chunks[shown:]]
    chunks = chunks[:shown]
    # Give every shown file a fair share, then hand what short files leave over to the long ones.
    share = budget_chars // len(chunks)
    spare = sum(share - len(c) for c in chunks if len(c) < share)
    long = sum(1 for c in chunks if len(c) >= share)
    limit = share + spare // max(long, 1)
    clipped = [_clip(c, limit)[0] for c in chunks]
    return "\n".join([*clipped, *named]), True


def _describe(change: FileChange) -> str:
    verb = {"A": "added", "D": "deleted", "R": "renamed", "C": "copied"}.get(change.status)
    name = f"{change.old_path} -> {change.path}" if change.old_path else change.path
    counts = "binary" if change.binary else f"+{change.added} -{change.removed}"
    return f"- {name} ({verb + ', ' if verb else ''}{counts})"


def build(change: Change, n_ctx: int, subjects: list[str], reasoning: bool = False) -> Prompt:
    """The prompt for a change, sized to a context window of `n_ctx` tokens."""
    budget = int(max(n_ctx - RESERVED_TOKENS, 256) * CHARS_PER_TOKEN)
    diff, truncated = compact(change.diff, budget)
    parts = []
    if subjects:
        examples = "\n".join(f"- {s}" for s in subjects)
        parts.append(f"Recent commit messages in this repository (match their style):\n{examples}")
    parts.append("Files changed:\n" + "\n".join(_describe(f) for f in change.files))
    parts.append(f"Diff:\n{diff}")
    parts.append("Write the commit message for this change.")
    user = "\n\n".join(parts)
    if not reasoning:
        user += " /no_think"  # Qwen3's switch for answering without a reasoning block
    return Prompt(system_prompt(), user, truncated)


def shorten(user: str) -> str:
    """A logged user prompt with half of its diff, for a model whose context it does not fit."""
    head, mark, tail = user.rpartition("\n\nWrite the commit message")
    if not mark:
        return user[: len(user) // 2]
    return head[: len(head) // 2] + "\n[... the rest of the diff is not shown]" + mark + tail


def parse(raw: str) -> Reply:
    """Extract the commit message (and the reasoning, if any) from a model reply."""
    reasoning = "\n".join(m.strip() for m in THINK.findall(raw)).strip()
    text = THINK.sub("", raw)
    if "<think>" in text:  # an unfinished reasoning block: the reply was cut off
        head, _, tail = text.partition("<think>")
        reasoning = reasoning or tail.strip()
        text = head
    lines = [line.strip() for line in text.strip().splitlines()]
    while lines and (not lines[0] or lines[0].startswith("```")):
        lines.pop(0)
    if not lines:
        return Reply("", reasoning)
    subject = PREFIX.sub("", lines[0]).strip().strip("`\"'").strip()
    subject = subject.removesuffix(".")
    body = [line for line in lines[1:] if not line.startswith("```")]
    while body and not body[-1]:
        body.pop()
    message = "\n".join([subject, *body]) if any(body) else subject
    return Reply(message.strip(), reasoning)
