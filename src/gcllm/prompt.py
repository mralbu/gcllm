"""Turn a change into a prompt, and a model reply into a commit message."""

import hashlib
import re
from dataclasses import dataclass, replace
from importlib.resources import files
from pathlib import Path

from . import paths
from .backends import Budget
from .gitops import Change, FileChange

DEFAULT_VERSION = "commit-v1"
CHARS_PER_TOKEN = 2.5  # code tokenizes densely; measured on Qwen3 with diffs
PROSE_CHARS_PER_TOKEN = 4  # the instructions
LIST_CHARS_PER_TOKEN = 3  # paths
RESERVED_TOKENS = 700  # system prompt, style examples and the reply
MIN_DIFF_TOKENS = 80  # a time limit never leaves less of the diff than this
MIN_FILE_CHARS = 400
FILES = "Files changed:\n"
DIFF_START = "\n\nDiff:\n"
LEFT_OUT = re.compile(r"\n?\[the diff of (\d+) more files? is not shown\]\s*$")
MORE = re.compile(r"- \.\.\. and (\d+) more")
REQUEST = "\n\nWrite the commit message for this change."
NOISE = re.compile(
    r"(^|/)(uv\.lock|poetry\.lock|Pipfile\.lock|package-lock\.json|yarn\.lock|pnpm-lock\.yaml"
    r"|Cargo\.lock|go\.sum|composer\.lock|Gemfile\.lock)$|\.min\.(js|css)$|\.map$|\.snap$"
)
THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
PREFIX = re.compile(
    r"^(?:[-*]\s+)?"
    r"(?:git commit(?: -m)?\s*(?=[\"'`])"
    r"|(?:the |here is the )?(?:commit message|commit|subject|message)(?: is)?\s*:\s*)?",
    re.IGNORECASE,
)
CONVENTIONAL = re.compile(r"^\S+:(\s|$)")  # feat: ..., fix(ci): ..., docs/readme: ...
# The types of Conventional Commits (https://www.conventionalcommits.org) and of the Angular
# convention it comes from.
TYPES = ("feat", "fix", "docs", "test", "refactor", "perf", "build", "ci", "style", "chore")
TYPED = re.compile(rf"^({'|'.join((*TYPES, 'revert'))})(\([^()]*\))?(!?):\s*", re.IGNORECASE)
# A type that lost its colon ("feat add the export"), which the smallest model writes now and
# then. Only the types that cannot start a plain subject: "Fix typo" and "Test the parser" can.
BARE_TYPE = re.compile(r"^(feat|perf|chore|ci) (?=[a-z])")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class PromptError(LookupError):
    """A prompt of the user's cannot be named, found or created as asked."""


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    truncated: bool
    version: str = DEFAULT_VERSION


@dataclass(frozen=True)
class Reply:
    message: str  # empty when the model produced no usable message
    reasoning: str


def versions() -> list[str]:
    """The system prompts shipped with gcllm."""
    names = [item.name for item in files("gcllm").joinpath("prompts").iterdir()]
    return sorted(name.removesuffix(".md") for name in names if name.endswith(".md"))


def own() -> list[str]:
    """The prompts the user wrote: the Markdown files of `paths.prompts_dir()`."""
    folder = paths.prompts_dir()
    return sorted(p.stem for p in folder.glob("*.md")) if folder.is_dir() else []


def own_path(name: str) -> Path:
    """Where the user's prompt `name` is, or would be."""
    if not NAME.fullmatch(name):
        raise PromptError(f"{name!r} is not a name for a prompt: use letters, digits, - . and _")
    if name in versions():
        raise PromptError(
            f"{name} is one of gcllm's own prompts: give yours another name "
            f"(`--from {name}` starts it as a copy)"
        )
    return paths.prompts_dir() / f"{name}.md"


def load(name: str = DEFAULT_VERSION) -> tuple[str, str]:
    """A system prompt and the version it is logged under.

    `name` is one of `versions()`, one of the user's `own()` prompts, or the path of a
    Markdown file. A prompt that is not gcllm's is logged as its name and a hash of its text,
    so an edited prompt is a new version.
    """
    if name in versions():
        text = files("gcllm").joinpath("prompts", f"{name}.md").read_text(encoding="utf-8")
        return name, text.strip()
    path = paths.prompts_dir() / f"{name}.md" if name in own() else Path(name).expanduser()
    if path.suffix == ".md" and path.is_file():
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise PromptError(f"the prompt {path} is empty")
        return f"{path.stem}@{hashlib.sha256(text.encode()).hexdigest()[:8]}", text
    known = ", ".join([*versions(), *own()])
    raise PromptError(f"unknown prompt {name!r}: use one of {known}, or the path of a .md file")


def create(name: str, source: str) -> tuple[Path, bool]:
    """The file of the user's prompt `name`, started as a copy of `source` if it is new."""
    path = own_path(name)
    if path.exists():
        return path, False
    text = load(source)[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path, True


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
    useful share are shown (clipped if needed) and the others are counted: the list of files
    that precedes the diff in a prompt already names them.
    """
    # A diff that was compacted before ends by counting the files it left out.
    earlier = LEFT_OUT.search(diff)
    diff = diff[: earlier.start()] if earlier else diff
    chunks = []
    for chunk in split_files(diff):
        header = chunk.splitlines()[0]
        path = header.rsplit(" b/", 1)[-1]
        if NOISE.search(path):
            chunks.append(f"{header}\n[generated or lock file: content not shown]")
        else:
            chunks.append(_strip_headers(chunk))
    before = int(earlier[1]) if earlier else 0
    fits = sum(len(c) for c in chunks) <= budget_chars
    shown = len(chunks) if fits else min(max(budget_chars // MIN_FILE_CHARS, 1), len(chunks))
    left = len(chunks) - shown + before
    rest = [f"[the diff of {left} more file{'s' if left > 1 else ''} is not shown]"] * (left > 0)
    if fits:
        return "\n".join([*chunks, *rest]), bool(rest)
    chunks = chunks[:shown]
    # Give every shown file a fair share, then hand what short files leave over to the long ones.
    share = budget_chars // len(chunks)
    spare = sum(share - len(c) for c in chunks if len(c) < share)
    long = sum(1 for c in chunks if len(c) >= share)
    limit = share + spare // max(long, 1)
    clipped = [_clip(c, limit)[0] for c in chunks]
    return "\n".join([*clipped, *rest]), True


def _describe(change: FileChange) -> str:
    verb = {"A": "added", "D": "deleted", "R": "renamed", "C": "copied"}.get(change.status)
    name = f"{change.old_path} -> {change.path}" if change.old_path else change.path
    counts = "binary" if change.binary else f"+{change.added} -{change.removed}"
    return f"- {name} ({verb + ', ' if verb else ''}{counts})"


def capacity(n_ctx: int, system_chars: int, max_prompt_tokens: int | None = None) -> int:
    """Tokens the list of files and the diff may take together.

    It is what the context window leaves and, with a time limit, what the model can read in
    that time once the system prompt is paid for.
    """
    tokens = max(n_ctx - RESERVED_TOKENS, 256)
    if max_prompt_tokens is not None:
        tokens = min(tokens, max_prompt_tokens - system_chars // PROSE_CHARS_PER_TOKEN)
    return max(tokens, MIN_DIFF_TOKENS * 2)


def cut_list(lines: list[str], tokens: int) -> list[str]:
    """A list of files cut to about `tokens`: as many as fit, then how many more there are."""
    more = MORE.fullmatch(lines[-1]) if lines else None
    files = lines[:-1] if more else lines
    total = len(files) + (int(more[1]) if more else 0)
    kept: list[str] = []
    size = 0
    for line in files:
        size += len(line) + 1
        if kept and size > tokens * LIST_CHARS_PER_TOKEN:
            break
        kept.append(line)
    return kept if len(kept) == total else [*kept, f"- ... and {total - len(kept)} more"]


def diff_budget(tokens: int, listed: list[str]) -> int:
    """Characters of diff to show once the list of files has taken its part of `tokens`."""
    used = sum(len(line) + 1 for line in listed) / LIST_CHARS_PER_TOKEN
    return int(max(tokens - used, MIN_DIFF_TOKENS) * CHARS_PER_TOKEN)


@dataclass(frozen=True)
class Limits:
    """What bounds a prompt's size."""

    n_ctx: int = 2048  # the model's context window, in tokens
    max_prompt_tokens: int | None = None  # what the model can read in the time allowed
    system_cached: bool = False  # the model has read the system prompt before: it costs no time

    @classmethod
    def within(cls, n_ctx: int, budget: Budget | None) -> "Limits":
        """The limits a context window and a backend's time budget (if any) set."""
        return cls(n_ctx) if budget is None else cls(n_ctx, budget.tokens, budget.warm)

    def room(self, system: str) -> int:
        """Tokens the list of files and the diff may take together."""
        charged = 0 if self.system_cached else len(system)
        return capacity(self.n_ctx, charged, self.max_prompt_tokens)


def build(
    change: Change,
    limits: Limits,
    subjects: list[str],
    reasoning: bool = False,
    version: str = DEFAULT_VERSION,
) -> Prompt:
    """The prompt for a change, sized to the context window and to the time allowed."""
    version, system = load(version)
    tokens = limits.room(system)
    # The list of files may take a third of the room: the diff says more.
    listed = cut_list([_describe(f) for f in change.files], tokens // 3)
    diff, truncated = compact(change.diff, diff_budget(tokens, listed))
    user = FILES + "\n".join(listed) + DIFF_START + diff + REQUEST
    if subjects:
        examples = "\n".join(f"- {s}" for s in subjects)
        user = (
            f"Recent commit messages in this repository (match their style):\n{examples}\n\n{user}"
        )
    if not reasoning:
        user += " /no_think"  # Qwen3's switch for answering without a reasoning block
    return Prompt(system, user, truncated or len(listed) != len(change.files), version)


def _parts(user: str) -> tuple[str, list[str], str, str] | None:
    """A logged user prompt as (what precedes the files, their list, the diff, what follows)."""
    intro, files, rest = user.partition(FILES)
    listed, start, rest = rest.partition(DIFF_START)
    diff, end, tail = rest.rpartition(REQUEST)
    return (
        (intro + files, listed.splitlines(), diff, end + tail) if files and start and end else None
    )


def refit(user: str, system: str, limits: Limits) -> str:
    """A logged user prompt cut to what a time limit allows (unchanged without one)."""
    parts = _parts(user)
    if parts is None or limits.max_prompt_tokens is None:
        return user
    intro, listed, diff, tail = parts
    tokens = replace(limits, n_ctx=1 << 30).room(system)  # it was cut to a context before
    listed = cut_list(listed, tokens // 3)
    diff = compact(diff, diff_budget(tokens, listed))[0]
    return intro + "\n".join(listed) + DIFF_START + diff + tail


def shorten(user: str) -> str:
    """A logged user prompt with half of its diff, for a model whose context it does not fit."""
    parts = _parts(user)
    if parts is None:
        return user[: len(user) // 2]
    intro, listed, diff, tail = parts
    cut = diff[: len(diff) // 2] + "\n[... the rest of the diff is not shown]"
    return intro + "\n".join(listed) + DIFF_START + cut + tail


def _typed(subject: str) -> str | None:
    """A subject that starts with a Conventional Commits type, in the usual lower case."""
    subject = BARE_TYPE.sub(r"\1: ", subject)
    found = TYPED.match(subject)
    if not found:
        return None
    summary = subject[found.end() :]
    first = summary.split(" ", 1)[0]
    if first.istitle() and first.isalpha():  # "Add", not "README" or "GoReleaser"
        summary = summary[0].lower() + summary[1:]
    return f"{found[1].lower()}{found[2] or ''}{found[3]}: {summary}".rstrip()


def _subject(line: str) -> str:
    """The subject line without the wrappers small models put around it.

    Its case follows its form: `type: summary` is lower case, as in Conventional Commits,
    and a plain subject starts with a capital.
    """
    subject = PREFIX.sub("", line).strip().strip("`\"'").strip().removesuffix(".")
    typed = _typed(subject)
    if typed is not None:
        return typed
    if subject[:1].islower() and not CONVENTIONAL.match(subject):
        subject = subject[0].upper() + subject[1:]
    return subject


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
    body = [line for line in lines[1:] if not line.startswith("```")]
    while body and not body[-1]:
        body.pop()
    subject = _subject(lines[0])
    message = "\n".join([subject, *body]) if any(body) else subject
    return Reply(message.strip(), reasoning)
