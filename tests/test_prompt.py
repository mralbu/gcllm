from hypothesis import given
from hypothesis import strategies as st

from gcllm import prompt
from gcllm.gitops import Change, FileChange


def diff_for(path: str, lines: int) -> str:
    body = "\n".join(f"+line {i} of {path}" for i in range(lines))
    return (
        f"diff --git a/{path} b/{path}\nindex 111..222 100644\n--- a/{path}\n+++ b/{path}\n{body}\n"
    )


def change(diff: str) -> Change:
    files = (FileChange("a.py", 3, 1, "M"), FileChange("new.py", 2, 0, "R", "old.py"))
    return Change("project", "abc", "0" * 40, files, patch=diff, diff=diff)


def test_parse_strips_reasoning_quotes_and_period() -> None:
    reply = prompt.parse('<think>\nlook at diff\n</think>\n\n"Add idle timeout to server."\n')
    assert reply.message == "Add idle timeout to server"
    assert reply.reasoning == "look at diff"


def test_parse_drops_labels_and_code_fences() -> None:
    assert prompt.parse("```\nCommit message: Fix typo\n```").message == "Fix typo"


def test_parse_keeps_a_body() -> None:
    assert (
        prompt.parse("Add cache\n\nAvoids reloading.").message == "Add cache\n\nAvoids reloading."
    )


def test_parse_reports_no_message_for_an_unfinished_reasoning_block() -> None:
    reply = prompt.parse("<think>\nstill thinking about")
    assert reply.message == ""
    assert reply.reasoning == "still thinking about"


@given(st.text())
def test_parse_never_returns_reasoning_tags(raw: str) -> None:
    message = prompt.parse(raw).message
    assert "<think>" not in message
    assert message == message.strip()


def test_compact_keeps_a_short_diff_and_drops_index_lines() -> None:
    text, truncated = prompt.compact(diff_for("a.py", 3), 10_000)
    assert not truncated
    assert "+line 2 of a.py" in text
    assert "index 111..222" not in text


def test_compact_summarizes_lock_files() -> None:
    text, _ = prompt.compact(diff_for("uv.lock", 500) + diff_for("a.py", 2), 10_000)
    assert "line 3 of uv.lock" not in text
    assert "content not shown" in text
    assert "+line 1 of a.py" in text


@given(st.lists(st.integers(1, 400), min_size=1, max_size=30), st.integers(500, 6000))
def test_compact_respects_the_budget_and_names_every_file(sizes: list[int], budget: int) -> None:
    diff = "".join(diff_for(f"f{i}.py", n) for i, n in enumerate(sizes))
    text, truncated = prompt.compact(diff, budget)
    for i in range(len(sizes)):
        assert f"diff --git a/f{i}.py" in text
    per_file_overhead = len("diff --git a/f99.py b/f99.py\n[... 400 more lines not shown]\n")
    if truncated:
        assert len(text) <= budget + len(sizes) * per_file_overhead
    else:
        assert "not shown" not in text


def test_compact_names_the_files_it_cannot_show() -> None:
    diff = "".join(diff_for(f"f{i}.py", 100) for i in range(20))
    text, truncated = prompt.compact(diff, 1000)
    assert truncated
    assert "+line 0 of f0.py" in text
    assert "+line 0 of f19.py" not in text
    assert "diff --git a/f19.py b/f19.py\n[diff not shown]" in text


def test_build_lists_files_and_turns_reasoning_off_by_default() -> None:
    built = prompt.build(change(diff_for("a.py", 2)), 2048, [])
    assert "- a.py (+3 -1)" in built.user
    assert "- old.py -> new.py (renamed, +2 -0)" in built.user
    assert built.user.endswith("/no_think")
    assert "imperative" in built.system
    assert "Recent commit messages" not in built.user


def test_build_with_reasoning_and_style_examples() -> None:
    built = prompt.build(change(diff_for("a.py", 2)), 2048, ["fix: typo"], reasoning=True)
    assert "/no_think" not in built.user
    assert "- fix: typo" in built.user


def test_build_truncates_to_the_context_window() -> None:
    built = prompt.build(change(diff_for("a.py", 5000)), 1024, [])
    assert built.truncated
    assert len(built.user) < 1024 * prompt.CHARS_PER_TOKEN


def test_shorten_halves_the_diff_and_keeps_the_request() -> None:
    user = "Files changed:\n- a (+9 -0)\n\nDiff:\n" + "+line\n" * 100
    user += "\n\nWrite the commit message for this change. /no_think"
    short = prompt.shorten(user)
    assert len(short) < len(user) * 0.6
    assert short.startswith("Files changed:\n- a (+9 -0)")
    assert short.endswith(
        "[... the rest of the diff is not shown]\n\n"
        "Write the commit message for this change. /no_think"
    )
    assert len(prompt.shorten("no usual ending " * 10)) == 80
