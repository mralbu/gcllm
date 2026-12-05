import re
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gcllm import paths, prompt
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


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("- Update the README", "Update the README"),
        ("* update the README", "Update the README"),
        ('git commit -m "Add a cache"', "Add a cache"),
        ('Git commit "Add a cache', "Add a cache"),
        ("Git commit hooks for linting", "Git commit hooks for linting"),
        ("The commit message is: Add a cache", "Add a cache"),
        ("Here is the commit message: add a cache.", "Add a cache"),
        ("just added a cache", "Just added a cache"),
        ("fix(ci): pin the runner", "fix(ci): pin the runner"),
        ("docs: explain the cache", "docs: explain the cache"),
        ("Commit to the cache", "Commit to the cache"),
    ],
)
def test_parse_removes_the_wrappers_small_models_add(raw: str, message: str) -> None:
    assert prompt.parse(raw).message == message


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
def test_compact_respects_the_budget_and_accounts_for_every_file(
    sizes: list[int], budget: int
) -> None:
    diff = "".join(diff_for(f"f{i}.py", n) for i, n in enumerate(sizes))
    text, truncated = prompt.compact(diff, budget)
    shown = text.count("diff --git ")
    left = re.search(r"the diff of (\d+) more files? is not shown", text)
    assert shown + (int(left[1]) if left else 0) == len(sizes)
    # Each shown file may end with a note on what was clipped; one line counts the others.
    notes = shown * len("[... 400 more lines not shown]\n") + 50
    if truncated:
        assert len(text) <= budget + notes
    else:
        assert "not shown" not in text


def test_compact_counts_the_files_it_cannot_show() -> None:
    diff = "".join(diff_for(f"f{i}.py", 100) for i in range(20))
    text, truncated = prompt.compact(diff, 1000)
    assert truncated
    assert "+line 0 of f0.py" in text
    assert "+line 0 of f1.py" in text
    assert "f2.py" not in text
    assert text.endswith("[the diff of 18 more files is not shown]")
    assert prompt.compact(diff, 7600)[0].endswith("[the diff of 1 more file is not shown]")
    # Compacting what was compacted keeps count of the files left out before.
    again, truncated = prompt.compact(text, 400)
    assert truncated
    assert again.endswith("[the diff of 19 more files is not shown]")
    assert prompt.compact(text, 100_000) == (text, True)


def many_files(count: int) -> Change:
    files = tuple(FileChange(f"src/package/module_{i}.py", 5, 0, "A") for i in range(count))
    diff = "".join(diff_for(f.path, 5) for f in files)
    return Change("project", "abc", "0" * 40, files, patch=diff, diff=diff)


def test_a_long_list_of_files_is_cut_to_a_share_of_the_prompt() -> None:
    whole = prompt.build(many_files(8), prompt.Limits(), [])
    assert "more" not in whole.user
    timed = prompt.build(many_files(200), prompt.Limits(2048, 450), [])
    listed = timed.user.split("\n\nDiff:\n")[0].splitlines()
    assert listed[1] == "- src/package/module_0.py (added, +5 -0)"
    assert listed[-1] == f"- ... and {200 - (len(listed) - 2)} more"
    assert timed.truncated
    assert len(timed.user) < 450 * prompt.LIST_CHARS_PER_TOKEN
    # Without a time limit it is the context window that bounds the list.
    fits = prompt.build(many_files(200), prompt.Limits(2048), [])
    assert len(fits.user) < (2048 - prompt.RESERVED_TOKENS) * prompt.LIST_CHARS_PER_TOKEN
    # A logged prompt is cut for a time limit in the same way.
    again = prompt.refit(fits.user, fits.system, prompt.Limits(2048, 450))
    assert again == timed.user


@given(st.integers(1, 60), st.integers(0, 1000), st.integers(0, 1000))
def test_the_file_list_accounts_for_every_file(count: int, first: int, second: int) -> None:
    whole = [f"- src/module_{i}.py (+{i} -0)" for i in range(count)]

    def total(lines: list[str]) -> int:
        more = prompt.MORE.fullmatch(lines[-1])
        named = lines[:-1] if more else lines
        assert named == whole[: len(named)]
        assert named
        return len(named) + (int(more[1]) if more else 0)

    cut = prompt.cut_list(whole, first)
    assert total(cut) == count
    assert total(prompt.cut_list(cut, second)) == count  # cutting again loses no file
    assert prompt.cut_list(cut, first) == cut


def test_build_lists_files_and_turns_reasoning_off_by_default() -> None:
    built = prompt.build(change(diff_for("a.py", 2)), prompt.Limits(), [])
    assert "- a.py (+3 -1)" in built.user
    assert "- old.py -> new.py (renamed, +2 -0)" in built.user
    assert built.user.endswith("/no_think")
    assert "imperative" in built.system
    assert "Recent commit messages" not in built.user


def test_build_with_reasoning_and_style_examples() -> None:
    built = prompt.build(change(diff_for("a.py", 2)), prompt.Limits(), ["fix: typo"], True)
    assert "/no_think" not in built.user
    assert "- fix: typo" in built.user


def test_build_truncates_to_the_context_window() -> None:
    built = prompt.build(change(diff_for("a.py", 5000)), prompt.Limits(1024), [])
    assert built.truncated
    assert len(built.user) < 1024 * prompt.CHARS_PER_TOKEN


def test_build_cuts_the_diff_to_what_can_be_read_in_time() -> None:
    whole = prompt.build(change(diff_for("a.py", 100)), prompt.Limits(), [])
    timed = prompt.build(change(diff_for("a.py", 100)), prompt.Limits(2048, 400), [])
    assert (whole.truncated, timed.truncated) == (False, True)
    assert len(timed.user) < 400 * prompt.CHARS_PER_TOKEN < len(whole.user)
    assert "+line 0 of a.py" in timed.user
    # A change that is short enough is shown whole, whatever the limit.
    small = change(diff_for("a.py", 3))
    limited = prompt.build(small, prompt.Limits(2048, 400), [])
    assert limited.user == prompt.build(small, prompt.Limits(), []).user


@given(st.integers(0, 4000), st.integers(0, 3000), st.one_of(st.none(), st.integers(0, 5000)))
def test_a_time_limit_only_ever_shrinks_the_room_for_the_change(
    n_ctx: int, system: int, tokens: int | None
) -> None:
    room = prompt.capacity(n_ctx, system, tokens)
    assert prompt.MIN_DIFF_TOKENS < room <= prompt.capacity(n_ctx, system)
    if tokens is not None:
        assert room <= prompt.capacity(n_ctx, system, tokens + 100)
    # However long the list of files, some of the diff is shown.
    listed = prompt.cut_list([f"- file_{i}.py (+1 -0)" for i in range(500)], room // 3)
    assert prompt.diff_budget(room, listed) >= room / 2 * prompt.CHARS_PER_TOKEN


def test_prompt_versions() -> None:
    assert prompt.DEFAULT_VERSION in prompt.versions()
    assert "commit-v2" in prompt.versions()
    for name in prompt.versions():
        version, text = prompt.load(name)
        assert (version, bool(text)) == (name, True)
    built = prompt.build(change(diff_for("a.py", 2)), prompt.Limits(), [], version="commit-v2")
    assert (built.version, built.system) == ("commit-v2", prompt.load("commit-v2")[1])
    with pytest.raises(LookupError, match="unknown prompt 'nope': use one of commit-v1"):
        prompt.load("nope")
    assert {"conventional-v1", "conventional-v2"} <= set(prompt.versions())


def test_a_prompt_of_your_own_is_versioned_by_its_text(tmp_path: Path) -> None:
    path = tmp_path / "mine.md"
    path.write_text("Describe the change in five words.\n")
    version, text = prompt.load(str(path))
    assert text == "Describe the change in five words."
    assert version.startswith("mine@")
    path.write_text("Describe the change in six words.\n")
    assert prompt.load(str(path))[0] not in (version, "mine")


def own(name: str, text: str) -> Path:
    path = paths.prompts_dir() / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_your_prompts_are_found_by_name_in_the_config_directory() -> None:
    assert prompt.own() == []
    own("team", "Write the subject in French.\n")
    own("notes", "x")
    (paths.prompts_dir() / "README.txt").write_text("not a prompt")
    assert prompt.own() == ["notes", "team"]
    version, text = prompt.load("team")
    assert text == "Write the subject in French."
    assert re.fullmatch(r"team@[0-9a-f]{8}", version)
    own("team", "Write the subject in German.\n")
    assert prompt.load("team")[0] != version  # an edited prompt is another version
    with pytest.raises(
        prompt.PromptError, match=r"unknown prompt 'nope': .*commit-v2, .*notes, team"
    ):
        prompt.load("nope")
    own("blank", "\n")
    with pytest.raises(prompt.PromptError, match=r"blank\.md is empty"):
        prompt.load("blank")


def test_create_starts_a_prompt_as_a_copy_and_keeps_an_existing_one() -> None:
    path, created = prompt.create("team", "commit-v2")
    assert (path, created) == (paths.prompts_dir() / "team.md", True)
    assert path.read_text() == prompt.load("commit-v2")[1] + "\n"
    path.write_text("Mine.\n")
    assert prompt.create("team", "commit-v1") == (path, False)
    assert path.read_text() == "Mine.\n"
    assert prompt.create("other", "team")[0].read_text() == "Mine.\n"
    with pytest.raises(prompt.PromptError, match="unknown prompt 'nope'"):
        prompt.create("third", "nope")
    assert prompt.own() == ["other", "team"]


@pytest.mark.parametrize("name", ["", "../escape", "a/b", ".hidden", "with space", "x.md/"])
def test_a_prompt_name_cannot_leave_the_prompts_directory(name: str) -> None:
    with pytest.raises(prompt.PromptError, match="is not a name for a prompt"):
        prompt.own_path(name)


def test_your_prompt_cannot_take_the_name_of_a_built_in_one() -> None:
    with pytest.raises(prompt.PromptError, match="conventional-v1 is one of gcllm's own prompts"):
        prompt.create("conventional-v1", "commit-v1")


@given(st.from_regex(prompt.NAME, fullmatch=True))
def test_a_valid_prompt_name_is_a_file_of_the_prompts_directory(name: str) -> None:
    if name not in prompt.versions():
        assert prompt.own_path(name).parent == paths.prompts_dir()
        assert prompt.own_path(name).name == f"{name}.md"


def test_the_conventional_prompts_name_every_type() -> None:
    for name in ("conventional-v1", "conventional-v2"):
        text = prompt.load(name)[1]
        assert "Conventional Commits" in text
        for kind in prompt.TYPES:
            assert f"\n- {kind} " in text


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("Feat: Add CSV export", "feat: add CSV export"),
        ("fix(ci): Pin setup-uv to v7.", "fix(ci): pin setup-uv to v7"),
        ("FEAT!: Drop Python 3.12", "feat!: drop Python 3.12"),
        ("docs:Update README", "docs: update README"),
        ("docs: README explains the limit", "docs: README explains the limit"),
        ("ci: GoReleaser builds the binaries", "ci: GoReleaser builds the binaries"),
        ("`chore: bump deps`", "chore: bump deps"),
        ("add: new files", "add: new files"),  # not a type: left alone
        ("feat add the contribution guide", "feat: add the contribution guide"),  # a lost colon
        ("ci update setup-uv to v7", "ci: update setup-uv to v7"),
        ("fix typo in the guide", "Fix typo in the guide"),  # a plain subject
        ("test the parser with empty input", "Test the parser with empty input"),
        ("Feat Flags for the beta", "Feat Flags for the beta"),
        ("Fix typo in README", "Fix typo in README"),
        ("fix typo: use the right word", "Fix typo: use the right word"),
    ],
)
def test_parse_writes_conventional_subjects_in_lower_case(raw: str, message: str) -> None:
    assert prompt.parse(raw).message == message


@given(
    st.sampled_from(prompt.TYPES).flatmap(
        lambda kind: st.tuples(
            st.just(kind),
            st.sampled_from([kind, kind.upper(), kind.capitalize()]),
        )
    ),
    st.sampled_from(["", "(cli)", "(a-b)"]),
    st.sampled_from(["", "!"]),
    st.from_regex(r"[A-Za-z][A-Za-z0-9 ,_-]{0,40}[A-Za-z0-9]", fullmatch=True),
)
def test_a_typed_subject_keeps_its_parts_and_parsing_it_again_changes_nothing(
    kinds: tuple[str, str], scope: str, breaking: str, summary: str
) -> None:
    kind, written = kinds
    message = prompt.parse(f"{written}{scope}{breaking}: {summary}").message
    head, _, rest = message.partition(": ")
    assert head == f"{kind}{scope}{breaking}"
    assert rest.lower() == " ".join(summary.split()).lower() or rest.lower() == summary.lower()
    assert prompt.parse(message).message == message


def test_refit_cuts_a_logged_prompt_like_build_does() -> None:
    logged = prompt.build(
        change(diff_for("a.py", 300) + diff_for("b.py", 300)), prompt.Limits(), []
    )
    cut = prompt.refit(logged.user, logged.system, prompt.Limits(2048, 400))
    assert len(cut) < len(logged.user) / 3
    assert cut.startswith("Files changed:\n- a.py (+3 -1)")
    assert cut.endswith("Write the commit message for this change. /no_think")
    assert "+line 0 of a.py" in cut
    assert "+line 0 of b.py" not in cut  # room for one file only
    assert "[the diff of 1 more file is not shown]" in cut
    assert prompt.refit(logged.user, logged.system, prompt.Limits()) == logged.user
    assert prompt.refit(logged.user, logged.system, prompt.Limits(2048, 100_000)) == logged.user
    limits = prompt.Limits(2048, 400)
    assert prompt.refit("not a logged prompt", logged.system, limits) == "not a logged prompt"
    # A model that has read the system prompt before has that much more time for the change.
    warm = prompt.refit(logged.user, logged.system, prompt.Limits(2048, 400, system_cached=True))
    assert len(cut) < len(warm) < len(logged.user)


def test_shorten_halves_the_diff_and_keeps_the_request() -> None:
    user = "Files changed:\n- a (+9 -0)\n\nDiff:\n" + "+line\n" * 100
    user += "\n\nWrite the commit message for this change. /no_think"
    short = prompt.shorten(user)
    assert short.count("+line") == 50
    assert short.startswith("Files changed:\n- a (+9 -0)")
    assert short.endswith(
        "[... the rest of the diff is not shown]\n\n"
        "Write the commit message for this change. /no_think"
    )
    assert len(prompt.shorten("no usual ending " * 10)) == 80
