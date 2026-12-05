import json
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gcllm import judge
from gcllm.backends import BackendError
from gcllm.store import Turn

from .conftest import FakeBackend

RUBRIC = judge.load_rubric()
CANDIDATE = judge.load_rubric(name=judge.CANDIDATE_RUBRIC)
RUBRICS = judge.load_rubrics()
OPTIONS = judge.Options()
NAMES = [c.name for c in RUBRIC.criteria]


def reply(**answers: str | int) -> str:
    return json.dumps({name: {"reason": "because", "answer": a} for name, a in answers.items()})


ALL_YES = reply(accurate="yes", main_change="yes", specific="yes")


def turn(**fields: object) -> Turn:
    base = Turn(
        turn_id="t1",
        session_id="s1",
        seq=0,
        timestamp="2026-01-01T00:00:00+00:00",
        source="gcllm",
        repo_name="project",
        repo_id="r1",
        base="abc",
        files=["app.py"],
        lines_added=1,
        lines_removed=1,
        prompt="Files changed:\n- app.py (+1 -1)\n\nDiff:\n+x\n\n"
        "Write the commit message for this change. /no_think",
        truncated=False,
        message="Update app",
        outcome="accepted",
    )
    return replace(base, **fields)


def job(message: str = "m", change: str = "d", rubric: judge.Rubric = RUBRIC) -> judge.Job:
    return judge.Job(turn(), "message", message, change, rubric)


def only_job(*turns: Turn, target: str = "message", turn_id: str = "t1") -> judge.Job:
    (found,) = [
        j for j in judge.jobs(turns, RUBRICS) if (j.turn.turn_id, j.target) == (turn_id, target)
    ]
    return found


def test_builtin_rubric_loads() -> None:
    assert NAMES == ["accurate", "main_change", "specific"]
    assert RUBRIC.aggregation == "weighted-mean"
    assert not RUBRIC.individual
    assert len(RUBRIC.sha) == 12


def test_the_candidate_rubric_compares_with_a_reference() -> None:
    assert [c.name for c in CANDIDATE.criteria] == ["accurate", "same_change", "specific"]
    assert CANDIDATE.reference
    assert not RUBRIC.reference
    assert (RUBRICS.plain, RUBRICS.candidate) == (RUBRIC, CANDIDATE)


def test_a_rubric_of_your_own_replaces_both(tmp_path: Path) -> None:
    path = tmp_path / "mine.toml"
    path.write_text('[[criterion]]\ndescription = "Is it short?"\n')
    mine = judge.load_rubrics(path)
    assert mine.plain == mine.candidate
    committed, proposal = turn(), turn(turn_id="t0", outcome="regenerated", message="Other")
    made = judge.jobs([proposal, committed], mine)
    assert [(j.turn.turn_id, j.rubric.name, j.reference) for j in made] == [
        ("t0", "mine", None),
        ("t1", "mine", None),
    ]
    # One that names a reference only grades the messages that have one.
    path.write_text('[judge]\nreference = "/tests/reference.txt"\n' + path.read_text())
    made = judge.jobs(
        [proposal, committed, turn(session_id="s2", outcome="declined")], (judge.load_rubrics(path))
    )
    assert [(j.turn.turn_id, j.reference) for j in made] == [("t0", "Update app")]


def test_rubric_from_a_file_is_named_after_it(tmp_path: Path) -> None:
    path = tmp_path / "mine.toml"
    path.write_text('[[criterion]]\ndescription = "Is it short?"\n')
    rubric = judge.load_rubric(path)
    assert rubric.name == "mine"
    assert [c.name for c in rubric.criteria] == ["criterion_1"]
    assert rubric.sha != RUBRIC.sha


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("not toml =", "invalid TOML"),
        ("[judge]\n", "no [[criterion]]"),
        ('[[criterion]]\nname = "a"\n', "no description"),
        ('[[criterion]]\ndescription = "d"\ntype = "numeric"\n', "not supported"),
        ('[[criterion]]\ndescription = "d"\n[scoring]\naggregation = "min"\n', "not supported"),
        (
            '[[criterion]]\nname = "a"\ndescription = "d"\n'
            '[[criterion]]\nname = "a"\ndescription = "e"\n',
            "unique",
        ),
    ],
)
def test_rubric_problems_are_reported(text: str, problem: str) -> None:
    with pytest.raises(judge.RubricError, match=problem.replace("[", r"\[")):
        judge.parse_rubric(text, "bad")


def test_change_text_keeps_only_the_change() -> None:
    logged = (
        "Recent commit messages in this repository (match their style):\n- Add app\n\n"
        "Files changed:\n- app.py (+1 -1)\n\nDiff:\n+x\n\n"
        "Write the commit message for this change. /no_think"
    )
    assert judge.change_text(logged) == "Files changed:\n- app.py (+1 -1)\n\nDiff:\n+x"


def test_schema_asks_for_a_reason_and_an_answer_per_criterion() -> None:
    likert = judge.Criterion("clarity", "Is it clear?", type="likert", points=4)
    made = judge.schema([*RUBRIC.criteria, likert])
    assert made["required"] == [*NAMES, "clarity"]
    assert made["properties"]["accurate"]["properties"]["answer"]["enum"] == ["yes", "no"]
    assert made["properties"]["clarity"]["properties"]["answer"]["maximum"] == 4


@given(st.integers(2, 10), st.data())
def test_likert_scores_are_between_zero_and_one_and_keep_order(
    points: int, data: st.DataObject
) -> None:
    item = judge.Criterion("c", "d", type="likert", points=points)
    low = data.draw(st.integers(1, points))
    high = data.draw(st.integers(low, points))
    a, b = judge.normalize(item, low), judge.normalize(item, high)
    assert a is not None
    assert b is not None
    assert 0.0 <= a <= b <= 1.0
    assert judge.normalize(item, 1) == 0.0
    assert judge.normalize(item, points) == 1.0
    negated = judge.normalize(replace(item, negate=True), low)
    assert negated == pytest.approx(1 - a)


@pytest.mark.parametrize("answer", ["maybe", "", None, 3, True, 0, 6, 2.5])
def test_answers_outside_the_scale_are_rejected(answer: object) -> None:
    binary = judge.Criterion("c", "d")
    likert = judge.Criterion("c", "d", type="likert")
    assert judge.normalize(binary, answer) is None
    if answer != 3:
        assert judge.normalize(likert, answer) is None


def test_binary_answers() -> None:
    item = judge.Criterion("c", "d")
    assert judge.normalize(item, "yes") == 1.0
    assert judge.normalize(item, " No ") == 0.0
    assert judge.normalize(replace(item, negate=True), "yes") == 0.0


@given(st.lists(st.floats(0, 1), min_size=3, max_size=3))
def test_weighted_mean_stays_within_the_scores(values: list[float]) -> None:
    scores = dict(zip(NAMES, values, strict=True))
    total = judge.aggregate(RUBRIC, scores)
    assert min(values) - 1e-9 <= total <= max(values) + 1e-9
    all_pass = replace(RUBRIC, aggregation="all-pass")
    assert judge.aggregate(all_pass, scores) == (1.0 if min(values) >= 1.0 else 0.0)


def test_accuracy_weighs_double() -> None:
    backend = FakeBackend(reply(accurate="no", main_change="yes", specific="yes"))
    graded = judge.judge_message(backend, job("Update app", "Diff:\n+x"), OPTIONS)
    assert graded["score"] == pytest.approx(0.5)
    assert graded["criteria"]["accurate"] == {
        "score": 0.0,
        "samples": [0.0],
        "agreement": 1.0,
        "reasons": ["because"],
    }


def test_one_call_grades_every_criterion_deterministically() -> None:
    backend = FakeBackend(ALL_YES)
    judge.judge_message(backend, job("Update app", "Diff:\n+x"), OPTIONS)
    (request,) = backend.requests
    assert request.temperature == 0.0
    assert request.json_schema == judge.schema(RUBRIC.criteria)
    assert "Commit message to grade:\nUpdate app" in request.user
    assert all(name in request.user for name in NAMES)
    assert "Reference" not in request.user
    assert request.system == judge.SYSTEM


def test_a_candidate_is_graded_against_the_committed_message() -> None:
    backend = FakeBackend(reply(accurate="yes", same_change="no", specific="yes"))
    proposal = turn(turn_id="t0", outcome="regenerated", message="Change things")
    graded = judge.label(backend, only_job(proposal, turn(), turn_id="t0"), OPTIONS)
    (request,) = backend.requests
    assert f"{judge.REFERENCE_NOTE}\nUpdate app\n\n" in request.user
    assert "Commit message to grade:\nChange things" in request.user
    # The change comes first, so that a local judge reads it once for all of its messages.
    assert request.user.startswith("Files changed:\n- app.py (+1 -1)\n\nDiff:\n+x\n\nReference")
    assert request.system == judge.SYSTEM
    assert (graded["rubric"], graded["score"]) == ("candidate-v1", pytest.approx(0.6))


def test_the_committed_message_is_graded_on_its_own() -> None:
    proposal = turn(turn_id="t0", outcome="regenerated", message="Change things")
    edited = turn(outcome="edited", final_message="Return two")
    made = judge.jobs([proposal, edited], RUBRICS)
    assert [(j.turn.turn_id, j.target, j.rubric.name, j.reference) for j in made] == [
        ("t0", "message", "candidate-v1", "Return two"),
        ("t1", "message", "candidate-v1", "Return two"),  # the draft that was edited
        ("t1", "final_message", "commit-v1", None),
    ]
    # Without a commit there is nothing to compare a proposal with.
    (alone,) = judge.jobs([turn(outcome="declined")], RUBRICS)
    assert (alone.rubric.name, alone.reference) == ("commit-v1", None)


def test_the_judge_reads_the_fullest_description_of_the_change() -> None:
    whole = "Files changed:\n- app.py (+1 -1)\n\nDiff:\n+x\n+y\n\nWrite the commit message"
    whole += " for this change. /no_think"
    committed = turn(full_prompt=whole)
    candidate = turn(turn_id="t2", seq=1, source="eval", outcome="eval", prompt="Diff:\n+cut")
    for made in judge.jobs([committed, candidate], RUBRICS):
        assert made.change.endswith("Diff:\n+x\n+y")


OUTCOMES = st.sampled_from(["accepted", "edited", "regenerated", "declined", "human", "eval"])


@given(st.lists(st.tuples(st.sampled_from(["s1", "s2", "s3"]), OUTCOMES), max_size=12))
def test_every_message_gets_exactly_one_job(spec: list[tuple[str, str]]) -> None:
    turns = [
        turn(
            turn_id=f"t{i}",
            session_id=session,
            seq=i,
            outcome=outcome,
            message=f"message {i}",
            final_message=f"final {i}" if outcome == "edited" else None,
        )
        for i, (session, outcome) in enumerate(spec)
    ]
    made = judge.jobs(turns, RUBRICS)
    wanted = [(t.turn_id, target) for t in turns for target, _ in judge.targets(t)]
    assert sorted((j.turn.turn_id, j.target) for j in made) == sorted(wanted)
    for found in made:
        # A reference is another message of the same change, and only candidates get one.
        assert (found.reference is not None) == found.rubric.reference
        assert found.reference != found.message


def test_individual_mode_asks_once_per_criterion() -> None:
    backend = FakeBackend(ALL_YES)
    judge.judge_message(backend, job(rubric=replace(RUBRIC, individual=True)), OPTIONS)
    assert len(backend.requests) == len(NAMES)
    assert [list(r.json_schema["properties"]) for r in backend.requests] == [[n] for n in NAMES]  # ty: ignore[not-subscriptable]


def test_samples_are_reduced_to_their_median() -> None:
    no = reply(accurate="no", main_change="yes", specific="yes")
    backend = FakeBackend(ALL_YES, no, ALL_YES)
    graded = judge.judge_message(backend, job(), judge.Options(samples=3))
    assert graded["criteria"]["accurate"]["samples"] == [1.0, 0.0, 1.0]
    assert graded["criteria"]["accurate"]["score"] == 1.0
    assert graded["criteria"]["accurate"]["agreement"] == pytest.approx(2 / 3)
    assert [r.temperature for r in backend.requests] == [0.0, 0.7, 0.7]
    assert [r.seed for r in backend.requests] == [0, 1, 2]


def test_an_unusable_sample_is_dropped() -> None:
    backend = FakeBackend("not json", ALL_YES)
    graded = judge.judge_message(backend, job(), judge.Options(samples=2))
    assert graded["criteria"]["specific"]["samples"] == [1.0]


@pytest.mark.parametrize(
    "text", ["not json", "[]", "{}", reply(accurate="yes", specific="perhaps")]
)
def test_no_valid_answer_is_an_error(text: str) -> None:
    with pytest.raises(BackendError, match="no valid answer"):
        judge.judge_message(FakeBackend(text), job(), OPTIONS)


def test_an_edited_message_is_graded_as_well() -> None:
    assert judge.targets(turn()) == [("message", "Update app")]
    assert judge.targets(turn(final_message="Update app")) == [("message", "Update app")]
    edited = turn(outcome="edited", final_message="Return two")
    assert judge.targets(edited) == [("message", "Update app"), ("final_message", "Return two")]


def test_label_records_what_was_graded_and_by_whom() -> None:
    backend = FakeBackend(ALL_YES)
    edited = turn(outcome="edited", final_message="Return two")
    label = judge.label(backend, only_job(edited, target="final_message"), OPTIONS)
    assert "Commit message to grade:\nReturn two" in backend.requests[0].user
    assert backend.requests[0].user.startswith("Files changed:\n- app.py (+1 -1)\n\nDiff:\n+x\n\n")
    wanted = {
        "turn_id": "t1",
        "target": "final_message",
        "rubric": "commit-v1",
        "rubric_sha": RUBRIC.sha,
        "judge_backend": "fake",
        "judge_model": "fake-model",
        "samples": 1,
        "score": 1.0,
    }
    assert wanted.items() <= label.items()


def test_a_diff_too_long_for_the_judge_is_halved() -> None:
    overflow = BackendError("too long", code="context")
    backend = FakeBackend(overflow, overflow, ALL_YES)
    long = turn(prompt="Files changed:\n- a (+1 -0)\n\nDiff:\n" + "+line\n" * 400)
    label = judge.label(backend, only_job(long), OPTIONS)
    sizes = [len(r.user) for r in backend.requests]
    assert sizes[0] > sizes[1] > sizes[2]
    assert "[... the rest of the diff is not shown]" in backend.requests[2].user
    assert label["score"] == 1.0


def test_a_diff_that_never_fits_is_an_error() -> None:
    backend = FakeBackend(BackendError("too long", code="context"))
    with pytest.raises(BackendError, match="too long"):
        judge.label(backend, only_job(turn()), OPTIONS)
    assert len(backend.requests) == judge.SHORTEN_ATTEMPTS


def test_other_backend_errors_are_not_retried() -> None:
    backend = FakeBackend(BackendError("server is down"))
    with pytest.raises(BackendError, match="down"):
        judge.label(backend, only_job(turn()), OPTIONS)
    assert len(backend.requests) == 1


def test_pending_skips_what_this_rubric_and_judge_already_labelled() -> None:
    first, second = turn(), turn(turn_id="t2", outcome="edited", final_message="Return two")
    backend = FakeBackend(ALL_YES)
    second = replace(second, session_id="s2")
    label = judge.label(backend, only_job(first), OPTIONS)
    jobs = judge.jobs([first, second], RUBRICS)
    todo, skipped = judge.pending(jobs, [label], "fake-model")
    assert [(j.turn.turn_id, j.target) for j in todo] == [
        ("t2", "message"),
        ("t2", "final_message"),
    ]
    assert skipped == 1
    # Another judge model, or an edited rubric, starts over.
    assert len(judge.pending(jobs, [label], "other")[0]) == 3
    edited = judge.Rubrics(replace(RUBRIC, sha="x"), CANDIDATE)
    assert len(judge.pending(judge.jobs([first], edited), [label], "fake-model")[0]) == 1


def test_run_reports_failures_and_carries_on() -> None:
    backend = FakeBackend(BackendError("server is down"), ALL_YES)
    todo = judge.jobs([turn(), turn(turn_id="t2", session_id="s2")], RUBRICS)
    first, second = judge.run(backend, todo, OPTIONS)
    assert (first.label, first.error) == (None, "server is down")
    assert second.label is not None
    assert second.label["turn_id"] == "t2"
