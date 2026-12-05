"""Tests for deterministic checks, judge scoring, calibration, and reporting."""

from hypothesis import given
from hypothesis import strategies as st

from gcllm import evals


@given(
    kind=st.sampled_from(evals.ALLOWED_TYPES),
    desc=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Nd"), whitelist_characters=" -_"),
        min_size=1,
        max_size=50,
    ).filter(lambda s: bool(s.strip()) and not s.startswith(" ") and not s.endswith(".")),
)
def test_check_format_accepts_valid_conventional_subjects(kind: str, desc: str) -> None:
    subject = f"{kind}: {desc}"
    result = evals.check_format(subject)
    assert result.passed is True
    assert result.score == 1.0
    assert result.failures == ()


def test_check_format_catches_common_failures() -> None:
    assert "empty" in evals.check_format("   ").failures
    assert "trailing_period" in evals.check_format("feat: add thing.").failures
    assert "multiple_lines" in evals.check_format("feat: a\n\nbody").failures
    assert "too_long" in evals.check_format("feat: " + "a" * 80).failures
    assert "not_conventional" in evals.check_format("Add thing").failures


@given(
    pairs=st.lists(st.tuples(st.booleans(), st.booleans()), max_size=50),
)
def test_calibration_invariants(pairs: list[tuple[bool, bool]]) -> None:
    cal = evals.compute_calibration(pairs)
    assert cal.total == len(pairs)
    assert cal.tp + cal.tn + cal.fp + cal.fn == cal.total
    assert cal.agree == cal.tp + cal.tn
    assert 0.0 <= cal.agreement <= 1.0


@given(
    accurate=st.booleans(),
    main_change=st.booleans(),
    specific=st.booleans(),
)
def test_score_judge_verdict_bounds(accurate: bool, main_change: bool, specific: bool) -> None:
    passed, score = evals.score_judge_verdict(
        {"accurate": accurate, "main_change": main_change, "specific": specific}
    )
    assert passed == (accurate and main_change)
    assert 0.0 <= score <= 1.0


def test_score_judge_verdict_handles_string_booleans() -> None:
    passed, score = evals.score_judge_verdict(
        {"accurate": "false", "main_change": "true", "specific": "false"}
    )
    assert passed is False
    assert score == 0.4


def test_build_report_aggregates_by_model_and_prompt() -> None:
    rows = [
        {
            "run_id": 1,
            "model": "m1",
            "prompt_name": "commit",
            "prompt_sha": "abcdef1234",
            "outcome": "eval",
            "latency_ms": 100,
            "rule_pass": 1,
            "human_pass": 1,
            "judge_score": 0.8,
        },
        {
            "run_id": 2,
            "model": "m1",
            "prompt_name": "commit",
            "prompt_sha": "abcdef1234",
            "outcome": "eval",
            "latency_ms": 300,
            "rule_pass": 0,
            "human_pass": 0,
            "judge_score": 0.4,
        },
    ]
    report = evals.build_report(rows)
    assert len(report) == 1
    row = report[0]
    assert row.model == "m1"
    assert row.prompt == "commit@abcdef"
    assert row.runs == 2
    assert row.rule_pass_rate == 0.5
    assert row.human_pass_rate == 0.5
    assert row.judge_score == 0.6000000000000001
    assert row.median_ms == 200
