"""Tests for deterministic checks, judge scoring, calibration, reporting, and JSONL import."""

import json
import tempfile
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gcllm import evals, git


@given(
    kind=st.sampled_from(evals.ALLOWED_TYPES),
    scope=st.one_of(
        st.none(),
        st.text(
            alphabet=st.characters(whitelist_categories=("Ll", "Nd"), whitelist_characters="-_"),
            min_size=1,
            max_size=10,
        ),
    ),
    breaking=st.booleans(),
    desc=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Nd"), whitelist_characters=" -_"),
        min_size=1,
        max_size=40,
    ).filter(lambda s: bool(s.strip()) and not s.startswith(" ") and not s.endswith(".")),
)
def test_check_format_accepts_valid_conventional_subjects(
    kind: str, scope: str | None, breaking: bool, desc: str
) -> None:
    scope_part = f"({scope})" if scope is not None else ""
    bang = "!" if breaking else ""
    subject = f"{kind}{scope_part}{bang}: {desc}"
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


_NON_EMPTY_TEXT = st.text(min_size=1, max_size=60).filter(lambda s: bool(s.strip()))


@given(
    records=st.lists(
        st.fixed_dictionaries(
            {
                "repo": _NON_EMPTY_TEXT,
                "sha": _NON_EMPTY_TEXT,
                "diff": _NON_EMPTY_TEXT,
                "message": _NON_EMPTY_TEXT,
                "diff_stat": st.text(max_size=40),
            }
        ),
        max_size=10,
    ),
    limit=st.one_of(st.none(), st.integers(min_value=1, max_value=12)),
)
def test_iter_jsonl_commits_round_trips_and_respects_limit(
    records: list[dict[str, str]],
    limit: int | None,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        jsonl_file = Path(tmp) / "dataset.jsonl"
        jsonl_file.write_text(
            "\n".join(json.dumps(rec) for rec in records) + ("\n" if records else ""),
            encoding="utf-8",
        )
        parsed = list(evals.iter_jsonl_commits(jsonl_file, limit=limit))

    expected = records[:limit] if limit is not None else records
    assert len(parsed) == len(expected)
    for item, rec in zip(parsed, expected, strict=True):
        assert item.repo == rec["repo"].strip()
        assert item.sha == rec["sha"].strip()
        assert item.diff == rec["diff"][: git.MAX_DIFF_CHARS]
        assert item.message == rec["message"].strip()
        assert item.diff_stat == rec["diff_stat"].strip()


def test_iter_jsonl_commits_supports_aliases_defaults_and_truncation(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "commitbench.jsonl"
    long_diff = "+x\n" * (git.MAX_DIFF_CHARS // 2)
    lines = [
        "",
        json.dumps(
            {
                "project": "org/repo",
                "hash": "abc1234",
                "diff": long_diff,
                "human_message": "  fix: handle edge case  ",
                "date": "2026-01-01T00:00:00+00:00",
            }
        ),
        "   ",
        json.dumps({"diff": "+print(1)\n"}),
    ]
    jsonl_file.write_text("\n".join(lines), encoding="utf-8")

    items = list(evals.iter_jsonl_commits(jsonl_file))
    assert len(items) == 2

    first, second = items
    assert first.repo == "org/repo"
    assert first.sha == "abc1234"
    assert len(first.diff) == git.MAX_DIFF_CHARS
    assert first.message == "fix: handle edge case"
    assert first.created_at == "2026-01-01T00:00:00+00:00"
    assert first.diff_stat == ""

    assert second.repo == "commitbench"
    assert second.sha is None
    assert second.message is None
    assert second.created_at is None


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("{not valid json\n", "invalid JSON"),
        ("[1, 2, 3]\n", "expected a JSON object"),
        ('{"repo": "r"}\n', "missing non-empty 'diff'"),
        ('{"diff": "   "}\n', "missing non-empty 'diff'"),
        ('{"diff": "+a", "repo": 123}\n', "'repo' must be a string"),
    ],
)
def test_iter_jsonl_commits_rejects_invalid_records(
    tmp_path: Path, content: str, match: str
) -> None:
    jsonl_file = tmp_path / "bad.jsonl"
    jsonl_file.write_text(content, encoding="utf-8")
    with pytest.raises(evals.JsonlError, match=match):
        list(evals.iter_jsonl_commits(jsonl_file))
