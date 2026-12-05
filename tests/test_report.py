from pathlib import Path
from typing import Any

from click.testing import CliRunner
from hypothesis import given
from hypothesis import strategies as st

from gcllm import report
from gcllm.cli import APP_NAME, cli
from gcllm.store import Store, Turn


def turn(turn_id: str, outcome: str, **fields: Any) -> Turn:
    values: dict[str, Any] = {
        "turn_id": turn_id,
        "session_id": "s-" + turn_id,
        "seq": 0,
        "timestamp": "2026-01-01T00:00:00Z",
        "source": "history" if outcome == "human" else "gcllm",
        "repo_name": "project",
        "repo_id": "r1",
        "base": "abc",
        "files": ["app.py"],
        "lines_added": 1,
        "lines_removed": 1,
        "prompt": "Diff:\n+x",
        "truncated": False,
        "message": "Update app",
        "outcome": outcome,
        "model": None if outcome == "human" else "small.gguf",
    }
    return Turn(**{**values, **fields})


def label(turn_id: str, score: float, target: str = "message", **criteria: float) -> dict[str, Any]:
    return {
        "turn_id": turn_id,
        "target": target,
        "score": score,
        "judge_model": "judge",
        "rubric": "commit-v1",
        "criteria": {name: {"score": value} for name, value in criteria.items()},
    }


TURNS = [
    turn("a", "accepted", latency_ms=400),
    turn("b", "accepted", latency_ms=600),
    turn("c", "edited", final_message="Return two"),
    turn("d", "regenerated"),
    turn("e", "human"),
    turn(
        "f",
        "eval",
        source="eval",
        model="big.gguf",
        prompt_version="commit-v2",
        params={"max_seconds": 2.0},
    ),
    turn("g", "declined"),  # never judged
]
LABELS = [
    label("a", 1.0, accurate=1.0, specific=1.0),
    label("b", 0.5, accurate=1.0, specific=0.0),
    label("c", 0.0, accurate=0.0, specific=0.0),
    label("c", 1.0, "final_message", accurate=1.0, specific=1.0),
    label("d", 0.25, accurate=0.0, specific=1.0),
    label("d", 0.5, accurate=1.0, specific=0.0),  # judged again: this one counts
    label("e", 1.0, accurate=1.0, specific=1.0),
    {**label("f", 0.75, accurate=1.0, same_change=1.0), "rubric": "candidate-v1"},
    label("gone", 1.0),  # its turn is not in the log
]


def test_one_row_per_judged_message() -> None:
    judged = report.frame(TURNS, LABELS)
    assert judged.height == 7
    assert report.criteria(judged) == ["accurate", "specific", "same_change"]
    rows = {(r["turn_id"], r["target"]): r for r in judged.iter_rows(named=True)}
    assert rows[("c", "message")]["kind"] == "edited (model's draft)"
    assert rows[("c", "final_message")]["kind"] == "edited (your version)"
    assert rows[("d", "message")]["score"] == 0.5
    assert rows[("e", "message")]["kind"] == "written by hand"
    made = rows[("f", "message")]
    assert (made["model"], made["prompt"], made["max_s"]) == ("big.gguf", "commit-v2", 2.0)
    assert (made["rubric"], made["same_change"], made["specific"]) == ("candidate-v1", 1.0, None)


def test_summary_groups_by_what_made_and_what_graded_the_messages() -> None:
    table = report.summary(report.frame(TURNS, LABELS))
    rows = {(r["kind"], r["model"]): r for r in table.iter_rows(named=True)}
    assert rows[("accepted", "small.gguf")] == {
        "kind": "accepted",
        "model": "small.gguf",
        "prompt": "",
        "max_s": None,
        "rubric": "commit-v1",
        "messages": 2,
        "score": 0.75,
        "accurate": 1.0,
        "specific": 0.5,
        "same_change": None,
        "seconds": 0.5,
    }
    made = rows[("eval candidate", "big.gguf")]
    assert (made["score"], made["prompt"], made["max_s"]) == (0.75, "commit-v2", 2.0)
    assert rows[("written by hand", "")]["messages"] == 1
    assert rows[("written by hand", "")]["seconds"] is None
    # Rubrics are kept apart, the best group of each first.
    assert table["rubric"].to_list() == sorted(table["rubric"].to_list())
    plain = table.filter(rubric="commit-v1")["score"].to_list()
    assert plain == sorted(plain, reverse=True)
    assert "edited (your version)" in report.render(table)


@given(st.lists(st.tuples(st.sampled_from("abdef"), st.floats(0, 1)), max_size=30))
def test_summary_counts_every_judged_message_once(scores: list[tuple[str, float]]) -> None:
    labels = [label(turn_id, score) for turn_id, score in scores]
    table = report.summary(report.frame(TURNS, labels))
    assert table["messages"].sum() == len({turn_id for turn_id, _ in scores})
    if scores:
        assert 0 <= table["score"].min() <= table["score"].max() <= 1  # ty: ignore[unsupported-operator]


def test_cli_report(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["evals", "report"], prog_name=APP_NAME)
    assert result.exit_code == 1
    assert "run `gcllm evals label` first" in result.stderr
    store = Store()
    for item in TURNS:
        store.append_turn(item)
    for item in LABELS:
        store.append_label(item)
    csv = tmp_path / "judged.csv"
    result = runner.invoke(cli, ["evals", "report", "--csv", str(csv)], prog_name=APP_NAME)
    assert result.exit_code == 0
    assert "written by hand" in result.stdout
    assert csv.read_text().splitlines()[0].startswith("turn_id,target,kind,model")
    assert len(csv.read_text().splitlines()) == 8


def test_kinds() -> None:
    assert report.kind(turn("x", "declined"), "message") == "declined"
    assert report.kind(turn("x", "dry_run"), "message") == "dry_run"
