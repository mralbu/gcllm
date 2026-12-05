import json
from dataclasses import replace
from pathlib import Path

import pytest
from click.testing import CliRunner

from gcllm import dataset
from gcllm.cli import APP_NAME, cli
from gcllm.dataset import Selection
from gcllm.store import Store, Turn

PROMPT = (
    "Files changed:\n- app.py (+1 -1)\n\nDiff:\n+    return 2\n\n"
    "Write the commit message for this change. /no_think"
)


def turn(turn_id: str, outcome: str, **fields: object) -> Turn:
    base = Turn(
        turn_id=turn_id,
        session_id="s1",
        seq=0,
        timestamp="2026-01-02T00:00:00Z",
        source="gcllm",
        repo_name="project",
        repo_id="r1",
        base="abc",
        files=["app.py"],
        lines_added=1,
        lines_removed=1,
        prompt=PROMPT,
        truncated=False,
        message="Update app",
        outcome=outcome,
        model="small.gguf",
        prompt_version="commit-v1",
    )
    return replace(base, **fields)


def label(turn_id: str, score: float, target: str = "message", rubric: str = "commit-v1") -> dict:
    criteria = {"accurate": {"score": score, "reasons": ["because"]}}
    return {
        "turn_id": turn_id,
        "target": target,
        "score": score,
        "rubric": rubric,
        "judge_model": "judge.gguf",
        "criteria": criteria,
    }


SESSION = [
    turn("a", "regenerated", message="Change things"),
    turn("b", "edited", seq=1, final_message="Return two", commit_sha="c0ffee", latency_ms=800),
    turn(
        "c",
        "eval",
        seq=2,
        source="eval",
        message="Return 2 from main",
        model="big.gguf",
        prompt_version="commit-v2",
        params={"max_seconds": 2.0},
        latency_ms=1500,
    ),
]
OTHERS = [
    turn("d", "human", session_id="s2", source="history", repo_name="other", model=None),
    turn("e", "declined", session_id="s3"),
]
LABELS = [
    label("a", 0.2, rubric="candidate-v1"),
    label("b", 0.4, rubric="candidate-v1"),
    label("b", 0.5, "final_message"),
    label("b", 1.0, "final_message"),  # graded again: the latest counts
    label("c", 0.8, rubric="candidate-v1"),
]


def select(**selection: object) -> tuple[list[str], dict[str, int]]:
    labels = dataset.latest_labels(LABELS)
    chosen, skipped = dataset.select([*SESSION, *OTHERS], labels, Selection(**selection))  # ty: ignore[invalid-argument-type]
    return [item.reference.turn_id for item in chosen], dict(skipped)


def test_only_committed_changes_are_selected() -> None:
    assert select() == (["b", "d"], {"not committed": 1})


@pytest.mark.parametrize(
    ("selection", "kept", "reason"),
    [
        ({"source": "history"}, ["d"], "other source"),
        ({"repos": ("other",)}, ["d"], "other repository"),
        ({"exclude_repos": ("other",)}, ["b"], "excluded repository"),
        ({"min_score": 0.9}, ["b"], "not judged yet"),
        ({"min_score": 1.1}, [], "score below the minimum"),
    ],
)
def test_selection(selection: dict[str, object], kept: list[str], reason: str) -> None:
    chosen, skipped = select(**selection)
    assert chosen == kept
    assert skipped[reason] == 1


def test_a_change_that_may_hold_a_secret_is_left_out() -> None:
    key = "AKIA" + "ABCDEFGHIJKLMNOP"
    leaky = [
        turn("x", "accepted", session_id="s4", prompt=PROMPT.replace("return 2", f"key = '{key}'")),
        turn("y", "accepted", session_id="s5", files=[".env"]),
        turn("z", "accepted", session_id="s6", message=f"Use {key}"),
    ]
    chosen, skipped = dataset.select(leaky, {}, Selection())
    assert (chosen, dict(skipped)) == ([], {"may hold a secret": 3})
    chosen, _ = dataset.select(leaky, {}, Selection(allow_secrets=True))
    assert len(chosen) == 3


def test_a_record_holds_the_change_its_message_and_every_other_proposal() -> None:
    made = dataset.record(dataset.Item(SESSION, SESSION[1]), dataset.latest_labels(LABELS))
    assert made["change"] == "Files changed:\n- app.py (+1 -1)\n\nDiff:\n+    return 2"
    wanted = {"id": "s1", "repo": "project", "commit": "c0ffee", "outcome": "edited"}
    assert wanted.items() <= made.items()
    assert made["message"] == "Return two"
    assert made["label"] == {
        "score": 1.0,
        "rubric": "commit-v1",
        "judge": "judge.gguf",
        "criteria": {"accurate": 1.0},
    }
    assert [(c["message"], c["outcome"], c["label"]["score"]) for c in made["candidates"]] == [
        ("Change things", "regenerated", 0.2),
        ("Update app", "edited", 0.4),  # the draft that was edited into the committed message
        ("Return 2 from main", "eval", 0.8),
    ]
    last = made["candidates"][-1]
    assert (last["model"], last["prompt"], last["max_seconds"], last["seconds"]) == (
        "big.gguf",
        "commit-v2",
        2.0,
        1.5,
    )


def test_the_whole_change_is_exported_when_the_model_saw_less() -> None:
    whole = PROMPT.replace("+    return 2", "+    return 2\n+    # and more")
    cut = turn("b", "accepted", truncated=True, full_prompt=whole)
    made = dataset.record(dataset.Item([cut], cut), {})
    assert made["change"].endswith("+    return 2\n+    # and more")
    assert (made["truncated"], made["label"], made["candidates"]) == (False, None, [])


def test_export_writes_one_json_line_per_change(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "commits.jsonl"
    report = dataset.export_jsonl([*SESSION, *OTHERS], LABELS, out, Selection())
    assert (report.exported, dict(report.skipped)) == (["s1", "s2"], {"not committed": 1})
    first, second = (json.loads(line) for line in out.read_text().splitlines())
    assert (first["id"], second["id"]) == ("s1", "s2")
    assert (second["message"], second["candidates"]) == ("Update app", [])


def test_cli_export(tmp_path: Path) -> None:
    store = Store()
    for item in [*SESSION, *OTHERS]:
        store.append_turn(item)
    for item in LABELS:
        store.append_label(item)
    out = tmp_path / "commits.jsonl"
    runner = CliRunner()
    result = runner.invoke(
        cli, ["evals", "export", str(out), "--min-score", "0.9"], prog_name=APP_NAME
    )
    assert (result.exit_code, result.stdout) == (0, f"exported 1 change(s) to {out}\n")
    assert "skipped 1: not judged yet" in result.stderr
    assert json.loads(out.read_text())["message"] == "Return two"
