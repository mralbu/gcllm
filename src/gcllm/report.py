"""Judge scores by kind of message: what you accepted, edited, rejected, wrote yourself."""

from collections.abc import Iterable
from typing import Any

import polars as pl

from .store import Turn

KEYS = ["kind", "model"]


def kind(turn: Turn, target: str) -> str:
    """What a judged message is, from the point of view of the person committing."""
    if turn.outcome == "edited":
        return "edited (your version)" if target == "final_message" else "edited (model's draft)"
    return {"human": "written by hand", "eval": "eval candidate"}.get(turn.outcome, turn.outcome)


def frame(turns: Iterable[Turn], labels: Iterable[dict[str, Any]]) -> pl.DataFrame:
    """One row per judged message, with its latest score and one column per criterion."""
    by_id = {turn.turn_id: turn for turn in turns}
    latest = {(label["turn_id"], label["target"]): label for label in labels}
    rows = []
    for (turn_id, target), label in latest.items():
        turn = by_id.get(turn_id)
        if turn is None:
            continue
        criteria = {name: entry["score"] for name, entry in label.get("criteria", {}).items()}
        rows.append(
            {
                "turn_id": turn_id,
                "target": target,
                "kind": kind(turn, target),
                "model": turn.model or "",
                "source": turn.source,
                "repo": turn.repo_name,
                "timestamp": turn.timestamp,
                "judge": label.get("judge_model", ""),
                "seconds": None if turn.latency_ms is None else turn.latency_ms / 1000,
                "score": float(label["score"]),
                **criteria,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def criteria(judged: pl.DataFrame) -> list[str]:
    fixed = {"turn_id", "target", "source", "repo", "timestamp", "judge", "seconds", "score"}
    fixed |= set(KEYS)
    return [name for name in judged.columns if name not in fixed]


def summary(judged: pl.DataFrame) -> pl.DataFrame:
    """Mean score, per-criterion means and median generation time, by kind and model."""
    if judged.is_empty():
        schema = {"kind": pl.String, "model": pl.String, "messages": pl.UInt32, "score": pl.Float64}
        schema["seconds"] = pl.Float64
        return pl.DataFrame(schema=schema)
    means = [pl.col(name).mean() for name in ["score", *criteria(judged)]]
    return (
        judged.group_by(KEYS)
        .agg(pl.len().alias("messages"), *means, pl.col("seconds").median())
        .sort("score", "messages", descending=True)
    )


def render(table: pl.DataFrame) -> str:
    """The table as text, every row and column shown."""
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=200,
        fmt_str_lengths=60,
        float_precision=2,
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
    ):
        return str(table)
