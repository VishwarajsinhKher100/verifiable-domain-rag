from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from .common import load_run_history

METRICS = (
    ("Recall@k", ("recall_at_k",)),
    ("Groundedness", ("groundedness_faithfulness",)),
    ("Citation accuracy", ("citation_accuracy",)),
    ("Abstention accuracy", ("abstention_accuracy",)),
    ("Latency p50 (ms)", ("latency_ms", "total_p50")),
    ("Latency p95 (ms)", ("latency_ms", "total_p95")),
)


def _nested_value(
    value: dict[str, Any],
    path: tuple[str, ...],
) -> Any:
    current: Any = value

    for key in path:
        if not isinstance(current, dict):
            return None

        current = current.get(key)

    return current


def _run_values(run: dict[str, Any]) -> dict[str, Any]:
    aggregate = run["summary"].get("aggregate", {})

    values = {
        "Run": run["run_id"],
    }

    for label, path in METRICS:
        values[label] = _nested_value(
            aggregate,
            path,
        )

    values["Failure count"] = aggregate.get(
        "failure_count",
        0,
    )

    return values


def _render_charts(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    accuracy_fields = [
        "Recall@k",
        "Groundedness",
        "Citation accuracy",
        "Abstention accuracy",
    ]

    accuracy = pd.DataFrame(rows)[["Run", *accuracy_fields]].fillna(0)

    series = [
        {
            "type": "bar",
            "name": field,
            "encode": {
                "x": "Run",
                "y": field,
            },
        }
        for field in accuracy_fields
    ]

    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {
                "trigger": "axis",
            },
            "dataset": {
                "source": accuracy,
            },
            "xAxis": {
                "type": "category",
            },
            "yAxis": {
                "type": "value",
                "min": 0,
                "max": 1,
            },
            "series": series,
        },
        alt=(
            "Recall, groundedness, citation, and abstention " "scores compared by run"
        ),
    )

    latency = pd.DataFrame(rows)[
        [
            "Run",
            "Latency p50 (ms)",
            "Latency p95 (ms)",
        ]
    ].fillna(0)

    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {
                "trigger": "axis",
            },
            "dataset": {
                "source": latency,
            },
            "xAxis": {
                "type": "category",
            },
            "yAxis": {
                "type": "value",
            },
            "series": [
                {
                    "type": "bar",
                    "name": field,
                    "encode": {
                        "x": "Run",
                        "y": field,
                    },
                }
                for field in (
                    "Latency p50 (ms)",
                    "Latency p95 (ms)",
                )
            ],
        },
        alt="Total latency p50 and p95 compared by run",
    )

    failures = pd.DataFrame(rows)[["Run", "Failure count"]]

    st.echarts_chart(
        {
            "tooltip": {
                "trigger": "axis",
            },
            "dataset": {
                "source": failures,
            },
            "xAxis": {
                "type": "category",
            },
            "yAxis": {
                "type": "value",
            },
            "series": [
                {
                    "type": "bar",
                    "name": "Failure count",
                    "encode": {
                        "x": "Run",
                        "y": "Failure count",
                    },
                }
            ],
        },
        alt="Number of evaluation queries with failures by run",
    )


def render() -> None:
    st.header(
        "Experiment comparison",
        icon=":material/compare_arrows:",
    )

    history = load_run_history()

    if not history:
        st.info("No completed runs found under runs/.")
        return

    run_by_id = {run["run_id"]: run for run in history}

    run_ids = list(run_by_id)

    default_runs = run_ids[: min(3, len(run_ids))]

    selected_ids = st.multiselect(
        "Runs to compare",
        options=run_ids,
        default=default_runs,
        key="compare_run_ids",
    )

    if not selected_ids:
        st.info("Select at least one run.")
        return

    baseline_id = st.selectbox(
        "Baseline run",
        options=selected_ids,
        index=0,
        key="compare_baseline",
    )

    baseline_values = _run_values(run_by_id[baseline_id])

    rows = [_run_values(run_by_id[run_id]) for run_id in selected_ids]

    comparison: list[dict[str, Any]] = []

    for row in rows:
        entry = dict(row)

        for label, _path in METRICS:
            current = row[label]
            baseline = baseline_values[label]

            entry[f"Δ {label}"] = (
                None
                if current is None or baseline is None
                else float(current) - float(baseline)
            )

        entry["Δ Failure count"] = int(row["Failure count"]) - int(
            baseline_values["Failure count"]
        )

        comparison.append(entry)

    st.subheader("Metric comparison")

    st.caption(
        "Deltas are relative to the selected baseline; negative latency "
        "deltas indicate faster runs."
    )

    st.dataframe(
        pd.DataFrame(comparison),
        hide_index=True,
        alt="Run metrics and deltas relative to the selected baseline",
    )

    st.subheader("Metric trends")

    _render_charts(rows)
