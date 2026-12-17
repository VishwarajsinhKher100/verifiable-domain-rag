from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from groq import GroqError

from verifiable_domain_rag.eval import load_eval_set, run_evaluation

from .common import (
    DATA_DIR,
    DEFAULT_EVAL_FILE,
    RUNS_DIR,
    api_key_configured,
    load_run_history,
)

FAILURE_TYPES = (
    "retrieval_miss",
    "rank_demotion",
    "ungrounded_claim",
    "citation_mismatch",
    "false_abstain",
    "latency_exceeded",
)


def _format_rate(value: Any) -> str:
    return "—" if value is None else f"{float(value):.1%}"


def _format_latency(value: Any) -> str:
    return "—" if value is None else f"{float(value):,.0f} ms"


def _show_summary(summary: dict[str, Any]) -> None:
    aggregate = summary.get("aggregate", {})
    configuration = summary.get("configuration", {})

    st.subheader(f"Run {summary.get('run_id', 'unknown')}")

    st.caption(
        f"{aggregate.get('query_count', 0)} queries · "
        f"k={configuration.get('k', '?')} · "
        f"mode={configuration.get('search_mode', 'hybrid')} · "
        f"reranker={'on' if configuration.get('use_reranker') else 'off'}"
    )

    cols = st.columns(4)

    metrics = (
        (
            "Recall@k",
            _format_rate(aggregate.get("recall_at_k")),
        ),
        (
            "Groundedness",
            _format_rate(aggregate.get("groundedness_faithfulness")),
        ),
        (
            "Citation accuracy",
            _format_rate(aggregate.get("citation_accuracy")),
        ),
        (
            "Abstention accuracy",
            _format_rate(aggregate.get("abstention_accuracy")),
        ),
    )

    for col, (label, value) in zip(cols, metrics):
        col.metric(
            label,
            value,
            border=True,
        )

    latency = aggregate.get("latency_ms", {})

    latency_cols = st.columns(2)

    latency_cols[0].metric(
        "Total latency · p50",
        _format_latency(latency.get("total_p50")),
        border=True,
    )

    latency_cols[1].metric(
        "Total latency · p95",
        _format_latency(latency.get("total_p95")),
        border=True,
    )

    category_rows = [
        {
            "category": category,
            **values,
        }
        for category, values in summary.get(
            "by_category",
            {},
        ).items()
    ]

    if category_rows:
        st.subheader("Category breakdown")

        st.dataframe(
            pd.DataFrame(category_rows),
            hide_index=True,
            alt="Evaluation metrics grouped by question category",
        )


def _write_failures(
    path: Path,
    failures: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)

            for failure in failures:
                handle.write(json.dumps(failure, ensure_ascii=False) + "\n")

        os.replace(
            temporary_path,
            path,
        )

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _render_failures(
    run: dict[str, Any],
    failures: list[dict[str, Any]],
) -> None:
    st.subheader("Failure log")

    available_types = sorted(
        {
            failure_type
            for failure in failures
            for failure_type in failure.get(
                "failure_types",
                [failure.get("failure_type", "unknown")],
            )
        }
    )

    selected_types = st.multiselect(
        "Filter by failure type",
        options=available_types or list(FAILURE_TYPES),
        default=available_types,
        key=f"failure_types_{run['run_id']}",
    )

    filtered = [
        failure
        for failure in failures
        if set(
            failure.get(
                "failure_types",
                [failure.get("failure_type", "unknown")],
            )
        ).intersection(selected_types)
    ]

    table_rows = [
        {
            "query_id": failure.get("query_id"),
            "failure_type": ", ".join(
                failure.get(
                    "failure_types",
                    [failure.get("failure_type", "unknown")],
                )
            ),
            "question": failure.get("question", ""),
            "root_cause": failure.get("root_cause", ""),
        }
        for failure in filtered
    ]

    st.dataframe(
        pd.DataFrame(table_rows),
        hide_index=True,
        alt="Filterable evaluation failures with query, type, and root cause",
    )

    if not filtered:
        st.info("No failures match the selected type filters.")
        return

    labels = {
        (f"{failure.get('query_id')} · " f"{failure.get('question', '')[:90]}"): index
        for index, failure in enumerate(filtered)
    }

    selected_label = st.selectbox(
        "Inspect failure",
        list(labels),
        key=f"selected_failure_{run['run_id']}",
    )

    failure = filtered[labels[selected_label]]
    diagnostics = failure.get("diagnostics", {})

    st.markdown(f"**Question:** {failure.get('question', '')}")

    detail_cols = st.columns(2)

    detail_cols[0].markdown(
        "**Expected answer**\n\n"
        + str(
            diagnostics.get(
                "expected_answer",
                "(not recorded)",
            )
        )
    )

    detail_cols[1].markdown(
        "**Generated answer**\n\n"
        + str(
            diagnostics.get(
                "answer",
                "(not recorded)",
            )
        )
    )

    st.json(
        {
            "supporting_doc": diagnostics.get(
                "supporting_doc",
                [],
            ),
            "supporting_page": diagnostics.get(
                "supporting_page",
                [],
            ),
            "gold_chunk_ids": diagnostics.get(
                "gold_chunk_ids",
                [],
            ),
            "retrieval": diagnostics.get(
                "retrieval",
                {},
            ),
            "latency_ms": diagnostics.get(
                "latency_ms",
                {},
            ),
        },
        expanded=False,
    )

    note_key = f"root_cause_{run['run_id']}_{failure.get('query_id')}"

    if note_key not in st.session_state:
        st.session_state[note_key] = failure.get(
            "root_cause",
            "",
        )

    note = st.text_area(
        "Root-cause note",
        key=note_key,
        height=100,
    )

    if st.button(
        "Save root-cause note",
        key=(f"save_root_cause_{run['run_id']}_" f"{failure.get('query_id')}"),
        icon=":material/save:",
    ):
        try:
            if "root_cause_original" not in failure:
                failure["root_cause_original"] = failure.get(
                    "root_cause",
                    "",
                )

            failure["root_cause"] = note

            _write_failures(
                run["failures_path"],
                run["failures"],
            )

        except OSError as error:
            st.error(f"Could not update failure log: {error}")

        else:
            st.success("Root-cause note saved to failures.jsonl.")


def _render_downloads(
    run: dict[str, Any] | None,
) -> None:
    st.subheader("Downloads")

    columns = st.columns(3)

    if run:
        columns[0].download_button(
            "Download summary.json",
            data=json.dumps(
                run["summary"],
                indent=2,
                ensure_ascii=False,
            ),
            file_name=f"{run['run_id']}-summary.json",
            mime="application/json",
            icon=":material/download:",
        )

        failure_text = "\n".join(
            json.dumps(row, ensure_ascii=False) for row in run["failures"]
        )

        if failure_text:
            failure_text += "\n"

        columns[1].download_button(
            "Download failures.jsonl",
            data=failure_text,
            file_name=f"{run['run_id']}-failures.jsonl",
            mime="application/x-ndjson",
            icon=":material/download:",
        )

    else:
        columns[0].download_button(
            "Download summary.json",
            data="{}",
            file_name="summary.json",
            mime="application/json",
            disabled=True,
        )

        columns[1].download_button(
            "Download failures.jsonl",
            data="",
            file_name="failures.jsonl",
            mime="application/x-ndjson",
            disabled=True,
        )

    try:
        eval_text = DEFAULT_EVAL_FILE.read_text(encoding="utf-8")

    except OSError as error:
        columns[2].caption(f"Eval set unavailable: {error}")

    else:
        columns[2].download_button(
            "Download eval_set.jsonl",
            data=eval_text,
            file_name="eval_set.jsonl",
            mime="application/x-ndjson",
            icon=":material/download:",
        )


def render(settings: dict[str, Any]) -> None:
    st.header(
        "Eval runner & failure logs",
        icon=":material/fact_check:",
    )

    eval_files = sorted(DATA_DIR.glob("eval*.jsonl"))

    if not eval_files:
        st.error(f"No evaluation JSONL files found in {DATA_DIR}.")
        return

    file_options = [str(path.relative_to(DATA_DIR)) for path in eval_files]

    default_file = (
        str(DEFAULT_EVAL_FILE.relative_to(DATA_DIR))
        if DEFAULT_EVAL_FILE in eval_files
        else file_options[0]
    )

    selected_file = st.selectbox(
        "Evaluation set",
        file_options,
        index=file_options.index(default_file),
        key="eval_file_selection",
    )

    eval_path = DATA_DIR / selected_file

    try:
        rows = load_eval_set(eval_path)

    except (OSError, ValueError) as error:
        st.error(f"Could not load evaluation set: {error}")
        return

    categories = sorted({str(row["category"]) for row in rows})

    category_filter = st.selectbox(
        "Question category",
        ["All categories", *categories],
        key="eval_category_filter",
    )

    with st.expander(
        "Evaluation thresholds",
        expanded=False,
    ):
        groundedness_threshold = st.slider(
            "Minimum groundedness score",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05,
        )

        latency_threshold = st.number_input(
            "Latency failure threshold (ms)",
            min_value=1_000,
            max_value=300_000,
            value=10_000,
            step=1_000,
        )

    if st.button(
        "Run evaluation",
        type="primary",
        icon=":material/play_arrow:",
        key="start_evaluation",
    ):
        if not api_key_configured():
            st.error(
                "Evaluation requires GROQ_API_KEY. Configure it in the environment "
                "or Streamlit secrets, then retry."
            )

        else:
            progress = st.progress(
                0.0,
                text="Preparing evaluation…",
            )

            try:
                run_status = st.status(
                    "Running evaluation…",
                    expanded=True,
                )

                def report_progress(
                    current: int,
                    total: int,
                    row: dict[str, Any],
                ) -> None:
                    progress.progress(
                        current / total,
                        text=(f"Evaluated {current} of {total}: " f"{row['query_id']}"),
                    )

                    run_status.write(f"{current}/{total} · {row['query_id']}")

                with run_status:
                    run_dir = run_evaluation(
                        eval_file=eval_path,
                        index_dir=DATA_DIR / "index",
                        runs_dir=RUNS_DIR,
                        k=settings["top_k"],
                        candidate_k=settings["top_n"],
                        groundedness_threshold=groundedness_threshold,
                        latency_threshold_ms=float(latency_threshold),
                        search_mode=settings["search_mode"],
                        rrf_k=settings["rrf_k"],
                        use_reranker=settings["use_reranker"],
                        category_filter=(
                            None
                            if category_filter == "All categories"
                            else category_filter
                        ),
                        progress_callback=report_progress,
                    )

                    run_status.update(
                        label=f"Evaluation complete: {run_dir.name}",
                        state="complete",
                    )

                st.session_state["active_run_dir"] = str(run_dir)

                st.session_state["run_history"].pop(
                    run_dir.name,
                    None,
                )

            except (
                FileNotFoundError,
                OSError,
                ValueError,
                RuntimeError,
                ImportError,
                GroqError,
            ) as error:
                st.error(f"Evaluation failed: {type(error).__name__}: {error}")

    history = load_run_history()

    run_ids = [run["run_id"] for run in history]

    active = st.session_state.get("active_run_dir")

    active_id = Path(active).name if active else None

    selected_run_id = st.selectbox(
        "Run to inspect",
        options=run_ids,
        index=(
            run_ids.index(active_id)
            if active_id in run_ids
            else (0 if run_ids else None)
        ),
        key="inspect_run",
        disabled=not run_ids,
    )

    selected_run = next(
        (run for run in history if run["run_id"] == selected_run_id),
        None,
    )

    if selected_run:
        st.session_state["active_run_dir"] = str(RUNS_DIR / selected_run["run_id"])

        _show_summary(selected_run["summary"])

        _render_failures(
            selected_run,
            selected_run["failures"],
        )

    else:
        st.info("Run an evaluation or select a past run to view its metrics.")

    _render_downloads(selected_run)
