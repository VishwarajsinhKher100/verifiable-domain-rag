from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from groq import GroqError

from .common import (
    DEFAULT_EVAL_FILE,
    PARSED_DIR,
    api_key_configured,
    get_generator,
    get_retriever,
    invalidate_file_cache,
    read_jsonl,
)
from .services import run_grounded_query

CATEGORIES = (
    "factual_single_hop",
    "table_numeric_identifier",
    "multi_hop_synthesis",
    "unanswerable_edge_case",
)


def _show_chunk(chunk: dict[str, Any], rank: int, cited_ids: set[str]) -> None:
    chunk_id = str(chunk.get("chunk_id", "unknown"))
    title = f"#{rank} · {chunk_id}"

    if chunk_id in cited_ids:
        title += " · cited"

    score = chunk.get(
        "score",
        chunk.get("rrf_score", chunk.get("search_score")),
    )

    if score is not None:
        title += f" · score {float(score):.4f}"

    with st.expander(title):
        st.caption(
            f"doc_id={chunk.get('doc_id', '')} · "
            f"{chunk.get('source_file', '')} · "
            f"pages {chunk.get('page_start', '?')}–{chunk.get('page_end', '?')}"
        )
        st.caption(f"Section: {chunk.get('section_path') or '(root)'}")
        st.text(chunk.get("text", ""))


def _support_defaults(
    result: dict[str, Any],
) -> tuple[str, str, str]:
    output = result["output"]

    cited_ids = {
        str(citation["chunk_id"]) for citation in output.verification.citations_found
    }

    chunks = result["retrieved_chunks"]
    by_id = {str(chunk.get("chunk_id")): chunk for chunk in chunks}

    documents: list[str] = []
    pages: list[str] = []

    for chunk_id in sorted(cited_ids):
        chunk = by_id.get(chunk_id)

        if not chunk:
            continue

        source = str(chunk.get("source_file", ""))

        if source and source not in documents:
            documents.append(source)

        if source and chunk.get("page_start") is not None:
            page_ref = f"{source}:{chunk['page_start']}"

            if page_ref not in pages:
                pages.append(page_ref)

    return (
        ", ".join(sorted(cited_ids)),
        ", ".join(documents),
        ", ".join(pages),
    )


def _parse_page_refs(value: str) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []

    for token in value.split(","):
        token = token.strip()

        if not token:
            continue

        source, separator, page_text = token.rpartition(":")

        if not separator or not source.strip():
            raise ValueError("Page references must use source_file:page format.")

        pages.append(
            {
                "source_file": source.strip(),
                "page_num": int(page_text.strip()),
            }
        )

    return pages


def _append_eval_row(row: dict[str, Any]) -> None:
    DEFAULT_EVAL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with DEFAULT_EVAL_FILE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    invalidate_file_cache("eval_set")


def _render_save_form(
    result: dict[str, Any],
    query: str,
) -> None:
    default_ids, default_docs, default_pages = _support_defaults(result)
    output = result["output"]

    with st.expander("Save this query to the evaluation set"):
        with st.form("save_query_to_eval"):
            expected_answer = st.text_area(
                "Expected answer",
                value=output.answer,
                help="Review and correct this reference answer before saving.",
            )

            category = st.selectbox(
                "Category",
                CATEGORIES,
            )

            answerable = st.checkbox(
                "Answerable from the corpus",
                value=True,
            )

            gold_ids = st.text_input(
                "Gold chunk IDs",
                value=default_ids,
                help="Comma-separated chunk IDs. Review the suggested cited chunks.",
            )

            supporting_docs = st.text_input(
                "Supporting documents",
                value=default_docs,
                help="Comma-separated source filenames.",
            )

            supporting_pages = st.text_input(
                "Supporting pages",
                value=default_pages,
                help="Comma-separated references in source_file:page format.",
            )

            submitted = st.form_submit_button(
                "Append to eval_set.jsonl",
                icon=":material/save:",
                type="primary",
            )

        if not submitted:
            return

        try:
            pages = _parse_page_refs(supporting_pages) if answerable else []

            ids = [part.strip() for part in gold_ids.split(",") if part.strip()]

            docs = [part.strip() for part in supporting_docs.split(",") if part.strip()]

            if answerable and not expected_answer.strip():
                raise ValueError("An answerable query needs an expected answer.")

            if answerable:
                if not ids:
                    raise ValueError("An answerable query needs gold chunk IDs.")

                chunks = read_jsonl(
                    PARSED_DIR / "chunks.jsonl",
                    "chunks",
                )

                chunks_by_id = {str(chunk.get("chunk_id")): chunk for chunk in chunks}

                unknown_ids = [
                    chunk_id for chunk_id in ids if chunk_id not in chunks_by_id
                ]

                if unknown_ids:
                    raise ValueError(
                        "Unknown gold chunk IDs: " + ", ".join(unknown_ids)
                    )

                for chunk_id in ids:
                    chunk = chunks_by_id[chunk_id]
                    source_file = str(chunk["source_file"])

                    if source_file not in docs:
                        docs.append(source_file)

                    page_start = int(chunk["page_start"])
                    page_end = int(chunk["page_end"])

                    if not any(
                        ref["source_file"] == source_file
                        and page_start <= ref["page_num"] <= page_end
                        for ref in pages
                    ):
                        pages.append(
                            {
                                "source_file": source_file,
                                "page_num": page_start,
                            }
                        )

            row = {
                "query_id": (
                    f"UI-{datetime.now(timezone.utc):%Y%m%d%H%M%S}-"
                    f"{uuid.uuid4().hex[:8]}"
                ),
                "question": query,
                "category": category,
                "answerable": answerable,
                "expected_answer": expected_answer.strip(),
                "supporting_doc": docs if answerable else [],
                "supporting_page": pages,
                "gold_chunk_ids": ids if answerable else [],
            }

            _append_eval_row(row)

        except (OSError, ValueError) as error:
            st.error(f"Could not save evaluation query: {error}")

        else:
            st.success("Evaluation query appended.")


def render(settings: dict[str, Any]) -> None:
    st.header(
        "Ask & inspect",
        icon=":material/search:",
    )

    examples = read_jsonl(
        DEFAULT_EVAL_FILE,
        "eval_set",
    )

    placeholder = "Choose an example"

    choices = [placeholder] + [
        f"{row['query_id']} - {row['question']}" for row in examples
    ]

    selected = st.selectbox(
        "Example questions",
        choices,
        key="example_query",
    )

    if (
        selected != placeholder
        and st.session_state.get("example_query_applied") != selected
    ):
        chosen_id = selected.split(" - ", maxsplit=1)[0]

        chosen = next(row for row in examples if row["query_id"] == chosen_id)

        st.session_state["ask_query"] = chosen["question"]
        st.session_state["example_query_applied"] = selected
        st.session_state["example_category"] = chosen["category"]

    with st.form("ask_query_form", border=False):
        query = st.text_area(
            "Question",
            key="ask_query",
            height=100,
            placeholder="Ask a question grounded in the indexed documents.",
        )

        submitted = st.form_submit_button(
            "Run query",
            icon=":material/play_arrow:",
            type="primary",
        )

    if submitted:
        if not query.strip():
            st.warning("Enter a question before running retrieval.")

        elif not api_key_configured():
            st.error(
                "Generation is unavailable. Configure GROQ_API_KEY in the "
                "environment or Streamlit secrets, then rerun the query."
            )

        else:
            try:
                with st.spinner("Retrieving evidence and generating a cited answer…"):
                    result = run_grounded_query(
                        get_retriever(),
                        get_generator(),
                        query.strip(),
                        search_mode=settings["search_mode"],
                        top_n=settings["top_n"],
                        rrf_k=settings["rrf_k"],
                        use_reranker=settings["use_reranker"],
                        top_k=settings["top_k"],
                    )

                st.session_state["last_query_result"] = {
                    "query": query.strip(),
                    **result,
                }

            except (
                FileNotFoundError,
                OSError,
                ValueError,
                RuntimeError,
                ImportError,
                GroqError,
            ) as error:
                st.error(
                    f"Query could not be completed: " f"{type(error).__name__}: {error}"
                )

    saved = st.session_state.get("last_query_result")

    if not saved:
        st.info("Run a query to inspect retrieved evidence and citation checks.")
        return

    output = saved["output"]
    verification = output.verification

    if verification.abstained:
        st.warning(
            output.answer,
            title="Abstained (insufficient evidence)",
            icon=":material/do_not_disturb_on:",
        )
    else:
        st.subheader("Generated answer")
        st.markdown(output.answer)

    latency = saved["latency_ms"]

    cols = st.columns(4)

    for col, label, key in zip(
        cols,
        ("Retrieval", "Rerank", "Generation", "Total"),
        ("retrieval_ms", "rerank_ms", "generation_ms", "total_ms"),
    ):
        col.metric(
            f"{label} latency",
            f"{latency[key]:,.1f} ms",
            border=True,
        )

    st.caption(
        "Redacted sensitive identifiers before LLM calls: "
        f"{saved['redacted_identifiers']}"
    )

    audit_cols = st.columns(3)

    audit_cols[0].metric(
        "Verified citations",
        len(verification.citations_found),
        border=True,
    )

    audit_cols[1].metric(
        "Unverified or mismatched",
        len(verification.issues),
        border=True,
    )

    audit_cols[2].badge(
        "Citation audit passed" if verification.is_valid else "Citation audit failed",
        icon=(
            ":material/check_circle:" if verification.is_valid else ":material/warning:"
        ),
        color="green" if verification.is_valid else "orange",
    )

    if verification.issues:
        st.dataframe(
            [
                {
                    "citation": issue.raw_tag or "(missing)",
                    "issue": issue.reason,
                }
                for issue in verification.issues
            ],
            hide_index=True,
            alt="Citation audit issues",
        )

    cited_ids = {str(citation["chunk_id"]) for citation in verification.citations_found}

    retrieved = saved["retrieved_chunks"]

    st.subheader("Evidence and retrieved chunks")

    if not retrieved:
        st.info("No chunks were retrieved for this question.")
    else:
        for rank, chunk in enumerate(retrieved, start=1):
            _show_chunk(
                chunk,
                rank,
                cited_ids,
            )

    _render_save_form(
        saved,
        saved["query"],
    )
