from __future__ import annotations

import random
from typing import Any

import pandas as pd
import streamlit as st

from .common import (
    INDEX_DIR,
    PARSED_DIR,
    invalidate_file_cache,
    read_jsonl,
)

BLOCK_TYPES = ("heading", "paragraph", "table", "list")
BLOCKS_FILE = PARSED_DIR / "blocks.jsonl"
CHUNKS_FILE = PARSED_DIR / "chunks.jsonl"


def _doc_options(rows: list[dict[str, Any]]) -> list[str]:
    return ["All documents"] + sorted(
        {str(row.get("doc_id", "")) for row in rows if row.get("doc_id")}
    )


def _parse_table(text: str) -> pd.DataFrame | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if not lines or not all("|" in line for line in lines):
        return None

    records = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]

    width = max(len(row) for row in records)

    if width < 2:
        return None

    records = [row + [""] * (width - len(row)) for row in records]

    headers = [value or f"column_{index + 1}" for index, value in enumerate(records[0])]

    if all(set(value) <= {"-", ":"} for value in records[1][0:1]):
        records.pop(1)

    return pd.DataFrame(
        records[1:],
        columns=headers,
    )


def _render_blocks() -> None:
    try:
        blocks = read_jsonl(
            BLOCKS_FILE,
            "blocks",
        )

    except (OSError, ValueError) as error:
        st.error(f"Could not load parsed blocks: {error}")
        return

    if not blocks:
        st.info("No parsed blocks found. Run ingestion to create blocks.jsonl.")
        return

    doc_ids = _doc_options(blocks)

    filters = st.columns(3)

    doc_id = filters[0].selectbox(
        "Document",
        doc_ids,
        key="block_doc_filter",
    )

    page_num = filters[1].number_input(
        "Page number (0 for all)",
        min_value=0,
        value=0,
        step=1,
        key="block_page_filter",
    )

    block_type = filters[2].selectbox(
        "Block type",
        ["All types", *BLOCK_TYPES],
        key="block_type_filter",
    )

    filtered = [
        row
        for row in blocks
        if (doc_id == "All documents" or row.get("doc_id") == doc_id)
        and (page_num == 0 or int(row.get("page_num", 0)) == page_num)
        and (block_type == "All types" or row.get("block_type") == block_type)
    ]

    st.caption(f"Showing {len(filtered):,} of {len(blocks):,} parsed blocks.")

    st.dataframe(
        pd.DataFrame(filtered),
        hide_index=True,
        height=420,
        alt="Parsed blocks filtered by document, page, and block type",
    )

    tables = [row for row in filtered if row.get("block_type") == "table"]

    if tables:
        st.subheader("Table rendering")

        for index, row in enumerate(tables[:12]):
            label = (
                f"{row.get('source_file')} · p. {row.get('page_num')} · "
                f"{row.get('section_heading') or 'Table'}"
            )

            with st.expander(label):
                parsed = _parse_table(str(row.get("text", "")))

                if parsed is None:
                    st.code(
                        row.get("text", ""),
                        language="text",
                    )

                else:
                    st.dataframe(
                        parsed,
                        hide_index=True,
                        alt=(
                            f"Table extracted from {row.get('source_file')} "
                            f"page {row.get('page_num')}"
                        ),
                    )


def _render_chunks() -> None:
    try:
        chunks = read_jsonl(
            CHUNKS_FILE,
            "chunks",
        )

    except (OSError, ValueError) as error:
        st.error(f"Could not load parsed chunks: {error}")
        return

    if not chunks:
        st.info("No chunks found. Run ingestion to create chunks.jsonl.")
        return

    doc_ids = _doc_options(chunks)

    row1 = st.columns(3)

    doc_id = row1[0].selectbox(
        "Document",
        doc_ids,
        key="chunk_doc_filter",
    )

    keyword = (
        row1[1]
        .text_input(
            "Keyword or chunk ID",
            key="chunk_keyword_filter",
            placeholder="Search chunk ID, section, or text",
        )
        .strip()
        .casefold()
    )

    section = (
        row1[2]
        .text_input(
            "Section path contains",
            key="chunk_section_filter",
        )
        .strip()
        .casefold()
    )

    row2 = st.columns(2)

    page_min = row2[0].number_input(
        "Starting page at least",
        min_value=0,
        value=0,
        step=1,
        key="chunk_page_min",
    )

    page_max = row2[1].number_input(
        "Ending page at most (0 for all)",
        min_value=0,
        value=0,
        step=1,
        key="chunk_page_max",
    )

    filtered = [
        chunk
        for chunk in chunks
        if (doc_id == "All documents" or chunk.get("doc_id") == doc_id)
        and (not section or section in str(chunk.get("section_path", "")).casefold())
        and (
            not keyword
            or keyword
            in " ".join(
                str(chunk.get(field, ""))
                for field in (
                    "chunk_id",
                    "section_path",
                    "text",
                )
            ).casefold()
        )
        and int(chunk.get("page_start", 0)) >= page_min
        and (page_max == 0 or int(chunk.get("page_end", 0)) <= page_max)
    ]

    st.caption(f"Showing {len(filtered):,} of {len(chunks):,} chunks.")

    sample_col, _ = st.columns([1, 3])

    if sample_col.button(
        "Sample 15 random chunks",
        icon=":material/shuffle:",
        key="sample_random_chunks",
    ):
        sampled = random.sample(
            filtered,
            min(15, len(filtered)),
        )

        st.session_state["sampled_chunk_ids"] = [
            str(chunk["chunk_id"]) for chunk in sampled
        ]

    summary_rows = [
        {
            "chunk_id": chunk.get("chunk_id"),
            "doc_id": chunk.get("doc_id"),
            "source_file": chunk.get("source_file"),
            "page_start": chunk.get("page_start"),
            "page_end": chunk.get("page_end"),
            "section_path": chunk.get("section_path"),
        }
        for chunk in filtered
    ]

    st.dataframe(
        pd.DataFrame(summary_rows),
        hide_index=True,
        height=360,
        alt="Chunk metadata filtered by document, section, page, or keyword",
    )

    sampled_ids = st.session_state.get(
        "sampled_chunk_ids",
        [],
    )

    details = (
        [chunk for chunk in filtered if str(chunk.get("chunk_id")) in sampled_ids]
        if sampled_ids
        else filtered
    )

    if details:
        options = [str(chunk["chunk_id"]) for chunk in details]

        selected_id = st.selectbox(
            "Inspect chunk",
            options,
            key="inspect_chunk_id",
        )

        selected = next(chunk for chunk in details if chunk["chunk_id"] == selected_id)

        st.markdown(
            f"**{selected['chunk_id']}** · {selected['source_file']} · "
            f"pages {selected['page_start']}–{selected['page_end']}"
        )

        st.caption(f"Section path: {selected.get('section_path') or '(root)'}")

        st.text(selected.get("text", ""))

    elif filtered:
        st.info(
            "Choose a row from the metadata table or sample chunks to inspect text."
        )

    else:
        st.info("No chunks match the current filters.")


def _render_rebuild_controls() -> None:
    st.subheader("Pipeline actions")

    with st.expander("Re-chunk parsed blocks"):
        st.caption(
            "Re-chunking overwrites data/parsed/chunks.jsonl. "
            "The existing parsed blocks are left unchanged."
        )

        with st.form("rechunk_form"):
            confirmed = st.checkbox(
                "I understand this will replace the current chunks file."
            )

            submitted = st.form_submit_button(
                "Re-chunk blocks",
                icon=":material/build:",
            )

        if submitted:
            if not confirmed:
                st.warning("Confirm the overwrite before re-chunking.")
                return

            try:
                from verifiable_domain_rag.ingest import chunk_blocks_file

                with st.status(
                    "Re-chunking parsed blocks…",
                    expanded=True,
                ) as status:
                    chunks = chunk_blocks_file(
                        BLOCKS_FILE,
                        CHUNKS_FILE,
                    )

                    invalidate_file_cache(
                        "chunks",
                        "index_metadata",
                    )

                    st.session_state.pop(
                        "retriever_resource",
                        None,
                    )

                    status.update(
                        label=f"Wrote {len(chunks):,} chunks.",
                        state="complete",
                    )

            except (
                FileNotFoundError,
                OSError,
                ValueError,
                ImportError,
            ) as error:
                st.error(f"Re-chunking failed: {error}")

    with st.expander("Re-index chunks"):
        st.caption(
            "Re-indexing overwrites data/index. Embedding model weights may be "
            "downloaded the first time."
        )

        with st.form("reindex_form"):
            confirmed = st.checkbox("I understand this will replace the current index.")

            submitted = st.form_submit_button(
                "Build index",
                icon=":material/database:",
            )

        if submitted:
            if not confirmed:
                st.warning("Confirm the overwrite before rebuilding the index.")
                return

            try:
                from verifiable_domain_rag.index import (
                    DEFAULT_EMBEDDING_MODEL,
                    build_index,
                )

                with st.status(
                    "Building lexical and vector indexes…",
                    expanded=True,
                ) as status:
                    manifest = build_index(
                        chunks_file=CHUNKS_FILE,
                        index_dir=INDEX_DIR,
                        embedding_model_name=DEFAULT_EMBEDDING_MODEL,
                    )

                    invalidate_file_cache("index_metadata")

                    st.session_state.pop(
                        "retriever_resource",
                        None,
                    )

                    status.update(
                        label=(f"Indexed {manifest['num_chunks']:,} chunks."),
                        state="complete",
                    )

            except (
                FileNotFoundError,
                OSError,
                ValueError,
                RuntimeError,
                ImportError,
            ) as error:
                st.error(f"Re-indexing failed: {type(error).__name__}: {error}")


def render() -> None:
    st.header(
        "Corpus & chunk inspector",
        icon=":material/library_books:",
    )

    subview = st.segmented_control(
        "Inspector view",
        ["Parsed blocks", "Chunks"],
        default="Parsed blocks",
        key="corpus_subview",
    )

    if subview == "Parsed blocks":
        _render_blocks()
    else:
        _render_chunks()

    _render_rebuild_controls()
