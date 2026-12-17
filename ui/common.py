from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st

if TYPE_CHECKING:
    from verifiable_domain_rag.generate import GroundedGenerator
    from verifiable_domain_rag.retrieve import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PARSED_DIR = DATA_DIR / "parsed"
INDEX_DIR = DATA_DIR / "index"
RUNS_DIR = ROOT / "runs"
DEFAULT_EVAL_FILE = DATA_DIR / "eval_set.jsonl"


def initialize_state() -> None:
    st.session_state.setdefault("file_cache", {})
    st.session_state.setdefault("run_history", {})
    st.session_state.setdefault("last_query_result", None)
    st.session_state.setdefault("active_run_dir", None)


def read_jsonl(
    path: Path,
    cache_key: str,
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []

    stat = path.stat()
    signature = (stat.st_mtime_ns, stat.st_size)

    cache: dict[str, Any] = st.session_state["file_cache"]
    cached = cache.get(cache_key)

    if cached and cached["signature"] == signature:
        return cached["rows"]

    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))

            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}, line {line_num}: {error}") from error

    cache[cache_key] = {
        "signature": signature,
        "rows": rows,
    }

    return rows


def invalidate_file_cache(*cache_keys: str) -> None:
    cache: dict[str, Any] = st.session_state["file_cache"]

    for key in cache_keys:
        cache.pop(key, None)


def index_status() -> tuple[int, bool]:
    metadata_file = INDEX_DIR / "metadata.jsonl"

    required = (
        metadata_file,
        INDEX_DIR / "bm25.pkl",
        INDEX_DIR / "embeddings.npy",
    )

    if not all(path.is_file() for path in required):
        return 0, False

    return (
        len(read_jsonl(metadata_file, "index_metadata")),
        True,
    )


def get_retriever() -> HybridRetriever:
    from verifiable_domain_rag.retrieve import HybridRetriever

    metadata = INDEX_DIR / "metadata.jsonl"
    embeddings = INDEX_DIR / "embeddings.npy"

    if not metadata.is_file() or not embeddings.is_file():
        raise FileNotFoundError(
            f"Index files are missing from {INDEX_DIR}. Build or re-index first."
        )

    signature = (
        metadata.stat().st_mtime_ns,
        embeddings.stat().st_mtime_ns,
    )

    cached = st.session_state.get("retriever_resource")

    if cached and cached["signature"] == signature:
        return cached["retriever"]

    retriever = HybridRetriever(index_dir=INDEX_DIR)

    st.session_state["retriever_resource"] = {
        "signature": signature,
        "retriever": retriever,
    }

    return retriever


def api_key_configured() -> bool:
    if os.getenv("GROQ_API_KEY"):
        return True

    try:
        key = st.secrets.get("GROQ_API_KEY")

    except FileNotFoundError, KeyError:
        return False

    if not key:
        return False

    os.environ["GROQ_API_KEY"] = str(key)

    return True


def get_generator() -> GroundedGenerator:
    from verifiable_domain_rag.generate import (
        DEFAULT_MODEL,
        GroundedGenerator,
    )

    model = os.getenv("GROQ_MODEL", DEFAULT_MODEL)

    cached = st.session_state.get("generator_resource")

    if cached and cached["model"] == model:
        return cached["generator"]

    generator = GroundedGenerator(model=model)

    st.session_state["generator_resource"] = {
        "model": model,
        "generator": generator,
    }

    return generator


def load_run_history(
    *,
    refresh: bool = False,
) -> list[dict[str, Any]]:
    history: dict[str, Any] = st.session_state["run_history"]

    run_dirs = (
        sorted(
            (path for path in RUNS_DIR.glob("*") if path.is_dir()),
            key=lambda path: path.name,
            reverse=True,
        )
        if RUNS_DIR.is_dir()
        else []
    )

    found: list[dict[str, Any]] = []
    live_names = {path.name for path in run_dirs}

    for stale_name in set(history).difference(live_names):
        del history[stale_name]

    for run_dir in run_dirs:
        summary_path = run_dir / "summary.json"
        failures_path = run_dir / "failures.jsonl"

        if not summary_path.is_file():
            continue

        signature = (
            summary_path.stat().st_mtime_ns,
            failures_path.stat().st_mtime_ns if failures_path.exists() else None,
        )

        cached = history.get(run_dir.name)

        if refresh or cached is None or cached["signature"] != signature:
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))

                failures = (
                    read_jsonl(
                        failures_path,
                        f"failures:{run_dir.name}",
                    )
                    if failures_path.exists()
                    else []
                )

            except (
                OSError,
                json.JSONDecodeError,
                ValueError,
            ) as error:
                history.pop(run_dir.name, None)
                st.warning(f"Could not load run {run_dir.name}: {error}")
                continue

            history[run_dir.name] = {
                "signature": signature,
                "summary": summary,
                "failures": failures,
                "summary_path": summary_path,
                "failures_path": failures_path,
            }

        found.append(
            {
                "run_id": run_dir.name,
                **history[run_dir.name],
            }
        )

    return found


def show_system_status() -> None:
    blocks_path = PARSED_DIR / "blocks.jsonl"
    chunks_path = PARSED_DIR / "chunks.jsonl"
    eval_path = DEFAULT_EVAL_FILE

    with st.sidebar:
        st.title(
            "System status",
            icon=":material/monitor_heart:",
        )

        for label, path, key in (
            ("Parsed blocks", blocks_path, "blocks"),
            ("Parsed chunks", chunks_path, "chunks"),
            ("Evaluation questions", eval_path, "eval_set"),
        ):
            try:
                rows = read_jsonl(path, key)

                st.metric(
                    label,
                    len(rows),
                    border=True,
                )

            except (OSError, ValueError) as error:
                st.metric(
                    label,
                    "Unavailable",
                    border=True,
                )
                st.caption(str(error))

        chunk_count, is_indexed = index_status()

        st.metric(
            "Indexed chunks",
            chunk_count,
            border=True,
        )

        st.badge(
            "Index ready" if is_indexed else "Index missing",
            icon=":material/check_circle:" if is_indexed else ":material/warning:",
            color="green" if is_indexed else "orange",
        )

        key_ready = api_key_configured()

        st.badge(
            "Generation configured" if key_ready else "API key missing",
            icon=":material/check_circle:" if key_ready else ":material/key_off:",
            color="green" if key_ready else "orange",
        )

        st.caption("Strict grounding and abstention: enabled")

        st.caption("Set GROQ_API_KEY in the environment or Streamlit secrets.")


def sidebar_controls() -> dict[str, Any]:
    with st.sidebar:
        st.subheader("Retrieval controls")

        search_mode = st.segmented_control(
            "Search mode",
            ["Hybrid", "BM25 only", "Vector only"],
            default="Hybrid",
            key="search_mode",
            help=(
                "Hybrid combines BM25 and vector rankings "
                "with reciprocal-rank fusion."
            ),
        )

        top_n = st.slider(
            "Top-N candidate depth",
            min_value=5,
            max_value=100,
            value=20,
            step=1,
            key="top_n",
        )

        rrf_k = st.number_input(
            "RRF k",
            min_value=1,
            max_value=200,
            value=60,
            step=1,
            key="rrf_k",
            disabled=search_mode != "Hybrid",
        )

        use_reranker = st.toggle(
            "Use cross-encoder reranker",
            value=False,
            key="use_reranker",
        )

        top_k = st.slider(
            "Top-k chunks sent to generator",
            min_value=1,
            max_value=top_n,
            value=min(5, top_n),
            key="top_k",
        )

    return {
        "search_mode": {
            "Hybrid": "hybrid",
            "BM25 only": "bm25",
            "Vector only": "vector",
        }.get(search_mode or "Hybrid", "hybrid"),
        "top_n": int(top_n),
        "rrf_k": int(rrf_k),
        "use_reranker": bool(use_reranker),
        "top_k": int(top_k),
    }
