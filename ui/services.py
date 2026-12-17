from __future__ import annotations

import time
from typing import Any

from verifiable_domain_rag.generate import GenerationOutput
from verifiable_domain_rag.privacy import sanitize_chunk_for_llm
from verifiable_domain_rag.retrieve import HybridRetriever


def retrieve_chunks(
    retriever: HybridRetriever,
    query: str,
    *,
    search_mode: str,
    top_n: int,
    rrf_k: int,
    use_reranker: bool,
    top_k: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    started = time.perf_counter()

    candidates = retriever.retrieve(
        query,
        top_n=top_n,
        rrf_k=rrf_k,
        top_m=top_n,
        top_k=top_n,
        use_reranker=False,
        search_mode=search_mode,
    )

    retrieval_ms = (time.perf_counter() - started) * 1000

    rerank_ms = 0.0

    if use_reranker and candidates:
        candidate_scores = [
            (
                int(chunk["idx"]),
                float(
                    chunk.get(
                        "score",
                        chunk.get("rrf_score", 0.0),
                    )
                ),
            )
            for chunk in candidates
        ]

        rerank_started = time.perf_counter()

        hits = retriever.rerank(
            query,
            candidate_scores,
            top_k=top_k,
        )

        rerank_ms = (time.perf_counter() - rerank_started) * 1000

        for hit in hits:
            hit["score"] = hit.get(
                "rerank_score",
                hit.get("rrf_score", 0.0),
            )

    else:
        hits = candidates[:top_k]

    return hits, {
        "retrieval_ms": retrieval_ms,
        "rerank_ms": rerank_ms,
    }


def run_grounded_query(
    retriever: HybridRetriever,
    generator: Any,
    query: str,
    *,
    search_mode: str,
    top_n: int,
    rrf_k: int,
    use_reranker: bool,
    top_k: int,
) -> dict[str, Any]:
    hits, latency = retrieve_chunks(
        retriever,
        query,
        search_mode=search_mode,
        top_n=top_n,
        rrf_k=rrf_k,
        use_reranker=use_reranker,
        top_k=top_k,
    )

    safe_chunks: list[dict[str, Any]] = []
    redaction_count = 0

    for chunk in hits:
        safe_chunk, count = sanitize_chunk_for_llm(chunk)

        safe_chunks.append(safe_chunk)
        redaction_count += count

    generation_started = time.perf_counter()

    output: GenerationOutput = generator.generate(
        query,
        safe_chunks,
    )

    latency["generation_ms"] = (time.perf_counter() - generation_started) * 1000

    latency["total_ms"] = sum(
        latency[key]
        for key in (
            "retrieval_ms",
            "rerank_ms",
            "generation_ms",
        )
    )

    return {
        "output": output,
        "retrieved_chunks": hits,
        "latency_ms": latency,
        "redacted_identifiers": redaction_count,
    }
