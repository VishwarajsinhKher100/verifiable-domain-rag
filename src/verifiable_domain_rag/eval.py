from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from langchain.messages import HumanMessage, SystemMessage

from .generate import GroundedGenerator, _extract_text_content
from .privacy import sanitize_chunk_for_llm
from .retrieve import HybridRetriever

DEFAULT_K = 5
DEFAULT_CANDIDATE_K = 20
DEFAULT_GROUNDEDNESS_THRESHOLD = 0.7
DEFAULT_LATENCY_THRESHOLD_MS = 10_000.0

_CITATION_LIKE_RE = re.compile(
    r"\[[^\[\]]*(?:_c\d+|p(?:age)?\.?)[^\[\]]*\]", re.IGNORECASE
)

_ABSTENTION_MARKERS = (
    "corpus does not provide enough evidence",
    "not enough evidence",
    "insufficient evidence",
    "cannot be determined from the provided",
    "not mentioned in the provided",
    "do not contain enough information",
)


def load_eval_set(path: str | Path) -> list[dict[str, Any]]:
    eval_path = Path(path)

    if not eval_path.is_file():
        raise FileNotFoundError(eval_path)

    rows: list[dict[str, Any]] = []

    with eval_path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {eval_path} at line {line_num}: {error}"
                ) from error

            required = {
                "query_id",
                "question",
                "category",
                "answerable",
                "expected_answer",
                "supporting_doc",
                "supporting_page",
                "gold_chunk_ids",
            }

            missing = required.difference(row)

            if missing:
                raise ValueError(
                    f"Missing fields in {eval_path} line {line_num}: "
                    f"{', '.join(sorted(missing))}"
                )

            rows.append(row)

    if not rows:
        raise ValueError(f"No evaluation queries found in {eval_path}")

    return rows


def _chunk_supports_query(
    chunk: dict[str, Any],
    row: dict[str, Any],
) -> bool:
    if chunk.get("chunk_id") in row["gold_chunk_ids"]:
        return True

    source_file = chunk.get("source_file")
    page_start = int(chunk.get("page_start", 0))
    page_end = int(chunk.get("page_end", page_start))

    for support in row["supporting_page"]:
        if (
            support.get("source_file") == source_file
            and page_start <= int(support["page_num"]) <= page_end
        ):
            return True

    return False


def _looks_like_abstention(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def _redact_sensitive_identifiers(
    chunk: dict[str, Any],
) -> tuple[dict[str, Any], int]:
    return sanitize_chunk_for_llm(chunk)


def score_groundedness(
    answer: str,
    chunks: list[dict[str, Any]],
    judge_llm: Any,
) -> dict[str, Any]:
    if _looks_like_abstention(answer):
        return {"score": 1.0, "claims": []}

    context = [
        {
            "chunk_id": chunk.get("chunk_id"),
            "source_file": chunk.get("source_file"),
            "page_start": chunk.get("page_start"),
            "page_end": chunk.get("page_end"),
            "text": chunk.get("text", ""),
        }
        for chunk in chunks
    ]

    messages = [
        SystemMessage(
            content=(
                "You are a strict factuality evaluator. Assess only whether each "
                "factual claim in the answer is explicitly supported by the supplied "
                "retrieved context. Do not use outside knowledge. Ignore citation "
                "formatting. Return only valid JSON with this shape: "
                '{"claims":[{"claim":"...", "supported":true, "reason":"..."}]}. '
                "Include every distinct factual claim; use an empty claims list if "
                "there are none."
            )
        ),
        HumanMessage(
            content=(
                f"Retrieved context:\n{json.dumps(context, ensure_ascii=False)}\n\n"
                f"Answer to assess:\n{answer}"
            )
        ),
    ]

    raw_result = _extract_text_content(judge_llm.invoke(messages).content).strip()

    if raw_result.startswith("```"):
        raw_result = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw_result,
        ).strip()

    try:
        result = json.loads(raw_result)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Groundedness judge returned invalid JSON: {raw_result}"
        ) from error

    claims = result.get("claims")

    if not isinstance(claims, list):
        raise ValueError("Groundedness judge response must include a claims array")

    if any(
        not isinstance(claim, dict) or not isinstance(claim.get("supported"), bool)
        for claim in claims
    ):
        raise ValueError(
            "Each groundedness claim must have a boolean 'supported' field"
        )

    score = sum(claim["supported"] for claim in claims) / len(claims) if claims else 1.0

    return {"score": score, "claims": claims}


def _citation_metrics(
    answer: str,
    verified_citations: list[dict[str, Any]],
    row: dict[str, Any],
) -> dict[str, Any]:
    citation_count = len(_CITATION_LIKE_RE.findall(answer))

    relevant_count = sum(
        _chunk_supports_query(citation, row) for citation in verified_citations
    )

    return {
        "citation_count": citation_count,
        "valid_relevant_count": relevant_count,
        "citation_accuracy": (
            relevant_count / citation_count if citation_count else None
        ),
    }


def evaluate_query(
    row: dict[str, Any],
    retriever: Any,
    generator: Any,
    judge_llm: Any,
    *,
    k: int = DEFAULT_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    groundedness_threshold: float = DEFAULT_GROUNDEDNESS_THRESHOLD,
    latency_threshold_ms: float = DEFAULT_LATENCY_THRESHOLD_MS,
    search_mode: str = "hybrid",
    rrf_k: int = 60,
    use_reranker: bool = False,
) -> dict[str, Any]:

    if k < 1 or candidate_k < k:
        raise ValueError("Require candidate_k >= k >= 1")

    retrieval_started = time.perf_counter()

    candidates = retriever.retrieve(
        row["question"],
        top_n=max(candidate_k, 20),
        rrf_k=rrf_k,
        top_m=candidate_k,
        top_k=candidate_k,
        search_mode=search_mode,
    )

    if use_reranker and candidates:
        candidate_scores = [
            (
                int(chunk["idx"]),
                float(chunk.get("score", chunk.get("rrf_score", 0.0))),
            )
            for chunk in candidates
        ]

        candidates = retriever.rerank(
            row["question"],
            candidate_scores,
            top_k=candidate_k,
        )

    retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

    retrieved = candidates[:k]

    llm_chunks: list[dict[str, Any]] = []
    redaction_count = 0

    for chunk in retrieved:
        sanitized, count = _redact_sensitive_identifiers(chunk)
        llm_chunks.append(sanitized)
        redaction_count += count

    generation_started = time.perf_counter()

    generated = generator.generate(
        row["question"],
        llm_chunks,
    )

    generation_ms = (time.perf_counter() - generation_started) * 1000

    grounding_started = time.perf_counter()

    groundedness = score_groundedness(
        generated.answer,
        llm_chunks,
        judge_llm,
    )

    groundedness_ms = (time.perf_counter() - grounding_started) * 1000

    relevant_top_k = [chunk for chunk in retrieved if _chunk_supports_query(chunk, row)]

    relevant_candidates = [
        chunk for chunk in candidates if _chunk_supports_query(chunk, row)
    ]

    citations = _citation_metrics(
        generated.answer,
        generated.verification.citations_found,
        row,
    )

    abstained = generated.verification.abstained

    abstention_correct = abstained if not row["answerable"] else not abstained

    total_ms = retrieval_ms + generation_ms

    failures: list[dict[str, str]] = []

    if row["answerable"] and not relevant_top_k:
        if relevant_candidates:
            failures.append(
                {
                    "failure_type": "rank_demotion",
                    "root_cause": (
                        f"Relevant chunk ranked below top-{k}; best rank was "
                        f"{candidates.index(relevant_candidates[0]) + 1}."
                    ),
                }
            )
        else:
            failures.append(
                {
                    "failure_type": "retrieval_miss",
                    "root_cause": (
                        f"No supporting chunk found among the top-{candidate_k} "
                        "retrieval candidates."
                    ),
                }
            )

    if groundedness["score"] < groundedness_threshold:
        unsupported = [
            claim.get("claim", "")
            for claim in groundedness["claims"]
            if not claim["supported"]
        ]

        failures.append(
            {
                "failure_type": "ungrounded_claim",
                "root_cause": (
                    "One or more generated claims were not supported by retrieved "
                    f"context: {'; '.join(unsupported)}"
                ),
            }
        )

    if generated.verification.issues or (
        citations["citation_count"]
        and citations["valid_relevant_count"] != citations["citation_count"]
    ):
        failures.append(
            {
                "failure_type": "citation_mismatch",
                "root_cause": (
                    f"{citations['valid_relevant_count']} of "
                    f"{citations['citation_count']} inline citations were valid "
                    "and relevant to the expected source/page; verification issues: "
                    f"{len(generated.verification.issues)}."
                ),
            }
        )

    if not abstention_correct:
        failures.append(
            {
                "failure_type": "false_abstain",
                "root_cause": (
                    "Answerable query was abstained on."
                    if row["answerable"]
                    else "Unanswerable query received a non-abstaining answer."
                ),
            }
        )

    if total_ms > latency_threshold_ms:
        failures.append(
            {
                "failure_type": "latency_exceeded",
                "root_cause": (
                    f"Retrieval plus generation took {total_ms:.1f} ms, exceeding "
                    f"the {latency_threshold_ms:.1f} ms threshold."
                ),
            }
        )

    diagnostics = {
        "query_id": row["query_id"],
        "question": row["question"],
        "category": row["category"],
        "answerable": row["answerable"],
        "expected_answer": row["expected_answer"],
        "supporting_doc": row["supporting_doc"],
        "supporting_page": row["supporting_page"],
        "gold_chunk_ids": row["gold_chunk_ids"],
        "answer": generated.answer,
        "retrieval": {
            "k": k,
            "recall_hit": (bool(relevant_top_k) if row["answerable"] else None),
            "supporting_rank": (
                candidates.index(relevant_candidates[0]) + 1
                if relevant_candidates
                else None
            ),
            "retrieved_chunks": [
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "doc_id": chunk.get("doc_id"),
                    "source_file": chunk.get("source_file"),
                    "page_start": chunk.get("page_start"),
                    "page_end": chunk.get("page_end"),
                    "rrf_score": chunk.get("rrf_score"),
                }
                for chunk in candidates
            ],
        },
        "groundedness": groundedness,
        "redacted_identifiers": redaction_count,
        "abstention": {
            "expected": not row["answerable"],
            "actual": abstained,
            "correct": abstention_correct,
        },
        "citations": {
            **citations,
            "verified": generated.verification.citations_found,
            "issues": [
                {
                    "raw_tag": issue.raw_tag,
                    "reason": issue.reason,
                }
                for issue in generated.verification.issues
            ],
        },
        "latency_ms": {
            "retrieval_ms": round(retrieval_ms, 3),
            "generation_ms": round(generation_ms, 3),
            "total_ms": round(total_ms, 3),
            "groundedness_ms": round(groundedness_ms, 3),
        },
        "failures": failures,
    }

    return diagnostics


def _rate(
    numerator: int | float,
    denominator: int,
) -> float | None:
    return numerator / denominator if denominator else None


def summarize(
    rows: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
) -> dict[str, Any]:

    def summarize_group(
        group: list[dict[str, Any]],
    ) -> dict[str, Any]:

        answerable = [item for item in group if item["answerable"]]

        unanswerable = [item for item in group if not item["answerable"]]

        all_citations = [item["citations"] for item in group]

        citation_count = sum(item["citation_count"] for item in all_citations)

        valid_citations = sum(item["valid_relevant_count"] for item in all_citations)

        latencies = [item["latency_ms"] for item in group]

        groundedness_scores = [item["groundedness"]["score"] for item in group]

        return {
            "query_count": len(group),
            "answerable_count": len(answerable),
            "unanswerable_count": len(unanswerable),
            "recall_at_k": _rate(
                sum(item["retrieval"]["recall_hit"] for item in answerable),
                len(answerable),
            ),
            "groundedness_faithfulness": (
                statistics.fmean(groundedness_scores) if groundedness_scores else None
            ),
            "abstention_accuracy": _rate(
                sum(item["abstention"]["correct"] for item in unanswerable),
                len(unanswerable),
            ),
            "citation_accuracy": _rate(
                valid_citations,
                citation_count,
            ),
            "citation_count": citation_count,
            "latency_ms": {
                "retrieval_p50": _percentile(
                    [item["retrieval_ms"] for item in latencies],
                    50,
                ),
                "retrieval_p95": _percentile(
                    [item["retrieval_ms"] for item in latencies],
                    95,
                ),
                "generation_p50": _percentile(
                    [item["generation_ms"] for item in latencies],
                    50,
                ),
                "generation_p95": _percentile(
                    [item["generation_ms"] for item in latencies],
                    95,
                ),
                "total_p50": _percentile(
                    [item["total_ms"] for item in latencies],
                    50,
                ),
                "total_p95": _percentile(
                    [item["total_ms"] for item in latencies],
                    95,
                ),
            },
            "failure_count": sum(bool(item["failures"]) for item in group),
        }

    def _percentile(
        values: list[float],
        percentile: int,
    ) -> float | None:
        if not values:
            return None

        return round(
            float(np.percentile(values, percentile)),
            3,
        )

    diagnostics_by_id = {item["query_id"]: item for item in diagnostics}

    categories: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        categories[row["category"]].append(diagnostics_by_id[row["query_id"]])

    return {
        "aggregate": summarize_group(diagnostics),
        "by_category": {
            category: summarize_group(group)
            for category, group in sorted(categories.items())
        },
        "per_query": diagnostics,
    }


def write_run(
    rows: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
    *,
    runs_dir: str | Path,
    k: int,
    candidate_k: int,
    groundedness_threshold: float,
    latency_threshold_ms: float,
    model: str,
    search_mode: str = "hybrid",
    rrf_k: int = 60,
    use_reranker: bool = False,
    category_filter: str | None = None,
) -> Path:

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")

    run_dir = Path(runs_dir) / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)

    summary = {
        "run_id": timestamp,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "k": k,
            "candidate_k": candidate_k,
            "groundedness_threshold": groundedness_threshold,
            "latency_threshold_ms": latency_threshold_ms,
            "model": model,
            "search_mode": search_mode,
            "rrf_k": rrf_k,
            "use_reranker": use_reranker,
            "category_filter": category_filter,
            "total_ms_definition": "retrieval_ms + generation_ms",
        },
        **summarize(rows, diagnostics),
    }

    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with (run_dir / "failures.jsonl").open(
        "w",
        encoding="utf-8",
    ) as handle:

        for item in diagnostics:
            if not item["failures"]:
                continue

            handle.write(
                json.dumps(
                    {
                        "query_id": item["query_id"],
                        "question": item["question"],
                        "failure_type": item["failures"][0]["failure_type"],
                        "failure_types": [
                            failure["failure_type"] for failure in item["failures"]
                        ],
                        "root_cause": " ".join(
                            failure["root_cause"] for failure in item["failures"]
                        ),
                        "diagnostics": item,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    return run_dir


def run_evaluation(
    eval_file: str | Path = "data/eval_set.jsonl",
    index_dir: str | Path = "data/index",
    runs_dir: str | Path = "runs",
    *,
    k: int = DEFAULT_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    groundedness_threshold: float = DEFAULT_GROUNDEDNESS_THRESHOLD,
    latency_threshold_ms: float = DEFAULT_LATENCY_THRESHOLD_MS,
    model: str | None = None,
    search_mode: str = "hybrid",
    rrf_k: int = 60,
    use_reranker: bool = False,
    category_filter: str | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> Path:

    if not 0 <= groundedness_threshold <= 1:
        raise ValueError("groundedness_threshold must be between 0 and 1")

    if latency_threshold_ms <= 0:
        raise ValueError("latency_threshold_ms must be positive")

    rows = load_eval_set(eval_file)

    if category_filter and category_filter != "All categories":
        rows = [row for row in rows if row["category"] == category_filter]

    if not rows:
        raise ValueError("No evaluation questions match the selected category")

    retriever = HybridRetriever(index_dir=index_dir)

    generator = GroundedGenerator(model=model) if model else GroundedGenerator()

    diagnostics: list[dict[str, Any]] = []

    for row_index, row in enumerate(rows, start=1):
        diagnostics.append(
            evaluate_query(
                row,
                retriever,
                generator,
                generator.llm,
                k=k,
                candidate_k=candidate_k,
                groundedness_threshold=groundedness_threshold,
                latency_threshold_ms=latency_threshold_ms,
                search_mode=search_mode,
                rrf_k=rrf_k,
                use_reranker=use_reranker,
            )
        )

        if progress_callback is not None:
            progress_callback(
                row_index,
                len(rows),
                row,
            )

    return write_run(
        rows,
        diagnostics,
        runs_dir=runs_dir,
        k=k,
        candidate_k=candidate_k,
        groundedness_threshold=groundedness_threshold,
        latency_threshold_ms=latency_threshold_ms,
        model=generator.model,
        search_mode=search_mode,
        rrf_k=rrf_k,
        use_reranker=use_reranker,
        category_filter=category_filter,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run retrieval, grounded generation, and evaluation " "over JSONL."
        )
    )

    parser.add_argument(
        "--eval-file",
        default="data/eval_set.jsonl",
    )

    parser.add_argument(
        "--index-dir",
        default="data/index",
    )

    parser.add_argument(
        "--runs-dir",
        default="runs",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
    )

    parser.add_argument(
        "--groundedness-threshold",
        type=float,
        default=DEFAULT_GROUNDEDNESS_THRESHOLD,
    )

    parser.add_argument(
        "--latency-threshold-ms",
        type=float,
        default=DEFAULT_LATENCY_THRESHOLD_MS,
    )

    parser.add_argument("--model")

    parser.add_argument(
        "--search-mode",
        choices=("hybrid", "bm25", "vector"),
        default="hybrid",
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--use-reranker",
        action="store_true",
    )

    parser.add_argument("--category")

    args = parser.parse_args()

    run_dir = run_evaluation(
        eval_file=args.eval_file,
        index_dir=args.index_dir,
        runs_dir=args.runs_dir,
        k=args.k,
        candidate_k=args.candidate_k,
        groundedness_threshold=args.groundedness_threshold,
        latency_threshold_ms=args.latency_threshold_ms,
        model=args.model,
        search_mode=args.search_mode,
        rrf_k=args.rrf_k,
        use_reranker=args.use_reranker,
        category_filter=args.category,
    )

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    print(f"Evaluation outputs: {run_dir}")
    print(json.dumps(summary["aggregate"], indent=2))


if __name__ == "__main__":
    main()
