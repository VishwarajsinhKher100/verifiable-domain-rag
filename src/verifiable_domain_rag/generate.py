from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from .retrieve import HybridRetriever

# Load environment variables from .env (searches current dir and parent dirs)
load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env", override=False)
load_dotenv(override=False)

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

SYSTEM_INSTRUCTION = """You are a domain question-answering assistant.
Treat the provided retrieved context chunks as the SOLE source of truth.

Rules:
1. Answer ONLY using facts explicitly stated in the provided chunks. Do not use outside knowledge, assumptions, or extrapolation.
2. Attach an inline citation in the exact format [chunk_id, p. X] immediately after every factual claim (for example: [doc01_p14_c02, p. 14]). If a claim is supported by multiple chunks, cite each one as [chunk_id_1, p. X] [chunk_id_2, p. Y]. Use a page number X within that chunk's reported page range.
3. If the provided chunks do not contain enough explicit evidence to answer the question or a specific part of it, state clearly that the corpus does not provide enough evidence to answer that question/part rather than guessing.
4. Never invent chunk IDs, page numbers, document names, or facts not present in the chunks."""

_CITATION_RE = re.compile(r"\[([^\[\]]+?)\]")
_CHUNK_PAGE_RE = re.compile(
    r"^(?P<chunk_id>[A-Za-z0-9_.-]+)\s*,\s*p(?:age)?\.?\s*(?P<page>\d+)$",
    re.IGNORECASE,
)


@dataclass
class CitationIssue:
    raw_tag: str
    reason: str
    chunk_id: str | None = None
    page: int | None = None


@dataclass
class VerificationResult:
    is_valid: bool
    citations_found: list[dict[str, Any]] = field(default_factory=list)
    issues: list[CitationIssue] = field(default_factory=list)
    has_any_citation: bool = False
    abstained: bool = False


@dataclass
class GenerationOutput:
    query: str
    answer: str
    formatted_context: str
    retrieved_chunks: list[dict[str, Any]]
    verification: VerificationResult
    model: str


def _format_page_label(chunk: dict[str, Any]) -> str:
    start = chunk.get("page_start")
    end = chunk.get("page_end")

    if start is not None and end is not None and int(start) != int(end):
        return f"{int(start)}-{int(end)}"

    if start is not None:
        return str(int(start))

    if end is not None:
        return str(int(end))

    return "unknown"


def format_context_blocks(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with explicit metadata headers and clear delimiters."""
    if not chunks:
        return "[NO_RETRIEVED_CHUNKS]"

    blocks: list[str] = []

    for i, chunk in enumerate(chunks, start=1):
        chunk_id = str(chunk.get("chunk_id", f"unknown_{i}"))
        source_file = str(chunk.get("source_file", "unknown"))
        doc_id = str(chunk.get("doc_id", ""))
        page_label = _format_page_label(chunk)
        section = str(chunk.get("section_path", "")).strip() or "(root)"
        text = str(chunk.get("text", "")).strip()

        header = (
            f"[CHUNK_ID: {chunk_id} | Doc: {source_file}"
            + (f" ({doc_id})" if doc_id else "")
            + f" | Page: {page_label} | Section: {section}]"
        )

        blocks.append(
            f"--- CONTEXT BLOCK {i} ---\n{header}\n{text}\n--- END BLOCK {i} ---"
        )

    return "\n\n".join(blocks)


def _looks_like_abstention(text: str) -> bool:
    lowered = text.lower()

    markers = (
        "corpus does not provide enough evidence",
        "not enough evidence",
        "insufficient evidence",
        "cannot be determined from the provided",
        "not mentioned in the provided",
        "do not contain enough information",
    )

    return any(marker in lowered for marker in markers)


def verify_citations(
    answer_text: str,
    retrieved_chunks: list[dict[str, Any]],
) -> VerificationResult:
    """Verify every [chunk_id, p. X] citation against retrieved chunk metadata."""

    chunk_map: dict[str, dict[str, Any]] = {
        str(chunk["chunk_id"]): chunk
        for chunk in retrieved_chunks
        if chunk.get("chunk_id")
    }

    citations_found: list[dict[str, Any]] = []
    issues: list[CitationIssue] = []

    for match in _CITATION_RE.finditer(answer_text):
        raw_inner = match.group(1).strip()
        parsed = _CHUNK_PAGE_RE.match(raw_inner)

        if not parsed:
            if "p." in raw_inner.lower() or "_c" in raw_inner.lower():
                issues.append(
                    CitationIssue(
                        raw_tag=match.group(0),
                        reason="Malformed citation format; expected [chunk_id, p. X].",
                    )
                )
            continue

        chunk_id = parsed.group("chunk_id").strip()
        cited_page = int(parsed.group("page"))
        chunk = chunk_map.get(chunk_id)

        if chunk is None:
            issues.append(
                CitationIssue(
                    raw_tag=match.group(0),
                    chunk_id=chunk_id,
                    page=cited_page,
                    reason="Cited chunk_id was not present in retrieved chunks.",
                )
            )
            continue

        page_start = chunk.get("page_start")
        page_end = chunk.get("page_end")

        page_ok = True

        if page_start is not None and page_end is not None:
            page_ok = int(page_start) <= cited_page <= int(page_end)
        elif page_start is not None:
            page_ok = cited_page == int(page_start)
        elif page_end is not None:
            page_ok = cited_page == int(page_end)

        if not page_ok:
            issues.append(
                CitationIssue(
                    raw_tag=match.group(0),
                    chunk_id=chunk_id,
                    page=cited_page,
                    reason=(
                        f"Cited page {cited_page} outside chunk page range "
                        f"[{page_start}, {page_end}]."
                    ),
                )
            )
            continue

        citations_found.append(
            {
                "chunk_id": chunk_id,
                "page": cited_page,
                "doc_id": chunk.get("doc_id"),
                "source_file": chunk.get("source_file"),
                "page_start": page_start,
                "page_end": page_end,
            }
        )

    abstained = _looks_like_abstention(answer_text)
    has_any_citation = len(citations_found) > 0
    is_valid = len(issues) == 0 and (has_any_citation or abstained)

    if len(issues) == 0 and not has_any_citation and not abstained:
        issues.append(
            CitationIssue(
                raw_tag="",
                reason=(
                    "Response made claims without any valid [chunk_id, p. X] "
                    "citations and did not abstain."
                ),
            )
        )

    return VerificationResult(
        is_valid=is_valid,
        citations_found=citations_found,
        issues=issues,
        has_any_citation=has_any_citation,
        abstained=abstained,
    )


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []

        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))

        return "".join(parts)

    return str(content or "")


class GroundedGenerator:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        llm: ChatGroq | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.llm = llm or ChatGroq(
            model=self.model,
            temperature=self.temperature,
        )

    def generate(
        self,
        query: str,
        retrieved_chunks: list[dict[str, Any]],
        max_retries_on_invalid_citations: int = 1,
    ) -> GenerationOutput:

        formatted_context = format_context_blocks(retrieved_chunks)

        prompt = (
            f"Retrieved Context:\n{formatted_context}\n\n"
            f"Question:\n{query}\n\n"
            "Provide a grounded answer following all system instructions."
        )

        current_prompt = prompt
        answer_text = ""
        verification = VerificationResult(is_valid=False)

        for attempt in range(max_retries_on_invalid_citations + 1):
            ai_message = self.llm.invoke(
                [
                    SystemMessage(content=SYSTEM_INSTRUCTION),
                    HumanMessage(content=current_prompt),
                ]
            )

            answer_text = _extract_text_content(ai_message.content).strip()
            verification = verify_citations(answer_text, retrieved_chunks)

            if verification.is_valid:
                break

            issue_summary = "; ".join(
                f"{issue.raw_tag or '[response]'}: {issue.reason}"
                for issue in verification.issues
            )

            current_prompt = (
                f"{prompt}\n\n"
                f"Previous attempt ({attempt + 1}) failed citation verification: "
                f"{issue_summary}. "
                "Regenerate using ONLY the retrieved chunks above, with valid "
                "[chunk_id, p. X] citations matching each chunk's exact ID and "
                "page range, or abstain if unsupported."
            )

        return GenerationOutput(
            query=query,
            answer=answer_text,
            formatted_context=formatted_context,
            retrieved_chunks=retrieved_chunks,
            verification=verification,
            model=self.model,
        )


def main() -> None:
    query = "What is the deductible and out-of-network emergency coverage?"

    retriever = HybridRetriever(use_reranker=False)

    chunks = retriever.retrieve(
        query,
        top_n=20,
        rrf_k=60,
        top_m=12,
        top_k=5,
        use_reranker=False,
    )

    generator = GroundedGenerator()
    result = generator.generate(
        query=query,
        retrieved_chunks=chunks,
    )

    print(f"Model: {result.model}")

    print(
        f"Citations valid: {result.verification.is_valid} "
        f"(abstained={result.verification.abstained})"
    )

    if result.verification.issues:
        for issue in result.verification.issues:
            print(f"  [Issue] {issue.raw_tag} -> {issue.reason}")

    print("\nAnswer:\n" + result.answer)


if __name__ == "__main__":
    main()
