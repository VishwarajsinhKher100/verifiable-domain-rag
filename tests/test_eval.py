import json
import unittest
from types import SimpleNamespace

from verifiable_domain_rag.eval import (
    _chunk_supports_query,
    _redact_sensitive_identifiers,
    evaluate_query,
    score_groundedness,
    summarize,
)


class _FakeLlm:
    def __init__(self, content: str) -> None:
        self.content = content

    def invoke(self, messages):
        return SimpleNamespace(content=self.content)


class EvalMetricsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.row = {
            "query_id": "Q1",
            "question": "What is the leave notice period?",
            "category": "factual_single_hop",
            "answerable": True,
            "expected_answer": "At least 3 days.",
            "supporting_doc": ["handbook.pdf"],
            "supporting_page": [{"source_file": "handbook.pdf", "page_num": 3}],
            "gold_chunk_ids": ["handbook_p03_c01"],
        }
        self.relevant = {
            "chunk_id": "handbook_p03_c01",
            "doc_id": "handbook",
            "source_file": "handbook.pdf",
            "page_start": 3,
            "page_end": 3,
            "text": "Submit leave requests at least three days in advance.",
        }

    def test_support_uses_gold_ids_or_source_page(self) -> None:
        self.assertTrue(_chunk_supports_query(self.relevant, self.row))
        page_only = dict(self.relevant, chunk_id="other_chunk")
        self.assertTrue(_chunk_supports_query(page_only, self.row))
        unrelated = dict(page_only, source_file="other.pdf")
        self.assertFalse(_chunk_supports_query(unrelated, self.row))

    def test_sensitive_identifiers_are_redacted_before_llm_calls(self) -> None:
        chunk = dict(self.relevant, text="Contact jane@example.com, SSN 123-45-6789.")

        sanitized, count = _redact_sensitive_identifiers(chunk)

        self.assertEqual(count, 2)
        self.assertNotIn("jane@example.com", sanitized["text"])
        self.assertNotIn("123-45-6789", sanitized["text"])
        self.assertIn("[REDACTED]", sanitized["text"])
        self.assertIn("jane@example.com", chunk["text"])

    def test_groundedness_score_is_supported_claim_fraction(self) -> None:
        judge = _FakeLlm(
            json.dumps(
                {
                    "claims": [
                        {"claim": "Three days notice.", "supported": True},
                        {"claim": "A full week is required.", "supported": False},
                    ]
                }
            )
        )

        result = score_groundedness("A week is required.", [self.relevant], judge)

        self.assertEqual(result["score"], 0.5)
        self.assertEqual(len(result["claims"]), 2)

    def test_relevant_chunk_below_k_is_reported_as_rank_demotion(self) -> None:
        irrelevant = {
            "chunk_id": "other_p02_c01",
            "doc_id": "other",
            "source_file": "other.pdf",
            "page_start": 2,
            "page_end": 2,
            "text": "Unrelated content.",
        }

        class Retriever:
            def retrieve(self, question, **kwargs):
                return [irrelevant, self_chunk]

        class Generator:
            def generate(self, question, chunks):
                citation = {
                    "chunk_id": irrelevant["chunk_id"],
                    "source_file": irrelevant["source_file"],
                    "page_start": 2,
                    "page_end": 2,
                }
                return SimpleNamespace(
                    answer="The period is two days [other_p02_c01, p. 2].",
                    verification=SimpleNamespace(
                        abstained=False,
                        citations_found=[citation],
                        issues=[],
                    ),
                )

        self_chunk = self.relevant
        judge = _FakeLlm(
            json.dumps(
                {"claims": [{"claim": "Two days.", "supported": False}]}
            )
        )
        result = evaluate_query(
            self.row,
            Retriever(),
            Generator(),
            judge,
            k=1,
            candidate_k=2,
            groundedness_threshold=0.7,
            latency_threshold_ms=100_000,
        )

        self.assertEqual(result["retrieval"]["supporting_rank"], 2)
        self.assertEqual(
            result["failures"][0]["failure_type"], "rank_demotion"
        )
        self.assertIn(
            "ungrounded_claim",
            [failure["failure_type"] for failure in result["failures"]],
        )
        self.assertIn(
            "citation_mismatch",
            [failure["failure_type"] for failure in result["failures"]],
        )

    def test_summary_computes_recall_abstention_and_latency_percentiles(self) -> None:
        diagnostics = [
            {
                "query_id": "Q1",
                "category": self.row["category"],
                "answerable": True,
                "retrieval": {"recall_hit": True},
                "groundedness": {"score": 1.0},
                "abstention": {"correct": True},
                "citations": {
                    "citation_count": 1,
                    "valid_relevant_count": 1,
                },
                "latency_ms": {
                    "retrieval_ms": 10.0,
                    "generation_ms": 20.0,
                    "total_ms": 30.0,
                },
                "failures": [],
            }
        ]
        summary = summarize([self.row], diagnostics)["aggregate"]

        self.assertEqual(summary["recall_at_k"], 1.0)
        self.assertEqual(summary["citation_accuracy"], 1.0)
        self.assertEqual(summary["latency_ms"]["total_p50"], 30.0)
        self.assertIsNone(summary["abstention_accuracy"])


if __name__ == "__main__":
    unittest.main()
