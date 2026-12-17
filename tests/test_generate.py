import unittest
from types import SimpleNamespace

from verifiable_domain_rag.generate import (
    GroundedGenerator,
    format_context_blocks,
    verify_citations,
)


class _SequenceLlm:
    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        return SimpleNamespace(content=self.responses.pop(0))


class ContextFormattingTests(unittest.TestCase):
    def test_empty_chunks_have_explicit_marker(self) -> None:
        self.assertEqual(format_context_blocks([]), "[NO_RETRIEVED_CHUNKS]")

    def test_context_contains_chunk_identity_page_range_and_section(self) -> None:
        context = format_context_blocks(
            [
                {
                    "chunk_id": "doc01_p14_c02",
                    "doc_id": "doc01",
                    "source_file": "policy.pdf",
                    "page_start": 14,
                    "page_end": 15,
                    "section_path": "Benefits > Emergency Care",
                    "text": "Emergency coverage applies.",
                }
            ]
        )

        self.assertIn("[CHUNK_ID: doc01_p14_c02", context)
        self.assertIn("Page: 14-15", context)
        self.assertIn("Section: Benefits > Emergency Care", context)
        self.assertIn("Emergency coverage applies.", context)


class CitationVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            {
                "chunk_id": "doc01_p14_c02",
                "doc_id": "doc01",
                "source_file": "policy.pdf",
                "page_start": 14,
                "page_end": 15,
                "text": "Emergency coverage applies.",
            }
        ]

    def test_valid_citation_accepts_page_within_chunk_range(self) -> None:
        result = verify_citations(
            "Emergency coverage is available [doc01_p14_c02, p. 15].",
            self.chunks,
        )

        self.assertTrue(result.is_valid)
        self.assertTrue(result.has_any_citation)
        self.assertFalse(result.abstained)
        self.assertEqual(result.citations_found[0]["page"], 15)
        self.assertEqual(result.citations_found[0]["source_file"], "policy.pdf")
        self.assertEqual(result.issues, [])

    def test_unknown_chunk_and_out_of_range_page_are_rejected(self) -> None:
        result = verify_citations(
            "Claim [unknown_p14_c01, p. 14] and another [doc01_p14_c02, p. 16].",
            self.chunks,
        )

        self.assertFalse(result.is_valid)
        self.assertEqual(len(result.issues), 2)
        self.assertIn("not present", result.issues[0].reason)
        self.assertIn("outside chunk page range", result.issues[1].reason)

    def test_uncited_answer_must_abstain(self) -> None:
        result = verify_citations(
            "The corpus does not provide enough evidence to answer.",
            self.chunks,
        )

        self.assertTrue(result.is_valid)
        self.assertTrue(result.abstained)
        self.assertFalse(result.has_any_citation)

    def test_uncited_non_abstaining_answer_is_rejected(self) -> None:
        result = verify_citations("Emergency care is covered.", self.chunks)

        self.assertFalse(result.is_valid)
        self.assertEqual(len(result.issues), 1)


class GroundedGeneratorTests(unittest.TestCase):
    def test_invalid_citation_retries_then_returns_verified_answer(self) -> None:
        corrected_answer = "Emergency coverage applies [doc01_p14_c02, p. 14]."
        llm = _SequenceLlm(
            "Unsupported claim [unknown_p99_c01, p. 99].",
            corrected_answer,
        )
        chunks = [
            {
                "chunk_id": "doc01_p14_c02",
                "doc_id": "doc01",
                "source_file": "policy.pdf",
                "page_start": 14,
                "page_end": 15,
                "section_path": "Benefits > Emergency Care",
                "text": "Emergency coverage applies.",
            }
        ]

        result = GroundedGenerator(model="test-model", llm=llm).generate(
            "What is covered?",
            chunks,
        )

        self.assertTrue(result.verification.is_valid)
        self.assertEqual(len(llm.prompts), 2)
        self.assertIn(
            "failed citation verification",
            llm.prompts[1][1].content,
        )
        self.assertEqual(result.answer, corrected_answer)
        self.assertEqual(result.model, "test-model")
        self.assertEqual(result.retrieved_chunks, chunks)

    def test_valid_first_response_does_not_retry(self) -> None:
        answer = "Emergency coverage applies [doc01_p14_c02, p. 14]."
        llm = _SequenceLlm(answer)
        chunk = {
            "chunk_id": "doc01_p14_c02",
            "doc_id": "doc01",
            "source_file": "policy.pdf",
            "page_start": 14,
            "page_end": 14,
            "section_path": "Benefits",
            "text": "Emergency coverage applies.",
        }

        result = GroundedGenerator(llm=llm).generate("Question?", [chunk])

        self.assertEqual(len(llm.prompts), 1)
        self.assertEqual(result.answer, answer)
        self.assertTrue(result.verification.is_valid)
        self.assertIn("Emergency coverage applies.", result.formatted_context)


if __name__ == "__main__":
    unittest.main()
