import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from verifiable_domain_rag.ingest import (
    MAX_ATOMIC_TABLE_ROWS,
    MAX_OVERLAP_TOKENS,
    TABLE_SPLIT_ROWS,
    _blocks_for_page,
    _extract_overlap_tail,
    chunk_blocks_file,
    chunk_document_blocks,
    count_tokens,
    convert_file_to_markdown,
    ingest_documents,
)


class DocumentIngestionTests(unittest.TestCase):
    def test_ingest_converts_and_reuses_markdown_for_other_file_types(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "raw_docs"
            input_dir.mkdir()
            source_file = input_dir / "notes.txt"
            source_file.write_text(
                "# Summary\nConverted text is reused.",
                encoding="utf-8",
            )
            markdown_dir = root / "markdown"

            with patch(
                "verifiable_domain_rag.ingest.convert_file_to_markdown",
                wraps=convert_file_to_markdown,
            ) as convert:
                blocks = ingest_documents(
                    input_dir,
                    root / "blocks.jsonl",
                    markdown_output_dir=markdown_dir,
                )

            convert.assert_called_once_with(source_file)
            self.assertEqual(
                (markdown_dir / "notes.md").read_text(encoding="utf-8"),
                "# Summary\nConverted text is reused.",
            )
            self.assertEqual(
                [block["block_type"] for block in blocks],
                ["heading", "paragraph"],
            )
            self.assertEqual(blocks[-1]["text"], "Converted text is reused.")
            self.assertEqual(blocks[0]["source_file"], "notes.txt")


class TableBlockTests(unittest.TestCase):
    def test_pdf_table_rows_stay_with_their_column_headers(self) -> None:
        text = (
            "Coverage\n"
            "Plan  Rate  Deductible\n"
            "\n"
            "Gold  12%  $500\n"
            "Silver  8%  $1,000\n"
            "Rates are subject to change."
        )

        blocks, section_heading = _blocks_for_page(
            Path("policy.pdf"),
            2,
            text,
            "",
        )

        self.assertEqual(
            [block["block_type"] for block in blocks],
            ["heading", "table", "paragraph"],
        )
        self.assertEqual(
            blocks[1]["text"],
            "Plan  Rate  Deductible\nGold  12%  $500\nSilver  8%  $1,000",
        )
        self.assertEqual(blocks[1]["section_heading"], "Coverage")
        self.assertEqual(blocks[1]["page_num"], 2)
        self.assertEqual(section_heading, "Coverage")

    def test_table_at_atomic_row_limit_stays_in_one_block(self) -> None:
        table_lines = ["Plan | Rate"] + [
            f"Plan {index} | {index}%" for index in range(1, MAX_ATOMIC_TABLE_ROWS)
        ]
        blocks, _ = _blocks_for_page(
            Path("policy.pdf"),
            1,
            "\n".join(table_lines),
            "Rates",
        )

        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["block_type"], "table")
        self.assertEqual(
            len(str(blocks[0]["text"]).splitlines()),
            MAX_ATOMIC_TABLE_ROWS,
        )

    def test_large_table_splits_into_bounded_blocks_with_header_repeated(self) -> None:
        header = "Plan | Rate"
        table_lines = [header] + [
            f"Plan {index} | {index}%" for index in range(1, MAX_ATOMIC_TABLE_ROWS + 1)
        ]
        blocks, _ = _blocks_for_page(
            Path("policy.pdf"),
            1,
            "\n".join(table_lines),
            "Rates",
        )

        self.assertEqual(
            [len(str(block["text"]).splitlines()) for block in blocks],
            [
                TABLE_SPLIT_ROWS + 1,
                MAX_ATOMIC_TABLE_ROWS - TABLE_SPLIT_ROWS + 1,
            ],
        )
        self.assertTrue(all(block["block_type"] == "table" for block in blocks))
        self.assertTrue(
            all(str(block["text"]).splitlines()[0] == header for block in blocks)
        )

    def test_section_heading_carries_over_to_next_page(self) -> None:
        first_page_blocks, section_heading = _blocks_for_page(
            Path("policy.pdf"),
            1,
            "Benefits\nCovered services apply.",
            "",
        )
        second_page_blocks, next_section_heading = _blocks_for_page(
            Path("policy.pdf"),
            2,
            "Some limits apply to these services.",
            section_heading,
        )

        self.assertEqual(first_page_blocks[-1]["section_heading"], "Benefits")
        self.assertEqual(second_page_blocks[0]["section_heading"], "Benefits")
        self.assertEqual(next_section_heading, "Benefits")


class ChunkOutputTests(unittest.TestCase):
    def test_chunks_include_section_path_and_page_lineage(self) -> None:
        blocks = [
            self._block("heading", "1. Benefits", "1. Benefits", 14),
            self._block("heading", "1.1 Out-of-Network", "1.1 Out-of-Network", 14),
            self._block(
                "paragraph",
                "Emergency care requires prior authorization. " * 10,
                "1.1 Out-of-Network",
                14,
            ),
            self._block(
                "paragraph",
                "Covered deductible amounts apply to each visit. " * 10,
                "1.1 Out-of-Network",
                15,
            ),
            self._block("heading", "2. Exclusions", "2. Exclusions", 16),
            self._block(
                "paragraph",
                "Cosmetic services are not covered.",
                "2. Exclusions",
                16,
            ),
        ]

        chunks = chunk_document_blocks(blocks)
        benefits_chunk = next(
            chunk
            for chunk in chunks
            if chunk["section_path"] == "1. Benefits > 1.1 Out-of-Network"
        )

        self.assertEqual(benefits_chunk["chunk_id"], "doc01_p14_c02")
        self.assertEqual(benefits_chunk["doc_id"], "doc01")
        self.assertEqual(benefits_chunk["source_file"], "doc01.pdf")
        self.assertEqual(benefits_chunk["page_start"], 14)
        self.assertEqual(benefits_chunk["page_end"], 15)
        self.assertIn("prior authorization", benefits_chunk["text"])
        self.assertIn("deductible amounts", benefits_chunk["text"])
        self.assertEqual(
            len({chunk["chunk_id"] for chunk in chunks}),
            len(chunks),
        )

    def test_overlap_tail_uses_previous_text_suffix_within_token_limit(self) -> None:
        text = " ".join(["deductible"] * 150)
        overlap = _extract_overlap_tail(text)

        self.assertTrue(overlap)
        self.assertTrue(text.endswith(overlap))
        self.assertLessEqual(count_tokens(overlap), MAX_OVERLAP_TOKENS)

    def test_chunk_blocks_file_writes_lineage_as_jsonl(self) -> None:
        blocks = [
            self._block("heading", "1. Benefits", "1. Benefits"),
            self._block(
                "paragraph",
                "Emergency coverage applies to eligible visits.",
                "1. Benefits",
            ),
        ]
        with TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / "blocks.jsonl"
            output_path = Path(temporary_directory) / "chunks.jsonl"
            input_path.write_text(
                "\n".join(json.dumps(block) for block in blocks),
                encoding="utf-8",
            )

            chunks = chunk_blocks_file(input_path, output_path)
            saved_chunks = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(saved_chunks, chunks)
        self.assertEqual(len(saved_chunks), 1)
        self.assertEqual(
            saved_chunks[0]["section_path"],
            "1. Benefits",
        )

    @staticmethod
    def _block(
        block_type: str,
        text: str,
        section_heading: str,
        page_num: int = 1,
    ) -> dict[str, str | int]:
        return {
            "doc_id": "doc01",
            "source_file": "doc01.pdf",
            "page_num": page_num,
            "section_heading": section_heading,
            "block_type": block_type,
            "text": text,
        }


if __name__ == "__main__":
    unittest.main()
