import unittest
from pathlib import Path

from verifiable_domain_rag.ingest import _blocks_for_page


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

        blocks = list(_blocks_for_page(Path("policy.pdf"), 2, text))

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


if __name__ == "__main__":
    unittest.main()
