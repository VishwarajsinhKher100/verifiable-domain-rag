import json
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "data" / "eval_set.jsonl"
CHUNKS_PATH = ROOT / "data" / "parsed" / "chunks.jsonl"
REQUIRED_FIELDS = {
    "query_id",
    "question",
    "category",
    "answerable",
    "expected_answer",
    "supporting_doc",
    "supporting_page",
    "gold_chunk_ids",
}


class EvaluationSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = [
            json.loads(line)
            for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.chunks = {
            chunk["chunk_id"]: chunk
            for chunk in (
                json.loads(line)
                for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }

    def test_category_distribution_and_row_schema(self) -> None:
        counts = Counter(row["category"] for row in self.rows)

        self.assertGreaterEqual(len(self.rows), 43)
        minimum_counts = {
            "factual_single_hop": 15,
            "table_numeric_identifier": 10,
            "multi_hop_synthesis": 10,
            "unanswerable_edge_case": 8,
        }
        for category, minimum in minimum_counts.items():
            self.assertGreaterEqual(counts[category], minimum)
        self.assertTrue(set(counts).issubset(minimum_counts))
        self.assertEqual(
            len({row["query_id"] for row in self.rows}),
            len(self.rows),
        )
        self.assertTrue(all(set(row) == REQUIRED_FIELDS for row in self.rows))

    def test_gold_chunks_exist_and_match_supporting_pages(self) -> None:
        for row in self.rows:
            if not row["answerable"]:
                self.assertEqual(row["gold_chunk_ids"], [], row["query_id"])
                continue

            self.assertTrue(row["gold_chunk_ids"], row["query_id"])
            for chunk_id in row["gold_chunk_ids"]:
                self.assertIn(chunk_id, self.chunks, row["query_id"])
                chunk = self.chunks[chunk_id]
                self.assertIn(chunk["source_file"], row["supporting_doc"])
                self.assertTrue(
                    any(
                        page["source_file"] == chunk["source_file"]
                        and chunk["page_start"]
                        <= page["page_num"]
                        <= chunk["page_end"]
                        for page in row["supporting_page"]
                    ),
                    row["query_id"],
                )


if __name__ == "__main__":
    unittest.main()
