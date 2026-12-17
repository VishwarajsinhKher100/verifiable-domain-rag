import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from rank_bm25 import BM25Okapi

from verifiable_domain_rag.index import tokenize_for_bm25
from verifiable_domain_rag.retrieve import HybridRetriever


class _FakeEmbedder:
    def encode(self, texts, **kwargs):
        return np.array([[0.0, 1.0]], dtype=np.float32)

    def encode_query(self, texts, **kwargs):
        return np.array([[0.0, 1.0]], dtype=np.float32)


class _FakeReranker:
    def predict(self, pairs, **kwargs):
        return np.array([0.2, 0.9], dtype=np.float32)


class HybridRetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.index_dir = Path(self.temporary_directory.name)
        metadata = [
            {
                "idx": 0,
                "chunk_id": "policy_p01_c01",
                "doc_id": "policy",
                "source_file": "policy.pdf",
                "page_start": 1,
                "page_end": 1,
                "section_path": "Benefits > Emergency Care",
                "text": "Emergency care has a deductible.",
            },
            {
                "idx": 1,
                "chunk_id": "claims_p02_c01",
                "doc_id": "claims",
                "source_file": "claims.pdf",
                "page_start": 2,
                "page_end": 2,
                "section_path": "Claims",
                "text": "Submit eligible claims online.",
            },
        ]
        tokenized_corpus = [
            tokenize_for_bm25(item["text"], item["section_path"]) for item in metadata
        ]
        with (self.index_dir / "bm25.pkl").open("wb") as handle:
            pickle.dump({"bm25": BM25Okapi(tokenized_corpus)}, handle)
        np.save(
            self.index_dir / "embeddings.npy",
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        )
        with (self.index_dir / "metadata.jsonl").open(
            "w",
            encoding="utf-8",
        ) as handle:
            for item in metadata:
                handle.write(json.dumps(item) + "\n")
        (self.index_dir / "manifest.json").write_text(
            json.dumps({"embedding_model": "test/model"}),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    @patch("verifiable_domain_rag.retrieve.SentenceTransformer")
    def test_hybrid_retrieve_returns_lineage_and_fused_scores(
        self,
        sentence_transformer,
    ) -> None:
        sentence_transformer.return_value = _FakeEmbedder()
        retriever = HybridRetriever(index_dir=self.index_dir)

        results = retriever.retrieve(
            "deductible emergency care",
            top_n=2,
            top_m=2,
            top_k=2,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(
            {result["chunk_id"] for result in results},
            {"policy_p01_c01", "claims_p02_c01"},
        )
        policy_result = next(
            result for result in results if result["chunk_id"] == "policy_p01_c01"
        )
        self.assertIn("rrf_score", policy_result)
        self.assertEqual(policy_result["page_start"], 1)
        self.assertEqual(
            policy_result["section_path"],
            "Benefits > Emergency Care",
        )

    @patch("verifiable_domain_rag.retrieve.SentenceTransformer")
    def test_retrieve_supports_bm25_and_vector_only_modes(
        self,
        sentence_transformer,
    ) -> None:
        sentence_transformer.return_value = _FakeEmbedder()
        retriever = HybridRetriever(index_dir=self.index_dir)
        expected_bm25_idx = retriever.search_bm25(
            "deductible emergency care",
            top_n=2,
        )[0][0]
        expected_vector_idx = retriever.search_dense(
            "claims",
            top_n=2,
        )[
            0
        ][0]

        bm25_results = retriever.retrieve(
            "deductible emergency care",
            top_n=2,
            top_m=2,
            top_k=1,
            search_mode="bm25",
        )
        vector_results = retriever.retrieve(
            "claims",
            top_n=2,
            top_m=2,
            top_k=1,
            search_mode="vector",
        )

        self.assertEqual(
            bm25_results[0]["chunk_id"],
            retriever.metadata[expected_bm25_idx]["chunk_id"],
        )
        self.assertIn("search_score", bm25_results[0])
        self.assertEqual(
            vector_results[0]["chunk_id"],
            retriever.metadata[expected_vector_idx]["chunk_id"],
        )
        self.assertIn("search_score", vector_results[0])

    @patch("verifiable_domain_rag.retrieve.SentenceTransformer")
    def test_retrieve_rejects_unknown_search_mode(
        self,
        sentence_transformer,
    ) -> None:
        sentence_transformer.return_value = _FakeEmbedder()
        retriever = HybridRetriever(index_dir=self.index_dir)

        with self.assertRaisesRegex(ValueError, "search_mode"):
            retriever.retrieve("query", search_mode="semantic-only")

    @patch("verifiable_domain_rag.retrieve.SentenceTransformer")
    def test_dense_search_ranks_by_embedding_similarity(
        self,
        sentence_transformer,
    ) -> None:
        sentence_transformer.return_value = _FakeEmbedder()
        retriever = HybridRetriever(index_dir=self.index_dir)

        results = retriever.search_dense("claims", top_n=1)

        self.assertEqual(results, [(1, 1.0)])

    @patch("verifiable_domain_rag.retrieve.CrossEncoder")
    @patch("verifiable_domain_rag.retrieve.SentenceTransformer")
    def test_rerank_orders_candidates_by_cross_encoder_score(
        self,
        sentence_transformer,
        cross_encoder,
    ) -> None:
        sentence_transformer.return_value = _FakeEmbedder()
        cross_encoder.return_value = _FakeReranker()
        retriever = HybridRetriever(index_dir=self.index_dir)

        results = retriever.rerank(
            "query",
            [(0, 0.8), (1, 0.7)],
            top_k=2,
        )

        self.assertEqual(
            [result["chunk_id"] for result in results],
            ["claims_p02_c01", "policy_p01_c01"],
        )
        self.assertAlmostEqual(results[0]["rerank_score"], 0.9)
        self.assertEqual(results[0]["rrf_score"], 0.7)

    def test_reciprocal_rank_fusion_combines_rankings_and_limits_results(self) -> None:
        results = HybridRetriever.reciprocal_rank_fusion(
            [
                [(2, 8.0), (1, 4.0)],
                [(1, 9.0), (3, 3.0)],
            ],
            rrf_k=1,
            top_m=2,
        )

        self.assertEqual([idx for idx, _ in results], [1, 2])
        self.assertAlmostEqual(results[0][1], 1 / 2 + 1 / 3)


if __name__ == "__main__":
    unittest.main()
