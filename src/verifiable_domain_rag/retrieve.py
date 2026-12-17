from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from .index import DEFAULT_EMBEDDING_MODEL, tokenize_for_bm25

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class HybridRetriever:
    def __init__(
        self,
        index_dir: str | Path = "data/index",
        embedding_model_name: str | None = None,
        reranker_model_name: str = DEFAULT_RERANKER_MODEL,
        use_reranker: bool = False,
    ) -> None:

        self.index_dir = Path(index_dir)

        manifest_path = self.index_dir / "manifest.json"

        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else {}
        )

        # Load BM25 index
        with (self.index_dir / "bm25.pkl").open("rb") as handle:
            bm25_payload = pickle.load(handle)

        self.bm25 = bm25_payload["bm25"]

        # Load dense embeddings
        self.embeddings = np.load(self.index_dir / "embeddings.npy")

        # Load chunk metadata
        self.metadata: list[dict[str, Any]] = []

        with (self.index_dir / "metadata.jsonl").open("r", encoding="utf-8") as handle:

            for line in handle:
                line = line.strip()

                if line:
                    self.metadata.append(json.loads(line))

        # Initialize embedding model
        model_name = embedding_model_name or manifest.get(
            "embedding_model",
            DEFAULT_EMBEDDING_MODEL,
        )

        self.embedder = SentenceTransformer(model_name) if self.metadata else None

        # Initialize reranker lazily
        self.reranker_model_name = reranker_model_name
        self._reranker: CrossEncoder | None = None

        if use_reranker:
            self._get_reranker()

    def _get_reranker(self) -> CrossEncoder:
        """Load the cross-encoder only when required."""

        if self._reranker is None:
            self._reranker = CrossEncoder(self.reranker_model_name)

        return self._reranker

    def search_bm25(
        self,
        query: str,
        top_n: int = 20,
    ) -> list[tuple[int, float]]:

        if self.bm25 is None or not self.metadata:
            return []

        tokens = tokenize_for_bm25(query)

        scores = self.bm25.get_scores(tokens)

        top_indices = np.argsort(scores)[::-1][:top_n]

        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def search_dense(
        self,
        query: str,
        top_n: int = 20,
    ) -> list[tuple[int, float]]:

        if self.embedder is None or self.embeddings.size == 0 or not self.metadata:
            return []

        # Encode query using the current Sentence Transformers API
        q_vec = self.embedder.encode_query(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        q_arr = np.asarray(
            q_vec,
            dtype=np.float32,
        )[0]

        # Cosine similarity through normalized vectors
        scores = self.embeddings @ q_arr

        top_indices = np.argsort(scores)[::-1][:top_n]

        return [(int(idx), float(scores[idx])) for idx in top_indices]

    @staticmethod
    def reciprocal_rank_fusion(
        rankings: list[list[tuple[int, float]]],
        rrf_k: int = 60,
        top_m: int = 12,
    ) -> list[tuple[int, float]]:

        fused_scores: dict[int, float] = {}

        for ranked_list in rankings:
            for rank_0, (doc_idx, _score) in enumerate(ranked_list):
                rank_1 = rank_0 + 1

                fused_scores[doc_idx] = fused_scores.get(doc_idx, 0.0) + (
                    1.0 / (rrf_k + rank_1)
                )

        ordered = sorted(
            fused_scores.items(),
            key=lambda pair: pair[1],
            reverse=True,
        )

        return ordered[:top_m]

    def rerank(
        self,
        query: str,
        candidates: list[tuple[int, float]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:

        if not candidates:
            return []

        reranker = self._get_reranker()

        pairs = [
            (
                query,
                (
                    f"[{self.metadata[idx].get('section_path', '')}]\n"
                    f"{self.metadata[idx]['text']}"
                ),
            )
            for idx, _ in candidates
        ]

        # Current CrossEncoder prediction API
        rerank_scores = reranker.predict(
            pairs,
            show_progress_bar=False,
        )

        scored = [
            (idx, float(rrf_score), float(rr_score))
            for (idx, rrf_score), rr_score in zip(
                candidates,
                rerank_scores,
            )
        ]

        scored.sort(
            key=lambda item: item[2],
            reverse=True,
        )

        results: list[dict[str, Any]] = []

        for idx, rrf_score, rr_score in scored[:top_k]:
            item = dict(self.metadata[idx])

            item["rrf_score"] = rrf_score
            item["rerank_score"] = rr_score

            results.append(item)

        return results

    def retrieve(
        self,
        query: str,
        top_n: int = 20,
        rrf_k: int = 60,
        top_m: int = 12,
        top_k: int = 5,
        use_reranker: bool = False,
        search_mode: str = "hybrid",
    ) -> list[dict[str, Any]]:

        if search_mode == "hybrid":

            rankings = [
                self.search_bm25(query, top_n=top_n),
                self.search_dense(query, top_n=top_n),
            ]

            candidates = self.reciprocal_rank_fusion(
                rankings,
                rrf_k=rrf_k,
                top_m=top_m,
            )

        elif search_mode == "bm25":

            candidates = self.search_bm25(
                query,
                top_n=top_n,
            )[:top_m]

        elif search_mode == "vector":

            candidates = self.search_dense(
                query,
                top_n=top_n,
            )[:top_m]

        else:
            raise ValueError("search_mode must be 'hybrid', 'bm25', or 'vector'")

        if use_reranker:
            return self.rerank(
                query,
                candidates,
                top_k=top_k,
            )

        results: list[dict[str, Any]] = []

        for idx, score in candidates[:top_k]:
            item = dict(self.metadata[idx])

            item["score"] = score

            if search_mode == "hybrid":
                item["rrf_score"] = score
            else:
                item["search_score"] = score

            results.append(item)

        return results


def main() -> None:

    retriever = HybridRetriever(
        use_reranker=False,
    )

    sample_query = "What is the deductible and " "out-of-network emergency coverage?"

    hits = retriever.retrieve(
        sample_query,
        top_n=20,
        rrf_k=60,
        top_m=12,
        top_k=5,
        use_reranker=False,
    )

    for rank, hit in enumerate(hits, start=1):
        print(
            f"{rank}. {hit['chunk_id']} "
            f"(p.{hit['page_start']}–{hit['page_end']}) "
            f"| rrf={hit['rrf_score']:.4f} "
            f"| {hit['section_path']}"
        )


if __name__ == "__main__":
    main()
