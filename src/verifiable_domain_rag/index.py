from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

Chunk = dict[str, Any]

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

_TOKEN_RE = re.compile(
    r"[a-z0-9]+(?:[./_-][a-z0-9]+)*|\$[0-9]+(?:[.,][0-9]+)*%?|[0-9]+(?:[.,][0-9]+)*%?"
)


def tokenize_for_bm25(text: str, section_path: str = "") -> list[str]:
    """Lowercase and normalize punctuation while keeping codes, numbers, and amounts intact."""

    # Give section titles extra lexical weight by repeating them
    combined = f"{section_path} {section_path} {text}".lower()

    tokens: list[str] = []

    for match in _TOKEN_RE.findall(combined):
        cleaned = match.strip("._-/")

        if cleaned:
            tokens.append(cleaned)

    return tokens


def format_embedding_input(chunk: Chunk) -> str:
    """Prepend doc_id and section_path so lineage context is preserved in dense space."""

    doc_id = str(chunk.get("doc_id", "")).strip()
    section_path = str(chunk.get("section_path", "")).strip()
    text = str(chunk.get("text", "")).strip()

    prefix_parts = [part for part in (doc_id, section_path) if part]

    if not prefix_parts:
        return text

    return f"[{' | '.join(prefix_parts)}]\n{text}"


def load_chunks(chunks_file: str | Path) -> list[Chunk]:
    path = Path(chunks_file)

    if not path.exists():
        raise FileNotFoundError(path)

    chunks: list[Chunk] = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()

            if line:
                chunks.append(json.loads(line))

    return chunks


def build_index(
    chunks_file: str | Path = "data/parsed/chunks.jsonl",
    index_dir: str | Path = "data/index",
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 32,
) -> dict[str, Any]:

    chunks = load_chunks(chunks_file)

    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Lexical index (BM25) over chunk text + section titles
    tokenized_corpus = [
        tokenize_for_bm25(
            str(chunk.get("text", "")),
            str(chunk.get("section_path", "")),
        )
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    with (out_dir / "bm25.pkl").open("wb") as handle:
        pickle.dump(
            {
                "bm25": bm25,
                "tokenized_corpus": tokenized_corpus,
            },
            handle,
        )

    # 2. Dense vector index with contextualized input
    if chunks:
        embedder = SentenceTransformer(embedding_model_name)

        embedding_texts = [format_embedding_input(chunk) for chunk in chunks]

        embeddings = embedder.encode_document(
            embedding_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

        embeddings_arr = np.asarray(
            embeddings,
            dtype=np.float32,
        )

    else:
        embeddings_arr = np.zeros(
            (0, 0),
            dtype=np.float32,
        )

    np.save(out_dir / "embeddings.npy", embeddings_arr)

    metadata = [
        {
            "idx": i,
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "source_file": chunk["source_file"],
            "page_start": chunk["page_start"],
            "page_end": chunk["page_end"],
            "section_path": chunk.get("section_path", ""),
            "text": chunk["text"],
        }
        for i, chunk in enumerate(chunks)
    ]

    with (out_dir / "metadata.jsonl").open(
        "w",
        encoding="utf-8",
    ) as handle:

        for row in metadata:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "num_chunks": len(chunks),
        "embedding_model": embedding_model_name,
        "embedding_dim": (
            int(embeddings_arr.shape[1])
            if embeddings_arr.ndim == 2 and embeddings_arr.size
            else 0
        ),
        "source_chunks_file": str(chunks_file),
    }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    return manifest


def main() -> None:
    manifest = build_index()

    print(
        f"Indexed {manifest['num_chunks']} chunks "
        f"(dim={manifest['embedding_dim']}, "
        f"model={manifest['embedding_model']})"
    )


if __name__ == "__main__":
    main()
