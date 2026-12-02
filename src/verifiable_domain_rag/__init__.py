from .ingest import extract_document, ingest_documents


def main() -> None:
    blocks = ingest_documents(
        "data/raw_docs",
        "data/parsed/blocks.jsonl",
    )
    print(f"Ingested {len(blocks)} blocks")
