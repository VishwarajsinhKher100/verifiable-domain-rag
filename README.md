# Verifiable Domain RAG

## Ingestion

The ingestion entry point extracts page-indexed blocks from PDF and CSV files in `data/raw_docs/`:

```powershell
uv run verifiable-domain-rag
```

The generated records are written to `data/processed/blocks.jsonl`, one JSON object per line:

```json
{"doc_id":"employee_handbook","source_file":"employee_handbook.pdf","page_num":1,"section_heading":"Employee Handbook","block_type":"heading","text":"Employee Handbook"}
```