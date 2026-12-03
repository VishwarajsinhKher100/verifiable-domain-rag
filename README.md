# Verifiable Domain RAG

A Python project for extracting structured, page-indexed text blocks from PDF and CSV documents. The current pipeline prepares document content as JSON Lines; it does not yet implement retrieval or question answering.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)

Install the project and its dependencies:

```powershell
uv sync
```

## Run ingestion

Place `.pdf` and `.csv` source files in `data/raw_docs/`, then run:

```powershell
uv run python -m verifiable_domain_rag.ingest
```

The command processes supported files in sorted filename order and writes one JSON object per line to `data/parsed/blocks.jsonl`. The output file is overwritten each time. By default, the command reads `data/raw_docs/` and writes `data/parsed/blocks.jsonl`.

The ingestion functions can also be called directly:

```python
from verifiable_domain_rag.ingest import extract_document, ingest_documents

blocks = extract_document("data/raw_docs/employee_handbook.pdf")
all_blocks = ingest_documents("data/raw_docs", "data/parsed/blocks.jsonl")
```

## Extracted block format

Each JSON object has these fields:

| Field | Description |
| --- | --- |
| `doc_id` | Source filename without its extension |
| `source_file` | Source filename |
| `page_num` | 1-indexed PDF page number; CSV content uses page number `1` |
| `section_heading` | Most recently detected heading on that page, or an empty string |
| `block_type` | `heading`, `paragraph`, `table`, or `list` |
| `text` | Extracted block text |

Example:

```json
{"doc_id":"employee_handbook","source_file":"employee_handbook.pdf","page_num":1,"section_heading":"Employee Handbook","block_type":"heading","text":"Employee Handbook"}
```

PDF pages are extracted and classified separately. Repeated text detected at matching positions in the outer two non-empty lines is removed, as are recognizable page counters such as `2 / 9` at page margins. Headings, paragraphs, table-like lines, and list items are classified using text patterns, so the resulting block type is heuristic. Consecutive delimited or column-aligned table rows are kept together in a single page-local block, including their column header, rather than split into separate row blocks.

Each non-empty CSV is represented as one `table` block containing the column names and all rows.

## Project layout

```text
data/
  raw_docs/       Source PDF and CSV documents
  parsed/         Generated JSONL blocks
src/
  verifiable_domain_rag/
    ingest.py     PDF/CSV extraction and ingestion functions
```
