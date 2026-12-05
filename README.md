# Verifiable Domain RAG

A Python project for extracting structured, page-indexed text blocks from PDF and CSV documents, building lexical and dense indexes, and retrieving relevant chunks with hybrid search.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)

Install the project and its dependencies:

```powershell
uv sync
```

## Streamlit operator console

Start the operator and evaluation console with:

```powershell
uv run streamlit run app.py
```

The sidebar exposes retrieval mode, candidate depth, RRF constant, reranking, and final context size. The four views support grounded query inspection, parsed block/chunk review and pipeline rebuilds, evaluation runs with failure-log edits, and historical run comparisons. Evaluation progress is reported per query. Retrieved employee-record rows and common direct identifiers are redacted before context is sent to the configured LLM.

## Run ingestion

Place `.pdf` and `.csv` source files in `data/raw_docs/`, then run:

```powershell
uv run verifiable-domain-rag
```

The command processes supported files in sorted filename order, writes normalized blocks to `data/parsed/blocks.jsonl`, and chunks them to `data/parsed/chunks.jsonl`. Both files are overwritten each run. The defaults can be changed through the Python `main` function's `input_dir`, `blocks_output_file`, and `chunks_output_file` arguments.

The ingestion functions can also be called directly:

```python
from verifiable_domain_rag.ingest import (
    chunk_blocks_file,
    chunk_document_blocks,
    extract_document,
    ingest_documents,
)

blocks = extract_document("data/raw_docs/employee_handbook.pdf")
document_chunks = chunk_document_blocks(blocks)
all_blocks = ingest_documents("data/raw_docs", "data/parsed/blocks.jsonl")
saved_chunks = chunk_blocks_file(
    "data/parsed/blocks.jsonl",
    "data/parsed/chunks.jsonl",
)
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

PDF pages are extracted and classified separately. Repeated text detected at matching positions in the outer two non-empty lines is removed, as are recognizable page counters such as `2 / 9` at page margins. Headings, paragraphs, table-like lines, and list items are classified using text patterns, so the resulting block type is heuristic. PDF tables of up to 25 extracted rows are kept as a single block; larger detected PDF tables are split into blocks of 20 data rows, repeating the first row as the header.

Each non-empty CSV is represented as one `table` block containing the column names and all rows.

## Chunk output

Chunks target approximately 480 tokens, with a 300-token minimum and a 600-token maximum. The approximate 80-token overlap is taken from the end of the previous chunk within the current section and is bounded to 50–100 tokens when possible. Section headings reset overlap. Large text blocks are split at sentence and line boundaries before falling back to word boundaries. Table blocks remain atomic during chunking; ingestion splits tables by row count first and repeats the header for each split table block.

Each line in `data/parsed/chunks.jsonl` is a JSON object with `chunk_id`, `doc_id`, `source_file`, `page_start`, `page_end`, `section_path`, and `text`. Section paths are built from detected headings. Chunk IDs use the form `<doc_id>_p<page>_c<index>`; indexes are counted per starting page. The default CLI run prints 12 randomly selected chunk previews (or fewer if the output contains fewer chunks) for manual inspection.

Token counts use `tiktoken`'s `cl100k_base` encoding when installed. If it is unavailable, the code uses a word/punctuation estimate instead.

## Build and query the index

Build a BM25 and dense-vector index from `data/parsed/chunks.jsonl`:

```powershell
uv run python -m verifiable_domain_rag.index
```

The index is written to `data/index/`. Dense embeddings use the configured Sentence Transformers model, which may need to be downloaded on first use.

Retrieve relevant chunks with reciprocal-rank fusion:

```python
from verifiable_domain_rag.retrieve import HybridRetriever

retriever = HybridRetriever(index_dir="data/index")
results = retriever.retrieve("What is the emergency care deductible?")
for result in results:
    print(result["chunk_id"], result["section_path"], result["text"])
```

The retriever combines BM25 and dense search, then optionally reranks candidates with a cross-encoder by passing `use_reranker=True` to `retrieve`.

## Evaluation set

`data/eval_set.jsonl` contains 43 grounded evaluation questions: 15 single-hop factual lookups, 10 numeric or identifier lookups, 10 multi-hop synthesis questions, and 8 unanswerable edge cases. Each row includes the expected answer and source document/page references; answerable questions also include gold chunk IDs from the current parsed chunk index. Unanswerable questions intentionally have empty supporting references and gold IDs.

Run retrieval and grounded-answer evaluation over the complete set:

```powershell
uv run python -m verifiable_domain_rag.eval
```

Each run writes `summary.json` and `failures.jsonl` to a unique UTC-timestamped directory under `runs/`. The summary contains aggregate and per-category recall@k, groundedness, abstention and citation accuracy, retrieval/generation/total latency percentiles, and per-query diagnostics. Per-query details include the top-k retrieved chunks and their ranks, answer, claim-level grounding judgments, citation checks, and latency. Groundedness is scored by an LLM judge against only the retrieved context. Email addresses and common credential/SSN formats are redacted from retrieved text before it is sent to the configured LLM; redaction counts are recorded per query. Defaults are top-5 answer context, top-20 retrieval candidates, a 0.7 groundedness floor, and a 10-second retrieval-plus-generation latency limit; override them with `--k`, `--candidate-k`, `--groundedness-threshold`, and `--latency-threshold-ms`.

## Project layout

```text
data/
  raw_docs/       Source PDF and CSV documents
  parsed/         Normalized blocks and generated chunks
src/
  verifiable_domain_rag/
    ingest.py     PDF/CSV extraction, chunking, and ingestion functions
    index.py      BM25 and dense index construction
    retrieve.py   Hybrid search and optional reranking
```
