# Verifiable Domain RAG

Verifiable Domain RAG helps domain experts and evaluators search PDF/CSV knowledge bases, get answers with page-level citations, and inspect retrieval and evaluation failures.

## Visual demo

The Streamlit console has four views: **Ask & inspect**, **Corpus & chunks**, **Eval runner & failures**, and **Experiment comparison**. No screenshot is checked into this repository yet; start the app using the Quick Start below to explore it.

## Key features

- Inspect source documents as cleaned, page-indexed blocks and lineage-linked chunks.
- Search with hybrid BM25/vector retrieval, with optional reranking.
- Generate evidence-grounded answers with verified chunk and page citations, or abstain when evidence is insufficient.
- Run a 43-question evaluation set and inspect aggregate metrics, per-query diagnostics, and failure logs.
- Compare historical evaluation runs and rebuild the corpus index from the operator console.

## Quick Start

### Prerequisites

- Python **3.14 or newer**
- [`uv`](https://docs.astral.sh/uv/)
- A Groq API key for answer generation and LLM-judged evaluation

### Install and run

From the repository root:

```shell
uv sync
uv run verifiable-domain-rag
uv run python -m verifiable_domain_rag.index
uv run streamlit run app.py
```

Ingestion converts files in `data/raw_docs/` supported by MarkItDown to Markdown, saves the converted files under `data/parsed/markdown/`, then writes `data/parsed/blocks.jsonl` and `data/parsed/chunks.jsonl`. Indexing writes to `data/index/`. Re-run ingestion and indexing after changing source documents. The embedding model may be downloaded the first time the index is built.

Open the **Local URL** printed by Streamlit (normally `http://localhost:8501`). The sidebar shows corpus and index status; use the four tabs to query, inspect, evaluate, and compare.

## Usage examples

### Ask a question

In **Ask & inspect**, enter a question such as:

> When does the handbook require a medical certificate for sick leave?

Choose the search mode and retrieval settings in the sidebar, then select **Run query**. The console displays the answer or an abstention notice, citation checks, latency, and retrieved evidence. Citations use the form `[chunk_id, p. 3]`.

### Run an evaluation

```shell
uv run python -m verifiable_domain_rag.eval
```

Each run creates `runs/<timestamp>/summary.json` and `runs/<timestamp>/failures.jsonl`. To see available command-line options:

```shell
uv run python -m verifiable_domain_rag.eval --help
```

### Run tests

```shell
uv run pytest
```

## Configuration

The app and generator read environment variables; the generator also loads a `.env` file from the project root. Keep secrets out of source control.

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | For generation and LLM-judged evaluation | — | Authenticates requests to Groq. |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Selects the generation model. |

Retrieval and corpus inspection can be used without an API key.

## Data and outputs

| Path | Contents |
| --- | --- |
| `data/raw_docs/` | Source PDFs and CSVs |
| `data/parsed/blocks.jsonl` | Page-level normalized blocks |
| `data/parsed/chunks.jsonl` | Section-aware chunks with source and page lineage |
| `data/index/` | BM25 and dense-vector index files |
| `data/eval_set.jsonl` | Ground-truth evaluation questions |
| `runs/<timestamp>/` | Evaluation summaries and per-query failure diagnostics |

## License

No license file is currently present. Until a license is added, the project has no explicitly granted open-source reuse terms.
