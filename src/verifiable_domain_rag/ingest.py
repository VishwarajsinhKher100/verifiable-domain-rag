from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from markitdown import MarkItDown

Block = dict[str, Any]
Chunk = dict[str, Any]

# Table sizing thresholds:
# - Tables at or below MAX_ATOMIC_TABLE_ROWS stay as a single atomic block.
# - Larger tables split into chunks of TABLE_SPLIT_ROWS body rows with header + divider repeated.
MAX_ATOMIC_TABLE_ROWS = 25
TABLE_SPLIT_ROWS = 20

# Chunking & overlap budgets (measured in cl100k_base tokens)
MIN_CHUNK_TOKENS = 300
TARGET_CHUNK_TOKENS = 480
MAX_CHUNK_TOKENS = 600
MIN_OVERLAP_TOKENS = 50
TARGET_OVERLAP_TOKENS = 80
MAX_OVERLAP_TOKENS = 100

_ENCODING = tiktoken.get_encoding("cl100k_base")
_MARKITDOWN = MarkItDown(enable_plugins=False)

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_LIST_RE = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+).+")
_MD_TABLE_SEP_RE = re.compile(r"^\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?$")
_PAGE_BREAK_RE = re.compile(r"\n\s*---+\s*\n")


def count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def _doc_id(source_file: Path) -> str:
    return source_file.stem


def _normalized_line(line: str) -> str:
    return " ".join(line.split())


def _is_heading(line: str) -> bool:
    text = line.strip()
    if not text:
        return False
    if len(text) <= 120 and (
        re.match(r"^(?:\d+(?:\.\d+)*[.)]?\s+)", text)
        or (text.isupper() and len(text.split()) <= 14)
    ):
        return True
    return bool(
        re.match(r"^(?:[A-Z][A-Za-z0-9 &/-]{2,80}:?$)", text)
        and len(text.split()) <= 10
    )


def _is_list_item(line: str) -> bool:
    text = line.strip()
    return bool(
        re.match(r"^(?:[-*+•]|(?:\d+[.)])|\([A-Za-z0-9]+\)|[A-Za-z][.)])\s+", text)
    )


def _is_table_line(line: str) -> bool:
    text = line.strip()
    if "|" in text:
        return text.count("|") >= 1
    return bool(re.match(r"^.+\t.+$", text)) or bool(
        re.match(r"^.{1,40}\s{2,}.{1,40}(?:\s{2,}.+)+$", text)
    )


def _is_md_table_row(line: str) -> bool:
    stripped = line.strip()
    if not stripped or "|" not in stripped:
        return False
    if stripped.startswith("#") or re.fullmatch(r"[-*_]{3,}", stripped):
        return False
    return stripped.count("|") >= 1


def _remove_repeating_page_margins(page_texts: list[str]) -> list[str]:
    if len(page_texts) <= 1:
        return page_texts

    page_lines = [text.splitlines() for text in page_texts]
    edge_line_counts: dict[tuple[str, int, str], int] = {}
    edge_positions: list[dict[int, set[tuple[str, int, str]]]] = []

    for lines in page_lines:
        nonempty_indexes = [index for index, line in enumerate(lines) if line.strip()]
        positions: dict[int, set[tuple[str, int, str]]] = {}
        for side, indexes in (
            ("top", nonempty_indexes[:2]),
            ("bottom", nonempty_indexes[-2:]),
        ):
            for offset, index in enumerate(indexes):
                normalized = _normalized_line(lines[index])
                if normalized and not _ATX_HEADING_RE.match(normalized):
                    positions.setdefault(index, set()).add((side, offset, normalized))

        edge_positions.append(positions)
        edge_lines = {key for keys in positions.values() for key in keys}
        for key in edge_lines:
            edge_line_counts[key] = edge_line_counts.get(key, 0) + 1

    repeated_edge_lines = {key for key, count in edge_line_counts.items() if count > 1}
    cleaned_pages: list[str] = []
    for lines, positions in zip(page_lines, edge_positions):
        cleaned_lines = [
            line
            for index, line in enumerate(lines)
            if not (
                index in positions
                and (
                    positions[index] & repeated_edge_lines
                    or re.fullmatch(
                        r"(?:page\s+)?\d+\s*(?:/|of)\s*\d+",
                        _normalized_line(line),
                        flags=re.IGNORECASE,
                    )
                )
            )
        ]
        cleaned_pages.append("\n".join(cleaned_lines))
    return cleaned_pages


def _table_blocks_from_md(
    doc_id: str,
    source_name: str,
    page_num: int,
    section_heading: str,
    table_lines: list[str],
) -> list[Block]:
    clean_lines = [line.strip() for line in table_lines if line.strip()]
    if not clean_lines:
        return []

    if len(clean_lines) >= 2 and _MD_TABLE_SEP_RE.match(clean_lines[1]):
        header_line = clean_lines[0]
        sep_line = clean_lines[1]
        body_lines = clean_lines[2:]
    else:
        header_line = clean_lines[0]
        sep_line = None
        body_lines = clean_lines[1:]

    if len(body_lines) <= MAX_ATOMIC_TABLE_ROWS or not body_lines:
        return [
            {
                "doc_id": doc_id,
                "source_file": source_name,
                "page_num": page_num,
                "section_heading": section_heading,
                "block_type": "table",
                "text": "\n".join(clean_lines),
            }
        ]

    blocks: list[Block] = []
    for start in range(0, len(body_lines), TABLE_SPLIT_ROWS):
        slice_rows = body_lines[start : start + TABLE_SPLIT_ROWS]
        prefix = [header_line, sep_line] if sep_line else [header_line]
        blocks.append(
            {
                "doc_id": doc_id,
                "source_file": source_name,
                "page_num": page_num,
                "section_heading": section_heading,
                "block_type": "table",
                "text": "\n".join([*prefix, *slice_rows]),
            }
        )
    return blocks


def _blocks_for_page(
    source_file: Path,
    page_num: int,
    text: str,
    section_heading: str,
) -> tuple[list[Block], str]:
    """Compatibility parser for plain-text page blocks used by callers and tests."""
    doc_id = _doc_id(source_file)
    emitted: list[Block] = []
    current_section = section_heading
    paragraph_lines: list[str] = []
    table_lines: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if paragraph_lines:
            emitted.append(
                {
                    "doc_id": doc_id,
                    "source_file": source_file.name,
                    "page_num": page_num,
                    "section_heading": current_section,
                    "block_type": "paragraph",
                    "text": "\n".join(paragraph_lines),
                }
            )
            paragraph_lines = []

    def flush_table() -> None:
        nonlocal table_lines
        if table_lines:
            if len(table_lines) <= MAX_ATOMIC_TABLE_ROWS:
                emitted.append(
                    {
                        "doc_id": doc_id,
                        "source_file": source_file.name,
                        "page_num": page_num,
                        "section_heading": current_section,
                        "block_type": "table",
                        "text": "\n".join(table_lines),
                    }
                )
            else:
                header_line = table_lines[0]
                body_lines = table_lines[1:]
                for start in range(0, len(body_lines), TABLE_SPLIT_ROWS):
                    emitted.append(
                        {
                            "doc_id": doc_id,
                            "source_file": source_file.name,
                            "page_num": page_num,
                            "section_heading": current_section,
                            "block_type": "table",
                            "text": "\n".join(
                                [header_line, *body_lines[start : start + TABLE_SPLIT_ROWS]]
                            ),
                        }
                    )
            table_lines = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            continue

        if _is_table_line(line):
            flush_paragraph()
            table_lines.append(line)
        elif _is_heading(line):
            flush_paragraph()
            flush_table()
            current_section = line
            emitted.append(
                {
                    "doc_id": doc_id,
                    "source_file": source_file.name,
                    "page_num": page_num,
                    "section_heading": current_section,
                    "block_type": "heading",
                    "text": line,
                }
            )
        elif _is_list_item(line):
            flush_paragraph()
            flush_table()
            emitted.append(
                {
                    "doc_id": doc_id,
                    "source_file": source_file.name,
                    "page_num": page_num,
                    "section_heading": current_section,
                    "block_type": "list",
                    "text": line,
                }
            )
        else:
            flush_table()
            paragraph_lines.append(line)

    flush_paragraph()
    flush_table()
    return emitted, current_section


def _parse_markdown_to_blocks(
    source_file: Path,
    page_num: int,
    md_text: str,
    section_heading: str,
) -> tuple[list[Block], str]:
    doc_id = _doc_id(source_file)
    current_section = section_heading
    paragraph_lines: list[str] = []
    table_lines: list[str] = []
    emitted: list[Block] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if paragraph_lines:
            emitted.append(
                {
                    "doc_id": doc_id,
                    "source_file": source_file.name,
                    "page_num": page_num,
                    "section_heading": current_section,
                    "block_type": "paragraph",
                    "text": " ".join(line.strip() for line in paragraph_lines).strip(),
                }
            )
            paragraph_lines = []

    def flush_table() -> None:
        nonlocal table_lines
        if table_lines:
            emitted.extend(
                _table_blocks_from_md(
                    doc_id=doc_id,
                    source_name=source_file.name,
                    page_num=page_num,
                    section_heading=current_section,
                    table_lines=table_lines,
                )
            )
            table_lines = []

    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            flush_table()
            continue

        heading_match = _ATX_HEADING_RE.match(line)
        if heading_match:
            flush_paragraph()
            flush_table()
            hashes, title = heading_match.groups()
            title_clean = title.strip()
            current_section = title_clean
            emitted.append(
                {
                    "doc_id": doc_id,
                    "source_file": source_file.name,
                    "page_num": page_num,
                    "section_heading": current_section,
                    "block_type": "heading",
                    "heading_level": len(hashes),
                    "text": f"{hashes} {title_clean}",
                }
            )
            continue

        if _is_md_table_row(line):
            flush_paragraph()
            table_lines.append(line)
            continue

        flush_table()
        if _MD_LIST_RE.match(line):
            flush_paragraph()
            emitted.append(
                {
                    "doc_id": doc_id,
                    "source_file": source_file.name,
                    "page_num": page_num,
                    "section_heading": current_section,
                    "block_type": "list",
                    "text": line,
                }
            )
        else:
            paragraph_lines.append(line)

    flush_paragraph()
    flush_table()
    return emitted, current_section


def convert_file_to_markdown(source_file: Path) -> str:
    """Convert a local file (.pdf, .csv, etc.) into Markdown using MarkItDown."""
    result = _MARKITDOWN.convert_local(str(source_file))
    md_text = getattr(result, "markdown", None)
    if md_text is None:
        md_text = getattr(result, "text_content", "") or ""
    return str(md_text)


def extract_document(source_file: str | Path) -> list[Block]:
    path = Path(source_file)
    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    if suffix not in {".pdf", ".csv"}:
        raise ValueError(f"Unsupported document type: {suffix}")

    md_text = convert_file_to_markdown(path)
    if not md_text.strip():
        return []

    if suffix == ".pdf":
        raw_pages = _PAGE_BREAK_RE.split(md_text.strip())
        cleaned_pages = _remove_repeating_page_margins(raw_pages)
    else:
        cleaned_pages = [md_text]

    blocks: list[Block] = []
    section_heading = ""
    for page_num, page_md in enumerate(cleaned_pages, start=1):
        page_blocks, section_heading = _parse_markdown_to_blocks(
            path, page_num, page_md, section_heading
        )
        blocks.extend(page_blocks)
    return blocks


def ingest_documents(
    input_dir: str | Path,
    output_file: str | Path,
    markdown_output_dir: str | Path | None = None,
) -> list[Block]:
    input_path = Path(input_dir)
    output_path = Path(output_file)
    if not input_path.is_dir():
        raise NotADirectoryError(input_path)

    md_dir: Path | None = None
    if markdown_output_dir is not None:
        md_dir = Path(markdown_output_dir)
        md_dir.mkdir(parents=True, exist_ok=True)

    blocks: list[Block] = []
    source_files = sorted(
        (
            path
            for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in {".pdf", ".csv"}
        ),
        key=lambda path: path.name.lower(),
    )
    for source_file in source_files:
        if md_dir is not None:
            md_content = convert_file_to_markdown(source_file)
            (md_dir / f"{_doc_id(source_file)}.md").write_text(
                md_content, encoding="utf-8"
            )
        blocks.extend(extract_document(source_file))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for block in blocks:
            handle.write(json.dumps(block, ensure_ascii=False) + "\n")
    return blocks


def _infer_heading_level(
    block: Block, heading_text: str, current_stack: list[tuple[int, str]]
) -> int:
    if isinstance(block.get("heading_level"), int):
        return max(1, min(6, int(block["heading_level"])))

    text = heading_text.strip()
    num_match = re.match(r"^(\d+(?:\.\d+)*)[.)]?\s+", text)
    if num_match:
        return num_match.group(1).count(".") + 1

    if text.isupper():
        return 1

    match = _ATX_HEADING_RE.match(heading_text.strip())
    if match:
        return len(match.group(1))

    return current_stack[-1][0] if current_stack else 1


def _update_section_stack(
    stack: list[tuple[int, str]], block: Block, heading: str
) -> list[tuple[int, str]]:
    clean = _ATX_HEADING_RE.sub(r"\2", heading.strip()).strip()
    if not clean:
        return stack
    level = _infer_heading_level(block, heading, stack)
    updated = [(lvl, title) for lvl, title in stack if lvl < level]
    updated.append((level, clean))
    return updated


def _format_section_path(stack: list[tuple[int, str]], fallback: str) -> str:
    if stack:
        return " > ".join(title for _, title in stack)
    return fallback.strip()


def _extract_overlap_tail(text: str) -> str:
    if not text.strip():
        return ""
    words = text.split()
    if not words:
        return ""

    selected: list[str] = []
    tokens = 0
    for word in reversed(words):
        w_tokens = count_tokens(word)
        if tokens + w_tokens > MAX_OVERLAP_TOKENS and tokens >= MIN_OVERLAP_TOKENS:
            break
        selected.append(word)
        tokens += w_tokens
        if tokens >= TARGET_OVERLAP_TOKENS:
            break

    overlap = " ".join(reversed(selected)).strip()
    sentence_break = re.search(r"[.!?]\s+([A-Z0-9].*)$", overlap)
    if sentence_break and count_tokens(sentence_break.group(1)) >= MIN_OVERLAP_TOKENS:
        return sentence_break.group(1).strip()
    return overlap


def _split_oversized_text(text: str, max_tokens: int) -> list[str]:
    if count_tokens(text) <= max_tokens:
        return [text]

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=max_tokens,
        chunk_overlap=min(TARGET_OVERLAP_TOKENS, max(0, max_tokens // 5)),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [seg.strip() for seg in splitter.split_text(text) if seg.strip()]


def chunk_document_blocks(blocks: list[Block]) -> list[Chunk]:
    if not blocks:
        return []

    doc_id = str(blocks[0]["doc_id"])
    source_file = str(blocks[0]["source_file"])

    chunks: list[Chunk] = []
    section_stack: list[tuple[int, str]] = []
    current_section_path = ""

    buf_texts: list[str] = []
    buf_pages: list[int] = []
    buf_tokens = 0
    prev_chunk_in_section_text = ""
    chunk_counters_by_page: dict[int, int] = {}

    def emit_chunk(carry_overlap: bool) -> None:
        nonlocal buf_texts, buf_pages, buf_tokens, prev_chunk_in_section_text
        if not buf_texts:
            return

        body = "\n\n".join(buf_texts).strip()
        if not body:
            buf_texts, buf_pages, buf_tokens = [], [], 0
            return

        page_start = min(buf_pages)
        page_end = max(buf_pages)
        next_idx = chunk_counters_by_page.get(page_start, 0) + 1
        chunk_counters_by_page[page_start] = next_idx
        chunk_id = f"{doc_id}_p{page_start:02d}_c{next_idx:02d}"

        chunks.append(
            {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "source_file": source_file,
                "page_start": page_start,
                "page_end": page_end,
                "section_path": current_section_path,
                "text": body,
            }
        )

        last_page = buf_pages[-1]
        buf_texts, buf_pages, buf_tokens = [], [], 0

        if carry_overlap:
            prev_chunk_in_section_text = body
            overlap = _extract_overlap_tail(prev_chunk_in_section_text)
            if overlap:
                buf_texts.append(overlap)
                buf_pages.append(last_page)
                buf_tokens = count_tokens(overlap)
        else:
            prev_chunk_in_section_text = ""

    for block in blocks:
        block_type = str(block.get("block_type", "paragraph"))
        page_num = int(block.get("page_num", 1))
        raw_text = str(block.get("text", "")).strip()
        block_heading = str(block.get("section_heading", "")).strip()

        if block_type == "heading":
            emit_chunk(carry_overlap=False)
            section_stack = _update_section_stack(section_stack, block, raw_text)
            current_section_path = _format_section_path(section_stack, raw_text)
            buf_texts.append(raw_text)
            buf_pages.append(page_num)
            buf_tokens += count_tokens(raw_text)
            continue

        inferred_path = _format_section_path(section_stack, block_heading)
        if (
            block_heading
            and not section_stack
            and inferred_path != current_section_path
        ):
            emit_chunk(carry_overlap=False)
            current_section_path = inferred_path

        if not raw_text:
            continue

        if block_type == "table":
            t_tokens = count_tokens(raw_text)
            if buf_texts and buf_tokens + t_tokens > MAX_CHUNK_TOKENS:
                emit_chunk(carry_overlap=True)
            buf_texts.append(raw_text)
            buf_pages.append(page_num)
            buf_tokens += t_tokens
            if buf_tokens >= TARGET_CHUNK_TOKENS:
                emit_chunk(carry_overlap=True)
            continue

        segments = _split_oversized_text(
            raw_text, MAX_CHUNK_TOKENS - MIN_OVERLAP_TOKENS
        )
        for seg in segments:
            seg_tokens = count_tokens(seg)
            if buf_texts and buf_tokens + seg_tokens > MAX_CHUNK_TOKENS:
                emit_chunk(carry_overlap=True)
            buf_texts.append(seg)
            buf_pages.append(page_num)
            buf_tokens += seg_tokens

            if buf_tokens >= TARGET_CHUNK_TOKENS:
                emit_chunk(carry_overlap=True)

    emit_chunk(carry_overlap=False)
    return chunks


def chunk_blocks_file(
    input_file: str | Path = "data/parsed/blocks.jsonl",
    output_file: str | Path = "data/parsed/chunks.jsonl",
) -> list[Chunk]:
    input_path = Path(input_file)
    output_path = Path(output_file)
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    blocks_by_doc: dict[str, list[Block]] = {}
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            block = json.loads(line)
            blocks_by_doc.setdefault(str(block["doc_id"]), []).append(block)

    all_chunks: list[Chunk] = []
    for doc_blocks in blocks_by_doc.values():
        all_chunks.extend(chunk_document_blocks(doc_blocks))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for chunk in all_chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    return all_chunks


def inspect_random_chunks(
    chunks: list[Chunk],
    sample_size: int = 12,
    seed: int = 42,
) -> None:
    if not chunks:
        print("No chunks generated.")
        return

    rng = random.Random(seed)
    sample = rng.sample(chunks, min(sample_size, len(chunks)))
    print(f"Total chunks: {len(chunks)} | Showing {len(sample)} random chunks:\n")
    for idx, chunk in enumerate(sample, start=1):
        tok = count_tokens(chunk["text"])
        print(
            f"[{idx}] {chunk['chunk_id']} | {chunk['source_file']} "
            f"(p.{chunk['page_start']}–{chunk['page_end']}) | ~{tok} tokens"
        )
        print(f"    section_path: {chunk['section_path'] or '(root)'}")
        preview = chunk["text"].replace("\n", " ")[:240]
        print(f"    text: {preview}{'...' if len(chunk['text']) > 240 else ''}\n")


def main(
    input_dir: str | Path = "data/raw_docs",
    blocks_output_file: str | Path = "data/parsed/blocks.jsonl",
    chunks_output_file: str | Path = "data/parsed/chunks.jsonl",
    markdown_output_dir: str | Path | None = "data/parsed/markdown",
) -> list[Chunk]:
    blocks = ingest_documents(
        input_dir,
        blocks_output_file,
        markdown_output_dir=markdown_output_dir,
    )
    print(f"Ingested {len(blocks)} blocks")
    chunks = chunk_blocks_file(blocks_output_file, chunks_output_file)
    inspect_random_chunks(chunks, sample_size=12)
    return chunks


if __name__ == "__main__":
    main()
