from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterator

from pypdf import PdfReader

Block = dict[str, str | int]


def _doc_id(source_file: Path) -> str:
    return source_file.stem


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


def _normalized_line(line: str) -> str:
    return " ".join(line.split())


def _remove_repeating_page_margins(page_texts: list[str]) -> list[str]:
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
                if normalized:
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


def _blocks_for_page(source_file: Path, page_num: int, text: str) -> Iterator[Block]:
    doc_id = _doc_id(source_file)
    section_heading: str | None = None
    paragraph_lines: list[str] = []
    table_lines: list[str] = []

    def flush_paragraph() -> Iterator[Block]:
        nonlocal paragraph_lines
        if paragraph_lines:
            yield {
                "doc_id": doc_id,
                "source_file": source_file.name,
                "page_num": page_num,
                "section_heading": section_heading or "",
                "block_type": "paragraph",
                "text": " ".join(line.strip() for line in paragraph_lines).strip(),
            }
            paragraph_lines = []

    def flush_table() -> Iterator[Block]:
        nonlocal table_lines
        if table_lines:
            yield {
                "doc_id": doc_id,
                "source_file": source_file.name,
                "page_num": page_num,
                "section_heading": section_heading or "",
                "block_type": "table",
                "text": "\n".join(table_lines),
            }
            table_lines = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            yield from flush_paragraph()
            continue

        if _is_table_line(line):
            yield from flush_paragraph()
            table_lines.append(line)
        elif _is_heading(line):
            yield from flush_paragraph()
            yield from flush_table()
            section_heading = line
            yield {
                "doc_id": doc_id,
                "source_file": source_file.name,
                "page_num": page_num,
                "section_heading": section_heading,
                "block_type": "heading",
                "text": line,
            }
        elif _is_list_item(line):
            yield from flush_paragraph()
            yield from flush_table()
            yield {
                "doc_id": doc_id,
                "source_file": source_file.name,
                "page_num": page_num,
                "section_heading": section_heading or "",
                "block_type": "list",
                "text": line,
            }
        else:
            yield from flush_table()
            paragraph_lines.append(line)

    yield from flush_paragraph()
    yield from flush_table()


def extract_pdf(source_file: Path) -> list[Block]:
    reader = PdfReader(source_file)
    page_texts = [page.extract_text() or "" for page in reader.pages]
    page_texts = _remove_repeating_page_margins(page_texts)
    blocks: list[Block] = []
    for page_num, text in enumerate(page_texts, start=1):
        blocks.extend(_blocks_for_page(source_file, page_num, text))
    return blocks


def extract_csv(source_file: Path) -> list[Block]:
    doc_id = _doc_id(source_file)
    with source_file.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    if not rows:
        return []

    if reader.fieldnames:
        header = " | ".join(reader.fieldnames)
        table_rows = [header]
        table_rows.extend(
            " | ".join(str(row.get(field, "")) for field in reader.fieldnames)
            for row in rows
        )
        text = "\n".join(table_rows)
    else:
        text = ""

    return [
        {
            "doc_id": doc_id,
            "source_file": source_file.name,
            "page_num": 1,
            "section_heading": "",
            "block_type": "table",
            "text": text,
        }
    ]


def extract_document(source_file: str | Path) -> list[Block]:
    path = Path(source_file)
    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix == ".csv":
        return extract_csv(path)
    raise ValueError(f"Unsupported document type: {suffix}")


def ingest_documents(
    input_dir: str | Path,
    output_file: str | Path,
) -> list[Block]:
    input_path = Path(input_dir)
    output_path = Path(output_file)
    if not input_path.is_dir():
        raise NotADirectoryError(input_path)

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
        blocks.extend(extract_document(source_file))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for block in blocks:
            handle.write(json.dumps(block, ensure_ascii=False) + "\n")
    return blocks


def main(
    input_dir: str | Path = "data/raw_docs",
    output_file: str | Path = "data/parsed/blocks.jsonl",
) -> list[Block]:
    blocks = ingest_documents(input_dir, output_file)
    print(f"Ingested {len(blocks)} blocks")
    return blocks


if __name__ == "__main__":
    main()
