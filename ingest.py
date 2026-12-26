"""Load, chunk, and index PDF, text, and Markdown documents."""

from __future__ import annotations

import argparse
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from config import CHUNK_OVERLAP, CHUNK_SIZE, DOCUMENTS_DIR
from rag import ChromaVectorStore, RetrievedChunk, make_chunk_id


TOKEN_PATTERN = re.compile(r"\S+")


@dataclass(frozen=True)
class DocumentPage:
    source: str
    page_number: int | None
    text: str
    source_hash: str


@dataclass(frozen=True)
class DocumentChunk:
    source: str
    page_number: int | None
    text: str
    chunk_id: str
    source_hash: str


def _normalized_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
    return text.strip()


def _text_pages(path: Path, source: str, source_hash: str) -> list[DocumentPage]:
    text = _normalized_text(path.read_text(encoding="utf-8-sig"))
    return [DocumentPage(source, None, text, source_hash)] if text else []


def _pdf_pages(path: Path, source: str, source_hash: str) -> list[DocumentPage]:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:
        raise RuntimeError("PyPDF is not installed. Install requirements.txt first.") from exc

    try:
        reader = PdfReader(str(path))
        pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = _normalized_text(page.extract_text() or "")
            if text:
                pages.append(DocumentPage(source, page_number, text, source_hash))
        return pages
    except (OSError, PdfReadError, ValueError) as exc:
        raise RuntimeError(f"invalid or unreadable PDF: {exc}") from exc


def load_documents(documents_dir: Path | str = DOCUMENTS_DIR) -> tuple[list[DocumentPage], list[str]]:
    """Read supported files; return extracted pages and any per-file errors."""
    root = Path(documents_dir)
    if not root.exists():
        return [], [f"Document directory does not exist: {root}"]
    if not root.is_dir():
        return [], [f"Document path is not a directory: {root}"]

    pages: list[DocumentPage] = []
    errors: list[str] = []
    supported = {".pdf", ".txt", ".md", ".markdown"}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        try:
            source = path.relative_to(root).as_posix()
            source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            extracted = (
                _pdf_pages(path, source, source_hash)
                if path.suffix.lower() == ".pdf"
                else _text_pages(path, source, source_hash)
            )
            if not extracted:
                errors.append(f"Skipped empty document: {path.name}")
            pages.extend(extracted)
        except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
            errors.append(f"Could not read {path.name}: {exc}")
    return pages, errors


def _token_spans(text: str) -> list[re.Match[str]]:
    return list(TOKEN_PATTERN.finditer(text))


def _chunk_page(
    page: DocumentPage,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    tokens = _token_spans(page.text)
    if not tokens:
        return []
    chunks: list[DocumentChunk] = []
    start = 0
    while start < len(tokens):
        limit = min(start + chunk_size, len(tokens))
        end = limit
        if limit < len(tokens):
            minimum_boundary = start + max(1, int(chunk_size * 0.65))
            for candidate in range(minimum_boundary, limit):
                current = tokens[candidate - 1]
                following = tokens[candidate]
                between = page.text[current.end() : following.start()]
                if current.group().endswith((".", "!", "?")) or "\n\n" in between:
                    end = candidate
        text = page.text[tokens[start].start() : tokens[end - 1].end()].strip()
        index = len(chunks)
        chunks.append(
            DocumentChunk(
                source=page.source,
                page_number=page.page_number,
                text=text,
                chunk_id=make_chunk_id(page.source, page.page_number, index, text),
                source_hash=page.source_hash,
            )
        )
        if end == len(tokens):
            break
        start = max(start + 1, end - overlap)
    return chunks


def chunk_documents(
    pages: Sequence[DocumentPage],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Split pages into bounded, overlapping chunks near sentence boundaries."""
    chunks: list[DocumentChunk] = []
    for page in pages:
        chunks.extend(_chunk_page(page, chunk_size=chunk_size, overlap=overlap))
    return chunks


def ingest_documents(rebuild: bool = False) -> tuple[ChromaVectorStore, int, list[str]]:
    pages, errors = load_documents()
    if not pages:
        detail = "\n".join(errors) if errors else "No supported non-empty files were found."
        raise RuntimeError(f"No readable document content to index.\n{detail}")

    chunks = chunk_documents(pages)
    store = ChromaVectorStore(rebuild=rebuild)
    stored = store.add_documents(chunks)
    document_count = len({page.source for page in pages})
    print(
        f"Loaded {document_count} document(s), extracted {len(pages)} non-empty "
        f"page(s), and created {len(chunks)} chunk(s)."
    )
    print(f"Stored {stored} new/updated chunk(s); index currently contains {store.count}.")
    print("\nSample chunks:")
    for chunk in chunks[:3]:
        print(f"\n[{chunk.source}, page {chunk.page_number or 'N/A'}] {chunk.text[:350]}")
    return store, stored, errors


def print_retrieval_results(results: Sequence[RetrievedChunk]) -> None:
    if not results:
        print("No matching chunks found. The vector index may be empty.")
        return
    for rank, chunk in enumerate(results, start=1):
        page = chunk.page_number if chunk.page_number is not None else "N/A"
        print(
            f"\n{rank}. {chunk.source} | page {page} | "
            f"cosine similarity {chunk.similarity:.4f}\n{chunk.text}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate the vector collection.",
    )
    parser.add_argument(
        "--inspect",
        metavar="QUESTION",
        help="Print retrieved chunks for QUESTION before any answer generation.",
    )
    args = parser.parse_args()

    store, _, errors = ingest_documents(rebuild=args.rebuild)
    for error in errors:
        print(f"WARNING: {error}")
    if args.inspect:
        print_retrieval_results(store.retrieve(args.inspect))


if __name__ == "__main__":
    main()
