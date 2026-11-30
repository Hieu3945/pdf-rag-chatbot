"""Read a PDF page by page and split the text into overlapping chunks.

Why chunks? An LLM prompt can only hold a limited amount of text, and search works
best on short, focused passages. Each chunk keeps the file name and page number,
so every answer can later cite `[file, page X]`.

Chunks never cross a page boundary: a chunk always belongs to exactly one page,
which keeps citations exact.

Try it:
    python -m src.ingest tests/data/sample.pdf
"""

from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path
from typing import TypedDict

from pypdf import PdfReader

DEFAULT_CHUNK_SIZE = 800  # characters, roughly 150-200 English words
DEFAULT_OVERLAP = 150  # characters shared by two neighbouring chunks


class Page(TypedDict):
    """The text of one PDF page. `page` is 1-based, like in a PDF viewer."""

    page: int
    text: str


class Chunk(TypedDict):
    """A piece of a page, ready to be embedded and stored."""

    text: str
    source: str  # file name, e.g. "manual.pdf"
    page: int  # 1-based page number
    chunk_index: int  # position of the chunk inside its page: 0, 1, 2, ...


def clean_text(text: str) -> str:
    """Normalise extracted text so the same words always look the same.

    - NFC normalisation: Vietnamese accents can be stored as one character ("ế") or as a
      letter plus combining marks; NFC turns both into the same form.
    - Collapse all runs of spaces, tabs and line breaks into a single space.
    """
    text = unicodedata.normalize("NFC", text).replace("\x00", "")
    return " ".join(text.split())


def load_pdf(path: str | Path) -> list[Page]:
    """Return the cleaned text of every page that has text.

    Pages without a text layer (blank pages, scanned images) are skipped.
    Scanned PDFs would need OCR, which this project does not do.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(path)
    pages: list[Page] = []
    for number, pdf_page in enumerate(reader.pages, start=1):
        text = clean_text(pdf_page.extract_text() or "")
        if text:
            pages.append({"page": number, "text": text})
    return pages


def chunk_text(
    text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP
) -> list[str]:
    """Split text into chunks of at most `chunk_size` characters.

    Neighbouring chunks share up to `overlap` characters, so a sentence that falls on
    a border is still complete in at least one chunk. Chunks end and start on spaces
    when possible, so words are not cut in half.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        if text[start] == " ":  # never waste the first character of a chunk on a space
            start += 1
            continue

        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Move the end back to the last space so the last word stays whole.
            space = text.rfind(" ", start, end + 1)
            if space > start:
                end = space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break

        # Step back by `overlap` characters, but always move forward overall.
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        # Start the next chunk at the beginning of a word.
        space = text.find(" ", next_start, end)
        if next_start > 0 and text[next_start - 1] != " " and space != -1:
            next_start = space + 1
        start = next_start
    return chunks


def chunk_pages(
    pages: list[Page],
    source: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Chunk every page separately and attach the source file and page number."""
    chunks: list[Chunk] = []
    for page in pages:
        for index, text in enumerate(chunk_text(page["text"], chunk_size, overlap)):
            chunks.append(
                {"text": text, "source": source, "page": page["page"], "chunk_index": index}
            )
    return chunks


def ingest_pdf(
    path: str | Path, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP
) -> list[Chunk]:
    """Load a PDF and return its chunks. The file name is used as the source."""
    path = Path(path)
    return chunk_pages(load_pdf(path), source=path.name, chunk_size=chunk_size, overlap=overlap)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point: print a short summary of how a PDF is chunked."""
    parser = argparse.ArgumentParser(description="Split a PDF into chunks and preview them.")
    parser.add_argument("pdf", help="path to a PDF file")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--show", type=int, default=3, help="number of chunks to preview")
    args = parser.parse_args(argv)
    if not 0 <= args.overlap < args.chunk_size:
        parser.error("--overlap must be >= 0 and smaller than --chunk-size")

    path = Path(args.pdf)
    pages = load_pdf(path)
    chunks = chunk_pages(pages, path.name, args.chunk_size, args.overlap)
    print(f"{path.name}: {len(pages)} pages with text -> {len(chunks)} chunks")
    if not pages:
        print("No text found. The PDF may contain scanned images only (needs OCR).")

    for chunk in chunks[: args.show]:
        text = chunk["text"]
        preview = text if len(text) <= 120 else text[:120] + "..."
        print(f"\n[{chunk['source']}, page {chunk['page']}, chunk {chunk['chunk_index']}]")
        print(f"{len(text)} chars: {preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
