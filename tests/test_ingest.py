"""Tests for src/ingest.py. They use the small tests/data/sample.pdf, no network needed."""

from __future__ import annotations

import unicodedata
from itertools import pairwise
from pathlib import Path

import pytest

from src.ingest import chunk_pages, chunk_text, clean_text, ingest_pdf, load_pdf, main

SAMPLE_PDF = Path(__file__).parent / "data" / "sample.pdf"

# 60 numbered words, so it is easy to check that nothing is lost or cut.
LONG_TEXT = " ".join(f"word{i}" for i in range(60))


def test_clean_text_collapses_whitespace() -> None:
    assert clean_text("  Hello \n\n world\t again  ") == "Hello world again"


def test_clean_text_normalises_vietnamese_accents() -> None:
    decomposed = unicodedata.normalize("NFD", "Tiếng Việt")
    assert decomposed != "Tiếng Việt"  # different code points before cleaning
    assert clean_text(decomposed) == "Tiếng Việt"


def test_short_text_is_one_chunk() -> None:
    assert chunk_text("A short page.", chunk_size=100, overlap=10) == ["A short page."]


def test_empty_text_has_no_chunks() -> None:
    assert chunk_text("", chunk_size=100, overlap=10) == []


def test_chunks_respect_size_and_keep_every_word() -> None:
    chunks = chunk_text(LONG_TEXT, chunk_size=50, overlap=15)

    assert len(chunks) > 1
    assert all(len(c) <= 50 for c in chunks)
    words_in_chunks = {w for c in chunks for w in c.split()}
    assert words_in_chunks == set(LONG_TEXT.split())  # nothing lost, no half words


def test_neighbouring_chunks_overlap() -> None:
    chunks = chunk_text(LONG_TEXT, chunk_size=50, overlap=15)

    for first, second in pairwise(chunks):
        last_word = first.split()[-1]
        assert last_word in second.split()


def test_zero_overlap_gives_disjoint_chunks() -> None:
    chunks = chunk_text(LONG_TEXT, chunk_size=50, overlap=0)

    all_words = [w for c in chunks for w in c.split()]
    assert all_words == LONG_TEXT.split()


def test_very_long_word_is_cut_instead_of_looping_forever() -> None:
    chunks = chunk_text("x" * 25, chunk_size=10, overlap=3)

    assert all(len(c) <= 10 for c in chunks)
    assert chunks[0] == "x" * 10


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_settings_raise(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text(LONG_TEXT, chunk_size=size, overlap=overlap)


def test_chunk_pages_keeps_source_and_page() -> None:
    pages = [{"page": 1, "text": LONG_TEXT}, {"page": 3, "text": "Last page."}]

    chunks = chunk_pages(pages, source="doc.pdf", chunk_size=50, overlap=10)

    assert {c["source"] for c in chunks} == {"doc.pdf"}
    assert chunks[0]["page"] == 1 and chunks[0]["chunk_index"] == 0
    assert chunks[1]["chunk_index"] == 1
    assert chunks[-1] == {"text": "Last page.", "source": "doc.pdf", "page": 3, "chunk_index": 0}


def test_load_pdf_reads_pages_and_skips_blank_ones() -> None:
    pages = load_pdf(SAMPLE_PDF)

    assert [p["page"] for p in pages] == [1, 3]  # page 2 is blank
    assert "2-year limited warranty" in pages[0]["text"]
    assert "Rút phích cắm điện" in pages[1]["text"]


def test_load_pdf_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_pdf("does/not/exist.pdf")


def test_ingest_pdf_uses_file_name_as_source() -> None:
    chunks = ingest_pdf(SAMPLE_PDF, chunk_size=100, overlap=20)

    assert chunks
    assert {c["source"] for c in chunks} == {"sample.pdf"}
    assert {c["page"] for c in chunks} == {1, 3}


def test_cli_prints_summary(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(SAMPLE_PDF), "--chunk-size", "100", "--overlap", "20", "--show", "1"]) == 0

    out = capsys.readouterr().out
    assert "sample.pdf: 2 pages with text" in out
    assert "[sample.pdf, page 1, chunk 0]" in out


def test_cli_rejects_overlap_bigger_than_chunk_size(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main([str(SAMPLE_PDF), "--chunk-size", "100", "--overlap", "150"])

    assert exc.value.code == 2  # argparse's "bad arguments" exit code
    assert "--overlap must be" in capsys.readouterr().err
