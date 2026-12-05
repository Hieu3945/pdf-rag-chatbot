"""Tests for app.py.

The plain functions are tested directly with a real ChromaDB store in a temporary folder,
a fake embedder and a fake LLM. The Gradio app itself is only built (not launched), to
check that every component and event is wired without errors.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import gradio as gr
import pytest

import app
from src import llm
from src.rag import Citation, RagAnswer
from src.store import VectorStore
from tests.test_rag import FakeLLM, make_hit
from tests.test_store import MANUAL, SAMPLE_PDF, FakeEmbedder


@pytest.fixture
def empty_store(tmp_path: Path) -> VectorStore:
    return VectorStore(tmp_path / "db", embedder=FakeEmbedder())


@pytest.fixture
def manual_store(empty_store: VectorStore) -> VectorStore:
    empty_store.add_chunks(MANUAL)
    return empty_store


def test_add_pdfs_adds_each_file_and_reports_problems(
    empty_store: VectorStore, tmp_path: Path
) -> None:
    second = tmp_path / "second copy.pdf"
    shutil.copy(SAMPLE_PDF, second)
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"this is not really a PDF")
    notes = tmp_path / "notes.txt"
    notes.write_text("hello")

    status = app.add_pdfs([str(SAMPLE_PDF), str(second), str(broken), str(notes)], empty_store)

    assert "✅ **sample.pdf**: 2 chunks added" in status
    assert "✅ **second copy.pdf**: 2 chunks added" in status
    assert "❌ **broken.pdf**: could not read the file" in status
    assert "❌ **notes.txt**: not a PDF file" in status
    assert empty_store.list_sources() == {"second copy.pdf": 2, "sample.pdf": 2}


def test_add_pdfs_twice_replaces_old_chunks(empty_store: VectorStore) -> None:
    app.add_pdfs([str(SAMPLE_PDF)], empty_store)
    app.add_pdfs([str(SAMPLE_PDF)], empty_store)

    assert empty_store.count() == 2


def test_add_pdfs_without_files(empty_store: VectorStore) -> None:
    assert app.add_pdfs([], empty_store) == "No files received."


def test_documents_markdown_and_choices(empty_store: VectorStore) -> None:
    assert "No documents yet" in app.documents_markdown(empty_store)
    assert app.document_choices(empty_store) == [app.ALL_DOCUMENTS]

    empty_store.add_chunks(MANUAL)

    assert app.documents_markdown(empty_store) == "- **manual.pdf** (3 chunks)"
    assert app.document_choices(empty_store) == [app.ALL_DOCUMENTS, "manual.pdf"]


def test_shorten_cuts_at_a_word_boundary() -> None:
    assert app.shorten("short text", limit=50) == "short text"
    assert app.shorten("one two three four", limit=10) == "one two ..."


def test_format_sources_marks_cited_chunks() -> None:
    result: RagAnswer = {
        "answer": "Two years [manual.pdf, page 1].",
        "hits": [make_hit("Two-year warranty.", page=1), make_hit("Clean monthly.", page=2)],
        "citations": [Citation("manual.pdf", 1)],
    }

    text = app.format_sources(result)

    assert "**1. [manual.pdf, page 1]** score 0.90 · ✅ cited\n\n> Two-year warranty." in text
    assert "**2. [manual.pdf, page 2]** score 0.90\n\n> Clean monthly." in text


def test_format_sources_without_hits() -> None:
    assert "No sources" in app.format_sources({"answer": "x", "hits": [], "citations": []})


def test_ask_question_returns_answer_and_sources(manual_store: VectorStore) -> None:
    fake = FakeLLM("The warranty is two years [manual.pdf, page 1].")

    answer, sources = app.ask_question(
        "How long is the warranty period?", app.ALL_DOCUMENTS, manual_store, ask=fake
    )

    assert answer == "The warranty is two years [manual.pdf, page 1]."
    assert "[manual.pdf, page 1]** score" in sources
    assert "✅ cited" in sources
    assert len(fake.prompts) == 1


def test_ask_question_searches_only_the_selected_document(manual_store: VectorStore) -> None:
    fake = FakeLLM("Not in this file.")

    answer, sources = app.ask_question("warranty", "other.pdf", manual_store, ask=fake)

    # other.pdf is not stored, so nothing is retrieved and the LLM is never called.
    assert "upload a PDF" in answer
    assert fake.prompts == []
    assert "No sources" in sources


def test_ask_question_explains_a_missing_api_key(manual_store: VectorStore) -> None:
    def no_key(prompt: str) -> str:
        raise llm.MissingApiKeyError("GEMINI_API_KEY is not set.")

    answer, sources = app.ask_question("warranty", None, manual_store, ask=no_key)

    assert answer == app.NO_API_KEY_MESSAGE
    assert sources == ""


def test_ask_question_turns_llm_errors_into_a_message(manual_store: VectorStore) -> None:
    def broken(prompt: str) -> str:
        raise ConnectionError("network is down")

    answer, _ = app.ask_question("warranty", None, manual_store, ask=broken)

    assert answer == "Sorry, something went wrong while answering: network is down"


def test_privacy_note_only_on_hugging_face_spaces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPACE_ID", raising=False)
    assert not app.running_on_spaces()
    assert app.intro_markdown(public_demo=False) == app.INTRO

    monkeypatch.setenv("SPACE_ID", "someone/pdf-rag-chatbot")
    assert app.running_on_spaces()
    assert app.intro_markdown(public_demo=True).endswith(app.PUBLIC_DEMO_NOTE)


def test_build_demo_creates_the_app(manual_store: VectorStore) -> None:
    demo = app.build_demo(manual_store)

    assert isinstance(demo, gr.Blocks)
    assert demo.title == "PDF Q&A Chatbot"
