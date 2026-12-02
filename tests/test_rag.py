"""Tests for src/rag.py.

A real ChromaDB store in a temporary folder is filled with a fake embedder, and the LLM is
replaced by a fake that records the prompt and returns a canned reply. No network, model
download or API key is needed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src import llm, rag
from src.ingest import ingest_pdf
from src.rag import Citation, answer_question, build_prompt, extract_citations, guess_language
from src.store import Hit, VectorStore
from tests.test_store import MANUAL, SAMPLE_PDF, FakeEmbedder, make_chunk


class FakeLLM:
    """Stands in for ask_llm: remembers every prompt and returns `reply`."""

    def __init__(self, reply: str = "") -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


def make_hit(text: str, source: str = "manual.pdf", page: int = 1) -> Hit:
    return {"text": text, "source": source, "page": page, "chunk_index": 0, "score": 0.9}


@pytest.fixture
def db(tmp_path: Path) -> VectorStore:
    store = VectorStore(tmp_path / "db", embedder=FakeEmbedder())
    store.add_chunks(MANUAL)
    return store


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("How long is the warranty?", "en"),
        ("Bảo hành bao lâu?", "vi"),
        ("Có nên để máy gần nước không?", "vi"),
        ("Is the café open?", "en"),  # é alone does not mean Vietnamese
        ("Bảo hành", "vi"),  # decomposed accents (letter + combining mark)
    ],
)
def test_guess_language(text: str, expected: str) -> None:
    assert guess_language(text) == expected


def test_build_prompt_contains_rules_context_and_question() -> None:
    hits = [make_hit("Two-year warranty.", page=1), make_hit("Clean monthly.", "b.pdf", 7)]

    prompt = build_prompt("  How long is the warranty?  ", hits)

    assert "ONLY the information in the context" in prompt
    assert "same language as the question" in prompt
    assert "[manual.pdf, page 1]\nTwo-year warranty." in prompt
    assert "[b.pdf, page 7]\nClean monthly." in prompt
    assert prompt.rstrip().endswith("Question: How long is the warranty?\n\nAnswer:")
    assert rag.MESSAGES["en"]["not_found"] in prompt


def test_build_prompt_uses_vietnamese_not_found_message() -> None:
    prompt = build_prompt("Bảo hành bao lâu?", [make_hit("Two-year warranty.")])
    assert rag.MESSAGES["vi"]["not_found"] in prompt


def test_build_prompt_keeps_braces_in_documents() -> None:
    # str.format() must not choke on "{" or "}" inside the PDF text or the question.
    prompt = build_prompt("What is {x}?", [make_hit('JSON looks like {"a": 1}.')])
    assert '{"a": 1}' in prompt
    assert "What is {x}?" in prompt


def test_extract_citations_finds_unique_citations_in_order() -> None:
    text = (
        "Two years [manual.pdf, page 1]. Clean it [manual.pdf, Page 2] and "
        "again [manual.pdf, page 1]. Xem [hướng dẫn.pdf, trang 3]."
    )

    assert extract_citations(text) == [
        Citation("manual.pdf", 1),
        Citation("manual.pdf", 2),
        Citation("hướng dẫn.pdf", 3),
    ]


def test_extract_citations_ignores_other_brackets() -> None:
    assert extract_citations("See [1] and [note] and [a.pdf, page x].") == []


def test_answer_question_sends_retrieved_chunks_and_returns_valid_citations(
    db: VectorStore,
) -> None:
    fake = FakeLLM("The warranty is two years [manual.pdf, page 1]. See [other.pdf, page 9].")

    result = answer_question("How long is the warranty period?", db, k=2, ask=fake)

    assert result["answer"].startswith("The warranty is two years")
    assert len(result["hits"]) == 2
    assert result["hits"][0]["page"] == 1  # best chunk first
    # The prompt sent to the LLM contains the best chunk under its citation header.
    assert f"[manual.pdf, page 1]\n{MANUAL[0]['text']}" in fake.prompts[0]
    # other.pdf was never retrieved, so that citation is dropped as invented.
    assert result["citations"] == [Citation("manual.pdf", 1)]


def test_answer_question_without_documents_does_not_call_llm(tmp_path: Path) -> None:
    empty = VectorStore(tmp_path / "db", embedder=FakeEmbedder())
    fake = FakeLLM("should not be used")

    result = answer_question("Bảo hành bao lâu?", empty, ask=fake)

    assert result == {"answer": rag.MESSAGES["vi"]["no_documents"], "hits": [], "citations": []}
    assert fake.prompts == []


def test_answer_question_can_be_limited_to_one_source(db: VectorStore) -> None:
    db.add_chunks([make_chunk("The warranty is five years.", source="other.pdf")])
    fake = FakeLLM("Five years [other.pdf, page 1].")

    result = answer_question("warranty", db, k=4, source="other.pdf", ask=fake)

    assert {hit["source"] for hit in result["hits"]} == {"other.pdf"}
    assert "[manual.pdf, page 1]\n" not in fake.prompts[0]


def test_answer_question_replaces_empty_llm_reply(db: VectorStore) -> None:
    result = answer_question("warranty", db, ask=FakeLLM("   "))

    assert result["answer"] == rag.MESSAGES["en"]["empty_reply"]
    assert result["citations"] == []


def test_answer_question_rejects_blank_question(db: VectorStore) -> None:
    with pytest.raises(ValueError, match="empty"):
        answer_question("   ", db, ask=FakeLLM())


def test_answer_question_uses_ask_llm_by_default(
    db: VectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeLLM("Two years [manual.pdf, page 1].")
    monkeypatch.setattr(llm, "ask_llm", fake)

    result = answer_question("warranty", db)

    assert len(fake.prompts) == 1
    assert result["citations"] == [Citation("manual.pdf", 1)]


@pytest.fixture
def cli_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make the CLI use a fake embedder, a temporary database with sample.pdf and a fake LLM."""
    monkeypatch.setattr(rag, "VectorStore", lambda path: VectorStore(path, FakeEmbedder()))
    monkeypatch.setattr(llm, "ask_llm", FakeLLM("It has a 2-year warranty [sample.pdf, page 1]."))
    db_path = tmp_path / "db"
    VectorStore(db_path, FakeEmbedder()).add_chunks(ingest_pdf(SAMPLE_PDF))
    return ["--db", str(db_path)]


def test_cli_prints_answer_and_marks_cited_chunks(
    cli_db: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert rag.main([*cli_db, "2-year limited warranty", "-k", "2"]) == 0

    out = capsys.readouterr().out
    assert "It has a 2-year warranty [sample.pdf, page 1]." in out
    assert " * [sample.pdf, page 1]" in out
    assert "   [sample.pdf, page 3]" in out


def test_cli_show_prompt(cli_db: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    rag.main([*cli_db, "warranty", "--show-prompt"])
    assert "Question: warranty" in capsys.readouterr().out


def test_cli_rejects_bad_k(cli_db: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        rag.main([*cli_db, "warranty", "-k", "0"])

    assert exc.value.code == 2
    assert "-k must be at least 1" in capsys.readouterr().err
