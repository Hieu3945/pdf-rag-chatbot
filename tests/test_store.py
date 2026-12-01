"""Tests for src/store.py.

They use a real ChromaDB database in a temporary folder, but a tiny fake embedder instead of
the sentence-transformers model, so no model download, GPU or network is needed.
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from src import store
from src.ingest import Chunk
from src.store import SentenceTransformerEmbedder, VectorStore, chunk_id

SAMPLE_PDF = Path(__file__).parent / "data" / "sample.pdf"
DIMENSIONS = 64


class FakeEmbedder:
    """Bag-of-words embedder: texts that share words get similar vectors.

    Each word is hashed to one of 64 positions, so the result is deterministic and
    good enough to check that search ranks the right chunk first.
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for word in re.findall(r"\w+", text.lower()):
            position = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
            vector[position] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


def make_chunk(text: str, source: str = "manual.pdf", page: int = 1, index: int = 0) -> Chunk:
    return {"text": text, "source": source, "page": page, "chunk_index": index}


MANUAL = [
    make_chunk("The warranty period is two years from the date of purchase.", page=1),
    make_chunk("Clean the filter every month with warm water.", page=2),
    make_chunk("Unplug the device before cleaning or repairing it.", page=3),
]


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def db(tmp_path: Path, embedder: FakeEmbedder) -> VectorStore:
    return VectorStore(tmp_path / "db", embedder=embedder)


def test_chunk_id_is_stable_and_readable() -> None:
    assert chunk_id(make_chunk("x", "a.pdf", page=12, index=3)) == "a.pdf::p12::c3"


def test_new_store_is_empty(db: VectorStore) -> None:
    assert db.count() == 0
    assert db.list_sources() == {}
    assert db.search("anything") == []


def test_add_chunks_and_list_sources(db: VectorStore) -> None:
    assert db.add_chunks(MANUAL) == 3
    assert db.add_chunks([make_chunk("Hello", source="other.pdf")]) == 1

    assert db.count() == 4
    assert db.list_sources() == {"manual.pdf": 3, "other.pdf": 1}


def test_add_empty_list_does_nothing(db: VectorStore, embedder: FakeEmbedder) -> None:
    assert db.add_chunks([]) == 0
    assert embedder.calls == []  # the model is not even called


def test_search_returns_best_match_first_with_metadata(db: VectorStore) -> None:
    db.add_chunks(MANUAL)

    hits = db.search("How long is the warranty period?", k=2)

    assert len(hits) == 2
    best = hits[0]
    assert best["text"] == MANUAL[0]["text"]
    assert (best["source"], best["page"], best["chunk_index"]) == ("manual.pdf", 1, 0)
    assert 0 < best["score"] <= 1
    assert best["score"] >= hits[1]["score"]  # sorted best first


def test_search_k_larger_than_store_returns_everything(db: VectorStore) -> None:
    db.add_chunks(MANUAL)
    assert len(db.search("cleaning", k=10)) == 3


def test_search_blank_query_returns_nothing(db: VectorStore) -> None:
    db.add_chunks(MANUAL)
    assert db.search("   ") == []


def test_search_can_be_limited_to_one_source(db: VectorStore) -> None:
    db.add_chunks(MANUAL)
    db.add_chunks([make_chunk("The warranty period is five years.", source="other.pdf")])

    hits = db.search("warranty period", k=4, source="other.pdf")

    assert [h["source"] for h in hits] == ["other.pdf"]


def test_adding_a_file_again_replaces_its_old_chunks(db: VectorStore) -> None:
    db.add_chunks(MANUAL)
    db.add_chunks([make_chunk("Version 2 of the manual.", source="manual.pdf")])

    assert db.list_sources() == {"manual.pdf": 1}
    assert db.search("warranty", k=4)[0]["text"] == "Version 2 of the manual."


def test_delete_source_only_removes_that_file(db: VectorStore) -> None:
    db.add_chunks(MANUAL)
    db.add_chunks([make_chunk("Keep me", source="other.pdf")])

    assert db.delete_source("manual.pdf") == 3
    assert db.delete_source("missing.pdf") == 0
    assert db.list_sources() == {"other.pdf": 1}


def test_clear_removes_everything(db: VectorStore) -> None:
    db.add_chunks(MANUAL)

    assert db.clear() == 3
    assert db.count() == 0
    assert db.clear() == 0


def test_large_inputs_are_written_in_batches(
    db: VectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store, "BATCH_SIZE", 2)
    chunks = [make_chunk(f"chunk number {i}", page=i + 1) for i in range(5)]

    assert db.add_chunks(chunks) == 5
    assert db.count() == 5


def test_data_is_saved_on_disk(tmp_path: Path, embedder: FakeEmbedder) -> None:
    VectorStore(tmp_path / "db", embedder=embedder).add_chunks(MANUAL)

    reopened = VectorStore(tmp_path / "db", embedder=embedder)

    assert reopened.list_sources() == {"manual.pdf": 3}


class FakeSentenceTransformer:
    """Stands in for sentence_transformers.SentenceTransformer."""

    loaded: list[str] = []

    def __init__(self, model_name: str) -> None:
        self.loaded.append(model_name)
        self.encode_kwargs: dict[str, Any] = {}

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        self.encode_kwargs = kwargs
        return np.ones((len(texts), 3), dtype=np.float32)


@pytest.fixture
def fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> type[FakeSentenceTransformer]:
    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    FakeSentenceTransformer.loaded = []
    return FakeSentenceTransformer


def test_embedder_loads_model_once_and_normalises(
    fake_sentence_transformers: type[FakeSentenceTransformer], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EMBED_MODEL", raising=False)
    embedder = SentenceTransformerEmbedder()

    assert embedder.embed(["a", "b"]) == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    embedder.embed(["c"])

    assert fake_sentence_transformers.loaded == [store.DEFAULT_EMBED_MODEL]  # loaded once
    assert embedder._model.encode_kwargs["normalize_embeddings"] is True


def test_embedder_reads_model_name_from_env(
    fake_sentence_transformers: type[FakeSentenceTransformer], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_MODEL", "my/custom-model")

    SentenceTransformerEmbedder().embed(["a"])

    assert fake_sentence_transformers.loaded == ["my/custom-model"]


@pytest.fixture
def cli_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make the CLI use the fake embedder and a temporary database."""
    monkeypatch.setattr(store, "SentenceTransformerEmbedder", FakeEmbedder)
    return ["--db", str(tmp_path / "db")]


def test_cli_add_search_list_delete(cli_db: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert store.main([*cli_db, "add", str(SAMPLE_PDF)]) == 0
    assert "Added sample.pdf:" in capsys.readouterr().out

    store.main([*cli_db, "search", "2-year limited warranty", "-k", "1"])
    assert "1. [sample.pdf, page 1]" in capsys.readouterr().out

    store.main([*cli_db, "list"])
    assert "sample.pdf:" in capsys.readouterr().out

    store.main([*cli_db, "delete", "sample.pdf"])
    assert "Removed" in capsys.readouterr().out

    store.main([*cli_db, "list"])
    assert "The database is empty." in capsys.readouterr().out


def test_cli_search_on_empty_database(
    cli_db: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    store.main([*cli_db, "search", "warranty"])
    assert "No results" in capsys.readouterr().out


def test_cli_rejects_bad_overlap(cli_db: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        store.main([*cli_db, "add", str(SAMPLE_PDF), "--chunk-size", "100", "--overlap", "100"])

    assert exc.value.code == 2
    assert "--overlap must be" in capsys.readouterr().err
