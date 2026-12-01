"""Turn chunks into embeddings, save them in a local ChromaDB database and search them.

How it works:
- An *embedding* is a list of numbers that represents the meaning of a text. Texts with
  similar meaning get vectors that point in a similar direction, even across languages
  ("warranty period" and "thời hạn bảo hành" end up close to each other).
- ChromaDB stores every chunk with its embedding and metadata (file name, page) on disk,
  in the `chroma_db/` folder, so PDFs only need to be embedded once.
- To search, the question is embedded with the same model and ChromaDB returns the chunks
  whose vectors are closest to it (cosine similarity).

Try it (the first run downloads the embedding model, about 470 MB):
    python -m src.store add tests/data/sample.pdf
    python -m src.store search "How long is the warranty?"
    python -m src.store list
    python -m src.store delete sample.pdf
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Protocol, TypedDict

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

from src.ingest import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, Chunk, ingest_pdf

load_dotenv()

# Small multilingual model (50+ languages, including Vietnamese) that runs fine on a CPU.
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_DB_PATH = "chroma_db"
COLLECTION_NAME = "pdf_chunks"
BATCH_SIZE = 256  # chunks written to ChromaDB per call


class Hit(TypedDict):
    """One search result."""

    text: str
    source: str
    page: int
    chunk_index: int
    score: float  # cosine similarity: close to 1 = very similar, close to 0 = unrelated


class Embedder(Protocol):
    """Anything that turns texts into vectors. Tests pass a small fake instead of a real model."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Embeds texts with a sentence-transformers model, loaded on first use.

    The model name comes from the EMBED_MODEL environment variable, or the default above.
    Loading is lazy because importing torch and loading the model takes several seconds.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("EMBED_MODEL") or DEFAULT_EMBED_MODEL
        self._model: Any = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        # Normalised vectors have length 1, so cosine similarity is just a dot product.
        vectors = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vectors.tolist()


def chunk_id(chunk: Chunk) -> str:
    """A stable id such as `manual.pdf::p12::c0`. Adding the same chunk twice overwrites it."""
    return f"{chunk['source']}::p{chunk['page']}::c{chunk['chunk_index']}"


class VectorStore:
    """A ChromaDB collection of PDF chunks, saved on disk at `path`.

    The file name is the id of a document: adding `report.pdf` again replaces its old
    chunks, and `delete_source("report.pdf")` removes all of them.
    """

    def __init__(
        self,
        path: str | Path = DEFAULT_DB_PATH,
        embedder: Embedder | None = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.embedder = embedder or SentenceTransformerEmbedder()
        client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )
        # embedding_function=None: we always pass our own vectors, so Chroma must not
        # download its default model. "cosine" makes distances = 1 - cosine similarity.
        self.collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def count(self) -> int:
        """Number of chunks in the store."""
        return self.collection.count()

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Embed and save chunks, replacing older chunks of the same files. Returns the count."""
        if not chunks:
            return 0

        # Embed first: it is the slow step that can fail, and the old chunks of a file
        # should only be removed once the new ones are ready.
        vectors = self.embedder.embed([c["text"] for c in chunks])

        for source in sorted({c["source"] for c in chunks}):
            self.delete_source(source)

        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            self.collection.upsert(
                ids=[chunk_id(c) for c in batch],
                documents=[c["text"] for c in batch],
                embeddings=vectors[start : start + BATCH_SIZE],
                metadatas=[
                    {"source": c["source"], "page": c["page"], "chunk_index": c["chunk_index"]}
                    for c in batch
                ],
            )
        return len(chunks)

    def search(self, query: str, k: int = 4, source: str | None = None) -> list[Hit]:
        """Return the `k` chunks most similar to `query`, best first.

        Pass `source` to search inside one file only.
        """
        total = self.count()
        if total == 0 or not query.strip():
            return []

        result = self.collection.query(
            query_embeddings=self.embedder.embed([query]),
            n_results=min(k, total),
            where={"source": source} if source else None,
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"][0] if result["documents"] else []
        metadatas = result["metadatas"][0] if result["metadatas"] else []
        distances = result["distances"][0] if result["distances"] else []

        return [
            {
                "text": text,
                "source": str(meta["source"]),
                "page": int(meta["page"]),
                "chunk_index": int(meta["chunk_index"]),
                "score": round(1.0 - float(distance), 4),
            }
            for text, meta, distance in zip(documents, metadatas, distances, strict=True)
        ]

    def delete_source(self, source: str) -> int:
        """Delete every chunk of one file. Returns how many chunks were removed."""
        ids = self.collection.get(where={"source": source}, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def list_sources(self) -> dict[str, int]:
        """Return {file name: number of chunks} for every stored file, sorted by name."""
        counts: dict[str, int] = {}
        for meta in self.collection.get(include=["metadatas"])["metadatas"] or []:
            name = str(meta["source"])
            counts[name] = counts.get(name, 0) + 1
        return dict(sorted(counts.items()))

    def clear(self) -> int:
        """Delete everything. Returns how many chunks were removed."""
        ids = self.collection.get(include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point: add, search, list and delete documents."""
    parser = argparse.ArgumentParser(description="Manage the local vector database of PDFs.")
    parser.add_argument(
        "--db", default=DEFAULT_DB_PATH, help="database folder (default: %(default)s)"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="add (or re-add) PDF files")
    add.add_argument("pdfs", nargs="+", help="paths to PDF files")
    add.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    add.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)

    search = commands.add_parser("search", help="find the chunks closest to a question")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=4, help="number of results (default: 4)")
    search.add_argument("--source", help="only search inside this file name")

    commands.add_parser("list", help="show stored files and their number of chunks")

    delete = commands.add_parser("delete", help="remove a file from the database")
    delete.add_argument("source", help="file name as shown by `list`, e.g. sample.pdf")

    args = parser.parse_args(argv)
    if args.command == "add" and not 0 <= args.overlap < args.chunk_size:
        parser.error("--overlap must be >= 0 and smaller than --chunk-size")
    store = VectorStore(args.db)

    if args.command == "add":
        for pdf in args.pdfs:
            chunks = ingest_pdf(pdf, args.chunk_size, args.overlap)
            store.add_chunks(chunks)
            print(f"Added {Path(pdf).name}: {len(chunks)} chunks")
        print(f"The database now has {store.count()} chunks.")
    elif args.command == "search":
        hits = store.search(args.query, k=args.k, source=args.source)
        if not hits:
            print("No results. Add a PDF first: python -m src.store add path/to/file.pdf")
        for rank, hit in enumerate(hits, start=1):
            text = hit["text"] if len(hit["text"]) <= 150 else hit["text"][:150] + "..."
            print(f"\n{rank}. [{hit['source']}, page {hit['page']}] score {hit['score']:.3f}")
            print(f"   {text}")
    elif args.command == "list":
        sources = store.list_sources()
        if not sources:
            print("The database is empty.")
        for name, n_chunks in sources.items():
            print(f"{name}: {n_chunks} chunks")
    elif args.command == "delete":
        removed = store.delete_source(args.source)
        print(f"Removed {removed} chunks of {args.source}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
