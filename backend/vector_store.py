"""
vector_store.py
---------------
Wraps ChromaDB to provide:
  - Ingestion of TextChunk objects with their metadata
  - Filtered semantic search (metadata WHERE clause applied BEFORE ANN retrieval)
  - Convenience helpers for listing available filter values
"""

from __future__ import annotations

import os
from typing import Optional
import chromadb
from chromadb.utils import embedding_functions
from pdf_processor import TextChunk


# ─── Constants ────────────────────────────────────────────────────────────────

DEFAULT_COLLECTION = "pdf_chunks"
DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"   # fast, 384-dim, runs on CPU
DEFAULT_TOP_K = 5


# ─── VectorStore ──────────────────────────────────────────────────────────────

class VectorStore:
    """
    ChromaDB-backed vector store with metadata-filtered retrieval.

    Metadata fields stored per chunk
    ---------------------------------
    doc_id          : str   — filename stem of the source PDF
    page_number     : int   — 1-based page number
    chapter_title   : str   — nearest chapter heading (or "Unknown")
    section_title   : str   — nearest section heading (or "Unknown")
    word_count      : int
    char_count      : int
    """

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = DEFAULT_COLLECTION,
        embed_model: str = DEFAULT_EMBED_MODEL,
    ):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embed_model
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: list[TextChunk], batch_size: int = 128) -> int:
        """
        Upsert chunks into the collection.  Returns total number added/updated.
        Existing chunk_ids are silently overwritten (idempotent pipeline).
        """
        total = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "page_number": c.page_number,
                        "chapter_title": c.chapter_title or "Unknown",
                        "section_title": c.section_title or "Unknown",
                        "word_count": c.word_count,
                        "char_count": c.char_count,
                    }
                    for c in batch
                ],
            )
            total += len(batch)
        return total

    # ── Filtered Retrieval ────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        *,
        doc_id: Optional[str] = None,
        page_number: Optional[int] = None,
        page_range: Optional[tuple[int, int]] = None,   # (start, end) inclusive
        chapter_title: Optional[str] = None,
        section_title: Optional[str] = None,
        min_word_count: Optional[int] = None,
    ) -> list[dict]:
        """
        Two-stage retrieval:
          1. Build a ChromaDB `where` clause from the supplied metadata filters.
          2. Run ANN search ONLY over the pre-filtered subset.

        Returns a list of result dicts sorted by ascending distance (best first).
        """
        where = self._build_where(
            doc_id=doc_id,
            page_number=page_number,
            page_range=page_range,
            chapter_title=chapter_title,
            section_title=section_title,
            min_word_count=min_word_count,
        )

        query_kwargs: dict = dict(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        if where:
            query_kwargs["where"] = where

        raw = self._collection.query(**query_kwargs)

        results = []
        # Generate chunk_ids from index since 'ids' is not supported in this ChromaDB version
        for idx, (doc, meta, dist) in enumerate(zip(
            raw["documents"][0],
            raw["metadatas"][0],
            raw["distances"][0],
        )):
            # Try to reconstruct chunk_id from metadata
            chunk_id = f"{meta.get('doc_id', 'unknown')}_p{meta.get('page_number', 0)}_c{idx}"
            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": doc,
                    "score": round(1 - dist, 4),   # cosine similarity
                    "distance": round(dist, 4),
                    **meta,
                }
            )
        return results

    # ── Introspection Helpers ─────────────────────────────────────────────────

    def list_documents(self) -> list[str]:
        """Return unique doc_ids present in the collection."""
        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        return sorted({m["doc_id"] for m in all_meta})

    def list_chapters(self, doc_id: Optional[str] = None) -> list[str]:
        """Return unique chapter titles, optionally scoped to a document."""
        where = {"doc_id": doc_id} if doc_id else None
        kwargs = {"include": ["metadatas"]}
        if where:
            kwargs["where"] = where
        all_meta = self._collection.get(**kwargs)["metadatas"]
        return sorted({m["chapter_title"] for m in all_meta if m["chapter_title"] != "Unknown"})

    def list_sections(self, doc_id: Optional[str] = None, chapter: Optional[str] = None) -> list[str]:
        conditions = []
        if doc_id:
            conditions.append({"doc_id": {"$eq": doc_id}})
        if chapter:
            conditions.append({"chapter_title": {"$eq": chapter}})
        where = {"$and": conditions} if len(conditions) > 1 else (conditions[0] if conditions else None)
        kwargs = {"include": ["metadatas"]}
        if where:
            kwargs["where"] = where
        all_meta = self._collection.get(**kwargs)["metadatas"]
        return sorted({m["section_title"] for m in all_meta if m["section_title"] != "Unknown"})

    def page_range_for_doc(self, doc_id: str) -> tuple[int, int]:
        """Return (min_page, max_page) for a document."""
        meta = self._collection.get(
            where={"doc_id": {"$eq": doc_id}},
            include=["metadatas"],
        )["metadatas"]
        pages = [m["page_number"] for m in meta]
        return (min(pages), max(pages)) if pages else (0, 0)

    def count(self) -> int:
        return self._collection.count()

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _build_where(
        doc_id, page_number, page_range, chapter_title, section_title, min_word_count
    ) -> Optional[dict]:
        """Compose a ChromaDB `where` expression from optional filter parameters."""
        clauses: list[dict] = []

        if doc_id:
            clauses.append({"doc_id": {"$eq": doc_id}})
        if chapter_title:
            clauses.append({"chapter_title": {"$eq": chapter_title}})
        if section_title:
            clauses.append({"section_title": {"$eq": section_title}})
        if page_number is not None:
            clauses.append({"page_number": {"$eq": page_number}})
        if page_range:
            clauses.append({"page_number": {"$gte": page_range[0]}})
            clauses.append({"page_number": {"$lte": page_range[1]}})
        if min_word_count is not None:
            clauses.append({"word_count": {"$gte": min_word_count}})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}
