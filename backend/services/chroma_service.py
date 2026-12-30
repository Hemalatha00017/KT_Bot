"""
KT Chatbot - ChromaDB Service
Manages the persistent vector store: inserting chunks and querying by semantic similarity.

Design decisions:
  - Uses our own EmbeddingService (not ChromaDB's built-in EF) so embedding
    generation is centralised, consistent, and testable independently.
  - Cosine distance collection: semantically similar chunks score closer to 0.
  - Idempotent adds: chunks already in the store are skipped, not duplicated.
  - Batch inserts: ChromaDB handles large upserts efficiently in one call.
  - Persistent client: vectors survive server restarts without re-embedding.
"""

import logging
from typing import List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.config import settings
from backend.services.chunker import Chunk
from backend.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)

# Maximum chunks sent to ChromaDB in one add() call
_BATCH_SIZE = 100


class ChromaService:
    """
    All ChromaDB operations for the KT Chatbot.

    Lazy-initialises the client and collection on first use so the class
    can be instantiated at module load without touching the filesystem.
    """

    def __init__(self):
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None
        self._embedder   = EmbeddingService()

    # ── Internal setup ─────────────────────────────────────────────────────

    def _get_collection(self):
        """Lazy-init ChromaDB client and collection (cosine distance)."""
        if self._collection is None:
            self._client = chromadb.PersistentClient(
                path=settings.CHROMA_PERSIST_DIR,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=settings.CHROMA_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                f"[ChromaDB] Collection '{settings.CHROMA_COLLECTION_NAME}' ready. "
                f"Stored chunks: {self._collection.count()}"
            )
        return self._collection

    # ── Write operations ────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[Chunk]) -> int:
        """
        Embed and store a list of chunks.
        Chunks whose IDs already exist in the store are skipped (idempotent).

        Args:
            chunks: List of Chunk objects to store.

        Returns:
            Number of chunks actually added (0 if all already existed).
        """
        if not chunks:
            logger.warning("[ChromaDB] add_chunks called with empty list.")
            return 0

        col = self._get_collection()

        # Determine which chunk_ids are new
        all_ids      = [c.chunk_id for c in chunks]
        existing     = col.get(ids=all_ids, include=[])
        existing_ids = set(existing.get("ids", []))
        new_chunks   = [c for c in chunks if c.chunk_id not in existing_ids]

        if not new_chunks:
            logger.info(
                f"[ChromaDB] All {len(chunks)} chunks already stored — skipping."
            )
            return 0

        logger.info(
            f"[ChromaDB] Embedding {len(new_chunks)} new chunks "
            f"(skipping {len(existing_ids)} existing)…"
        )

        # Process in batches to stay within ChromaDB's recommended limits
        added = 0
        for batch_start in range(0, len(new_chunks), _BATCH_SIZE):
            batch = new_chunks[batch_start : batch_start + _BATCH_SIZE]

            texts      = [c.text for c in batch]
            ids        = [c.chunk_id for c in batch]
            metadatas  = [
                {
                    "recording_name":   c.recording_name,
                    "timestamp":        c.timestamp or "",
                    "word_count":       c.word_count,
                    "chunk_index":      c.chunk_index,
                    "start_word_index": c.start_word_index,
                }
                for c in batch
            ]
            logger.info("Generating embeddings...")
            embeddings = self._embedder.embed(texts)

            logger.info("Generated %d embeddings", len(embeddings))
            logger.info("Adding chunks to ChromaDB...")

            try:
                col.add(
                    ids=ids,
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )

                logger.info("Chunks successfully added!")
                logger.info("Collection count after add: %d", col.count())

            except Exception as e:
                logger.exception("Chroma add() failed!")
                raise
            added += len(batch)
            logger.debug(
                f"[ChromaDB] Batch stored: {batch_start}–{batch_start+len(batch)-1}"
            )

        logger.info(f"[ChromaDB] Stored {added} chunks. Total: {col.count()}")
        return added

    def delete_recording(self, recording_name: str) -> int:
        """
        Remove all chunks belonging to a specific recording.

        Args:
            recording_name: The original video filename used as metadata key.

        Returns:
            Number of chunks deleted.
        """
        col    = self._get_collection()
        before = col.count()

        col.delete(where={"recording_name": {"$eq": recording_name}})

        after   = col.count()
        deleted = before - after
        logger.info(
            f"[ChromaDB] Deleted {deleted} chunks for '{recording_name}'. "
            f"Remaining: {after}"
        )
        return deleted

    def delete_all(self) -> None:
        """
        Wipe the entire collection.
        Use with caution — requires re-processing all recordings.
        """
        if self._client is None:
            self._get_collection()
        self._client.delete_collection(settings.CHROMA_COLLECTION_NAME)
        self._collection = None   # force re-init on next access
        logger.warning("[ChromaDB] Entire collection deleted.")

    # ── Read / Query ────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        top_k: int = settings.TOP_K_CHUNKS,
        recording_filter: Optional[str] = None,
    ) -> List[dict]:
        """
        Semantic search: embed the question and return the top-k closest chunks.

        Args:
            question:         Natural-language user question.
            top_k:            Maximum number of chunks to return.
            recording_filter: If set, restrict results to this recording name.

        Returns:
            List of result dicts, ordered by relevance (closest first):
            {
                "chunk_id":       str,
                "text":           str,
                "recording_name": str,
                "timestamp":      str,   # "HH:MM:SS" or ""
                "distance":       float, # cosine distance; 0.0 = identical
                "score":          float, # 1 - distance; 1.0 = identical
            }

        Returns [] if the collection is empty.
        """
        col = self._get_collection()

        if col.count() == 0:
            logger.warning("[ChromaDB] Collection is empty — no chunks to search.")
            return []

        effective_k = min(top_k, col.count())
        q_embedding = self._embedder.embed_one(question)

        where = (
            {"recording_name": {"$eq": recording_filter}}
            if recording_filter else None
        )

        results = col.query(
            query_embeddings = [q_embedding],
            n_results        = effective_k,
            include          = ["documents", "metadatas", "distances"],
            where            = where,
        )

        hits = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            hits.append({
                "chunk_id":       results["ids"][0][i],
                "text":           doc,
                "recording_name": meta.get("recording_name", ""),
                "timestamp":      meta.get("timestamp", ""),
                "word_count":     meta.get("word_count", 0),
                "chunk_index":    meta.get("chunk_index", 0),
                "distance":       round(dist, 6),
                "score":          round(1.0 - dist, 6),
            })

        logger.info(
            f"[ChromaDB] Query '{question[:60]}…' → "
            f"{len(hits)} hits (top score: {hits[0]['score']:.4f})" if hits else
            f"[ChromaDB] Query returned no results."
        )
        return hits
    
    def get_all_chunks(self) -> List[dict]:
        """
        Returns every chunk stored in ChromaDB.
        Used for BM25 indexing.
        """

        col = self._get_collection()

        results = col.get(
            include=["documents", "metadatas"]
        )

        chunks = []

        ids = results.get("ids", [])
        docs = results.get("documents", [])
        metas = results.get("metadatas", [])

        for chunk_id, doc, meta in zip(ids, docs, metas):

            chunks.append({
                "chunk_id": chunk_id,
                "text": doc,
                "recording_name": meta.get("recording_name", ""),
                "timestamp": meta.get("timestamp", ""),
                "word_count": meta.get("word_count", 0),
                "chunk_index": meta.get("chunk_index", 0),
            })

        logger.info(
            "[ChromaDB] Loaded %d chunks for BM25.",
            len(chunks),
        )

        return chunks
    # ── Stats ───────────────────────────────────────────────────────────────

    def total_chunks(self) -> int:
        """Return the total number of chunks in the collection."""
        try:
            return self._get_collection().count()
        except Exception as e:
            logger.warning(f"[ChromaDB] Could not get chunk count: {e}")
            return 0

    def recording_chunk_counts(self) -> dict:
        """
        Return a dict mapping recording_name → chunk count.
        Useful for the admin dashboard.
        """
        col    = self._get_collection()
        result = col.get(include=["metadatas"])
        counts: dict = {}
        for meta in result.get("metadatas", []):
            name = meta.get("recording_name", "unknown")
            counts[name] = counts.get(name, 0) + 1
        return counts
