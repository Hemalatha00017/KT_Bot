"""
KT Chatbot - ChromaDB Service Tests
Uses an in-memory ChromaDB client + mock embedder to run without network or GPU.
Run: venv/bin/python -m pytest tests/test_chroma_service.py -v
"""

import sys
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.services.chunker import Chunk
from backend.services.chroma_service import ChromaService
from backend.services.embedding_service import EmbeddingService

DIM = 384


# ── Helpers ────────────────────────────────────────────────────────────────────

def unit_vec(seed: int, dim: int = DIM) -> list:
    rng = np.random.default_rng(seed)
    v   = rng.random(dim).astype(np.float32)
    v  /= np.linalg.norm(v)
    return v.tolist()


def make_chunk(
    idx: int,
    recording: str = "Recording_01.mp4",
    text: str = None,
) -> Chunk:
    return Chunk(
        chunk_id         = f"{Path(recording).stem}_chunk_{idx:03d}",
        recording_name   = recording,
        text             = text or f"This is chunk {idx} about docker deployment and configuration.",
        word_count       = 10,
        chunk_index      = idx,
        start_word_index = idx * 50,
        timestamp        = f"00:{idx:02d}:00",
    )


def make_embedder_mock(fixed_vecs: dict = None):
    """
    Returns a mock EmbeddingService.
    fixed_vecs: {text: vector} for controlled cosine similarity.
    If text not in fixed_vecs, generate deterministically from hash.
    """
    mock = MagicMock(spec=EmbeddingService)

    def _embed(texts):
        result = []
        for t in texts:
            if fixed_vecs and t in fixed_vecs:
                result.append(fixed_vecs[t])
            else:
                result.append(unit_vec(abs(hash(t)) % 2**31))
        return result

    mock.embed.side_effect = _embed
    mock.embed_one.side_effect = lambda t: _embed([t])[0]
    return mock


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def ephemeral_chroma(tmp_path, monkeypatch):
    """
    ChromaService backed by a temp-dir PersistentClient with a mock embedder.
    Automatically cleaned up after each test.
    """
    import chromadb
    from chromadb.config import Settings as CS

    client = chromadb.PersistentClient(
        path     = str(tmp_path / "chroma"),
        settings = CS(anonymized_telemetry=False),
    )

    svc = ChromaService.__new__(ChromaService)
    svc._client     = client
    svc._collection = None
    svc._embedder   = make_embedder_mock()

    # Patch collection name to avoid conflicts
    monkeypatch.setattr("backend.services.chroma_service.settings.CHROMA_COLLECTION_NAME",
                        "test_collection")
    monkeypatch.setattr("backend.services.chroma_service.settings.CHROMA_PERSIST_DIR",
                        str(tmp_path / "chroma"))

    # Wire the real _get_collection but with our client
    original_get = ChromaService._get_collection
    def patched_get(self):
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name     = "test_collection",
                metadata = {"hnsw:space": "cosine"},
            )
        return self._collection
    svc._get_collection = lambda: patched_get(svc)

    return svc


# ── add_chunks ─────────────────────────────────────────────────────────────────

class TestAddChunks:

    def test_adds_chunks(self, ephemeral_chroma):
        svc    = ephemeral_chroma
        chunks = [make_chunk(i) for i in range(5)]
        added  = svc.add_chunks(chunks)
        assert added == 5
        assert svc.total_chunks() == 5

    def test_idempotent_no_duplicate(self, ephemeral_chroma):
        svc    = ephemeral_chroma
        chunks = [make_chunk(i) for i in range(3)]
        svc.add_chunks(chunks)
        added2 = svc.add_chunks(chunks)   # second call
        assert added2 == 0
        assert svc.total_chunks() == 3

    def test_partial_idempotent(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(0), make_chunk(1)])
        # Add chunk 1 again + chunk 2 (new)
        added = svc.add_chunks([make_chunk(1), make_chunk(2)])
        assert added == 1
        assert svc.total_chunks() == 3

    def test_empty_list_returns_zero(self, ephemeral_chroma):
        assert ephemeral_chroma.add_chunks([]) == 0

    def test_metadata_stored_correctly(self, ephemeral_chroma):
        svc   = ephemeral_chroma
        chunk = make_chunk(0, recording="Rec.mp4")
        svc.add_chunks([chunk])
        col    = svc._get_collection()
        result = col.get(ids=["Rec_chunk_000"], include=["metadatas"])
        meta   = result["metadatas"][0]
        assert meta["recording_name"] == "Rec.mp4"
        assert meta["timestamp"]      == "00:00:00"
        assert meta["word_count"]     == 10
        assert meta["chunk_index"]    == 0

    def test_multiple_recordings(self, ephemeral_chroma):
        svc = ephemeral_chroma
        r1  = [make_chunk(i, "Rec1.mp4") for i in range(4)]
        r2  = [make_chunk(i, "Rec2.mp4") for i in range(3)]
        svc.add_chunks(r1 + r2)
        assert svc.total_chunks() == 7

    def test_large_batch(self, ephemeral_chroma):
        """150 chunks (> _BATCH_SIZE=100) must all be stored."""
        chunks = [make_chunk(i) for i in range(150)]
        added  = ephemeral_chroma.add_chunks(chunks)
        assert added == 150
        assert ephemeral_chroma.total_chunks() == 150


# ── delete_recording ───────────────────────────────────────────────────────────

class TestDeleteRecording:

    def test_deletes_correct_recording(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(i, "Rec1.mp4") for i in range(3)])
        svc.add_chunks([make_chunk(i, "Rec2.mp4") for i in range(2)])
        deleted = svc.delete_recording("Rec1.mp4")
        assert deleted == 3
        assert svc.total_chunks() == 2

    def test_delete_nonexistent_returns_zero(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(0)])
        deleted = svc.delete_recording("DoesNotExist.mp4")
        assert deleted == 0
        assert svc.total_chunks() == 1

    def test_delete_all_chunks_of_recording(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(i, "Only.mp4") for i in range(5)])
        svc.delete_recording("Only.mp4")
        assert svc.total_chunks() == 0


# ── query ──────────────────────────────────────────────────────────────────────

class TestQuery:

    def test_query_returns_results(self, ephemeral_chroma):
        svc    = ephemeral_chroma
        chunks = [make_chunk(i) for i in range(5)]
        svc.add_chunks(chunks)
        results = svc.query("how to deploy docker", top_k=3)
        assert len(results) == 3

    def test_query_result_structure(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(0)])
        result = svc.query("docker deployment", top_k=1)[0]
        for key in ["chunk_id", "text", "recording_name", "timestamp", "distance", "score"]:
            assert key in result, f"Missing key: {key}"

    def test_score_is_1_minus_distance(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(i) for i in range(3)])
        for r in svc.query("docker", top_k=3):
            assert abs(r["score"] - (1.0 - r["distance"])) < 1e-5

    def test_similar_chunk_ranks_first(self, ephemeral_chroma, tmp_path, monkeypatch):
        """The chunk with the closest embedding to the query must rank first."""
        q_vec       = unit_vec(seed=42)
        close_text  = "This chunk is about docker deployment configuration."
        far_text    = "This chunk is about something completely unrelated."

        def controlled_embed(texts):
            result = []
            for t in texts:
                if t == close_text:
                    result.append(q_vec)          # identical to query → score ≈ 1
                elif t == far_text:
                    result.append(unit_vec(seed=9999))   # random far vector
                else:
                    result.append(q_vec)          # query itself
            return result

        svc = ephemeral_chroma
        svc._embedder.embed.side_effect     = controlled_embed
        svc._embedder.embed_one.side_effect = lambda t: controlled_embed([t])[0]

        close_chunk = make_chunk(0, text=close_text)
        far_chunk   = make_chunk(1, text=far_text)
        svc.add_chunks([close_chunk, far_chunk])

        results = svc.query("docker deployment", top_k=2)
        assert results[0]["chunk_id"] == close_chunk.chunk_id
        assert results[0]["score"] > results[1]["score"]

    def test_top_k_respected(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(i) for i in range(10)])
        assert len(svc.query("deploy", top_k=4)) == 4
        assert len(svc.query("deploy", top_k=1)) == 1

    def test_top_k_capped_at_collection_size(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(i) for i in range(3)])
        results = svc.query("docker", top_k=10)
        assert len(results) == 3   # capped at 3

    def test_empty_collection_returns_empty(self, ephemeral_chroma):
        results = ephemeral_chroma.query("docker deploy")
        assert results == []

    def test_recording_filter(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(i, "Rec1.mp4") for i in range(3)])
        svc.add_chunks([make_chunk(i, "Rec2.mp4") for i in range(3)])
        results = svc.query("docker", top_k=10, recording_filter="Rec1.mp4")
        assert all(r["recording_name"] == "Rec1.mp4" for r in results)
        assert len(results) == 3

    def test_distances_non_negative(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(i) for i in range(5)])
        for r in svc.query("deploy", top_k=5):
            assert r["distance"] >= 0.0

    def test_results_ordered_by_score_desc(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(i) for i in range(8)])
        results = svc.query("docker configuration", top_k=8)
        scores  = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)


# ── stats ──────────────────────────────────────────────────────────────────────

class TestStats:

    def test_total_chunks_empty(self, ephemeral_chroma):
        assert ephemeral_chroma.total_chunks() == 0

    def test_total_chunks_after_add(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(i) for i in range(7)])
        assert svc.total_chunks() == 7

    def test_recording_chunk_counts(self, ephemeral_chroma):
        svc = ephemeral_chroma
        svc.add_chunks([make_chunk(i, "A.mp4") for i in range(4)])
        svc.add_chunks([make_chunk(i, "B.mp4") for i in range(2)])
        counts = svc.recording_chunk_counts()
        assert counts["A.mp4"] == 4
        assert counts["B.mp4"] == 2

    def test_recording_chunk_counts_empty(self, ephemeral_chroma):
        assert ephemeral_chroma.recording_chunk_counts() == {}
