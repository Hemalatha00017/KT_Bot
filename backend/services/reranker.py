"""
KT Chatbot - Cross Encoder Reranker

This reranks semantic search results from ChromaDB using a
CrossEncoder model.

Pipeline:

Question
    ↓
Semantic Search (Chroma)
    ↓
Top 10~15 chunks
    ↓
CrossEncoder
    ↓
Best 4 chunks
"""

import logging
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class Reranker:

    _model = None

    @classmethod
    def model(cls):
        if cls._model is None:
            logger.info("Loading CrossEncoder reranker...")
            cls._model = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2"
            )
            logger.info("CrossEncoder loaded.")
        return cls._model

    def rerank(self, question: str, hits: list, top_k: int = 4):

        if not hits:
            return []

        model = self.model()

        pairs = [
            (question, hit["text"])
            for hit in hits
        ]

        scores = model.predict(pairs)

        for hit, score in zip(hits, scores):
            hit["rerank_score"] = float(score)

        hits = sorted(
            hits,
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        logger.info("=" * 80)
        logger.info("CrossEncoder Ranking")
        logger.info("=" * 80)

        for i, hit in enumerate(hits):
            logger.info(
                "[%d] %.4f | %s | %s",
                i + 1,
                hit["rerank_score"],
                hit["recording_name"],
                hit.get("timestamp"),
            )

        logger.info("=" * 80)

        return hits[:top_k]
