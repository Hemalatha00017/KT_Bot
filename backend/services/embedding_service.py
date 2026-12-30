"""
KT Chatbot - Embedding Service
Generates sentence embeddings using sentence-transformers.
Model is loaded once as a singleton to avoid repeated disk I/O.
"""

import logging
from typing import List

from backend.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Wraps sentence-transformers SentenceTransformer.
    Lazy-loads the model on first use.
    """

    _model = None   # class-level singleton

    @classmethod
    def _get_model(cls):
        if cls._model is None:
            # Import here so the module loads even if torch isn't warmed up yet
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
            cls._model = SentenceTransformer(settings.EMBEDDING_MODEL)
            logger.info("Embedding model loaded.")
        return cls._model

    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of text strings.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors (list of floats).
        """
        if not texts:
            return []
        model = self._get_model()
        embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return embeddings.tolist()

    def embed_one(self, text: str) -> List[float]:
        """Embed a single string."""
        return self.embed([text])[0]
