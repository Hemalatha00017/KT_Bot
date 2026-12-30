"""
KT Chatbot - BM25 Keyword Search Service

Provides keyword-based retrieval to complement semantic search.
"""

import logging
from rank_bm25 import BM25Okapi
import re

logger = logging.getLogger(__name__)


class BM25Service:

    def __init__(self):
        self.bm25 = None
        self.documents = []

    def build(self, chunks):
        """
        Build BM25 index from all chunks.

        chunks = list of dictionaries returned from Chroma
        """

        self.documents = chunks

        corpus = [
            re.findall(r"\w+", chunk["text"].lower())
            for chunk in chunks
        ]

        # BM25Okapi cannot be built from an empty corpus (e.g. on first run)
        self.bm25 = BM25Okapi(corpus) if corpus else None

        logger.info(
            f"BM25 index built with {len(chunks)} chunks."
        )

    def search(self, question, top_k=10):

        if self.bm25 is None:
            return []

        tokens = re.findall(r"\w+", question.lower())
        scores = self.bm25.get_scores(tokens)

        ranked = sorted(
            zip(scores, self.documents),
            reverse=True,
            key=lambda x: x[0]
        )

        results = []

        for score, doc in ranked[:top_k]:

            item = doc.copy()
            item["bm25_score"] = float(score)
            item["score"] = float(score)

            results.append(item)

        return results
