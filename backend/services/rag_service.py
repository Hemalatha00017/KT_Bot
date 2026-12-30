"""
KT Chatbot - RAG Service
Orchestrates retrieval + OpenAI generation.
This is the core of the chatbot pipeline.
"""

import logging
from statistics import mean
from typing import List

from fastapi import HTTPException
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from backend.config import settings
from backend.models.schemas import SourceInfo
from backend.services.answer_validator import AnswerValidator
from backend.services.bm25_service import BM25Service
from backend.services.chroma_service import ChromaService
from backend.services.conversation_memory import ConversationMemory
from backend.services.query_expander import QueryExpander
from backend.services.reranker import Reranker
from backend.services.rrf import ReciprocalRankFusion

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# System Prompt
# ──────────────────────────────────────────────────────────────────────────────

NOT_FOUND_MSG = "I couldn't find this information in the uploaded knowledge recordings."

SYSTEM_PROMPT = f"""
You are an enterprise Knowledge Transfer Assistant.

Answer ONLY using the supplied knowledge excerpts.
Do not use outside knowledge.

Rules:
1. If the answer is not explicitly present in the excerpts, reply exactly:
{NOT_FOUND_MSG}

2. Do not guess or invent missing steps, prerequisites, field names, values, or examples.
3. If multiple excerpts provide complementary information, combine them carefully.
4. If excerpts conflict, explicitly mention the conflict.
5. Preserve technical names, field names, APIs, commands, filenames, configuration values, and product terms exactly as written.
6. Keep the answer concise, relevant, and useful for KT learning.
""".strip()


class RAGService:
    """
    Retrieval-Augmented Generation Pipeline

    Flow:
        User Question
              ↓
        Query rewrite / expansion
              ↓
        Chroma Semantic Search + BM25 Search
              ↓
        Reciprocal Rank Fusion
              ↓
        Cross-encoder reranking
              ↓
        Build Context
              ↓
        OpenAI generation
              ↓
        Final Answer
    """

    SEARCH_TOP_K = 8
    MAX_CONTEXT_CHUNKS = 4

    def __init__(self):
        self._chroma = ChromaService()
        self._reranker = Reranker()
        self._bm25 = BM25Service()

        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is missing in environment/config.")

        self._openai = OpenAI(api_key=settings.OPENAI_API_KEY)

        logger.info("Building BM25 index...")
        self._bm25.build(self._chroma.get_all_chunks())
        logger.info("BM25 Ready.")

        self._rrf = ReciprocalRankFusion()
        self._expander = QueryExpander()
        self._memory = ConversationMemory()
        self._validator = AnswerValidator()

    def rebuild_bm25_index(self):
        """
        Rebuild BM25 from all chunks currently stored in ChromaDB.
        Call this after new recordings are processed.
        """
        logger.info("Rebuilding BM25 index from latest Chroma chunks...")
        all_chunks = self._chroma.get_all_chunks()
        self._bm25.build(all_chunks)
        logger.info("BM25 rebuild complete. Indexed %d chunks.", len(all_chunks))

    def _classify_question(self, question: str) -> str:
        """
        Classify the user question into a small set of KT-oriented categories.
        Passed to the LLM to shape the answer.
        """
        q = question.lower().strip()

        if any(x in q for x in [
            "prerequisite", "pre-requisite", "dependency", "dependencies",
            "required before", "before starting", "needed before", "requirement"
        ]):
            return "prerequisite"

        if any(x in q for x in [
            "how to", "how do", "how can", "steps", "process", "procedure",
            "workflow", "flow", "create", "configure", "setup"
        ]):
            return "process"

        if any(x in q for x in [
            "field", "fields", "column", "columns", "attribute", "attributes",
            "mandatory", "required field", "required fields"
        ]):
            return "field"

        if any(x in q for x in [
            "what is", "define", "meaning of", "purpose of", "used for",
            "why do we use"
        ]):
            return "definition"

        if any(x in q for x in [
            "error", "issue", "problem", "failure", "not working",
            "root cause", "exception", "fix"
        ]):
            return "issue"

        return "general"

    def answer(self, question: str, history=None) -> dict:
        """
        Answer a user question using RAG.

        Returns:
        {
            "answer": str,
            "sources": List[SourceInfo],
            "chunks_used": int,
            "confidence": float,
            "top_score": float
        }
        """
        question_type = self._classify_question(question)
        hits = self._retrieve(question, history or [])

        if not hits:
            return {
                "answer": NOT_FOUND_MSG,
                "sources": [],
                "chunks_used": 0,
                "confidence": 0,
                "top_score": 0,
            }

        top_score = hits[0].get("rerank_score", 0.0)
        confidence = round(mean(h.get("rerank_score", 0.0) for h in hits), 2)
        logger.info(
            "Question type = %s | Top score = %.3f | Average confidence = %.3f",
            question_type,
            top_score,
            confidence,
        )

        context = self._build_context(hits)
        answer = self._call_llm(question, context, question_type=question_type)

        if not self._validator.validate(answer, context):
            logger.warning("Generated answer failed validation.")
            answer = NOT_FOUND_MSG

        return {
            "answer": answer,
            "sources": self._build_sources(hits),
            "chunks_used": len(hits),
            "confidence": confidence,
            "top_score": top_score,
        }

    # ── Pipeline steps ─────────────────────────────────────────────────────

    def _retrieve(self, question: str, history: list) -> List[dict]:
        """Hybrid search (semantic + BM25), fused with RRF, then reranked."""
        retrieval_question = self._memory.rewrite(question, history)
        expanded_question = self._expander.expand(retrieval_question)
        logger.info("Expanded query: %s", expanded_question)

        semantic_hits = self._chroma.query(
            question=retrieval_question,
            top_k=self.SEARCH_TOP_K,
        )
        bm25_hits = self._bm25.search(expanded_question, top_k=self.SEARCH_TOP_K)
        combined = self._rrf.fuse(semantic_hits, bm25_hits)
        logger.info(
            "Retrieved %d semantic + %d BM25 chunks (%d unique)",
            len(semantic_hits),
            len(bm25_hits),
            len(combined),
        )

        return self._reranker.rerank(question, combined, top_k=self.MAX_CONTEXT_CHUNKS)

    @staticmethod
    def _build_context(hits: List[dict]) -> str:
        """Format the retrieved chunks as numbered sources for the prompt."""
        score_fields = [
            ("semantic_score", "score"),
            ("rerank_score", "rerank_score"),
            ("bm25_score", "bm25_score"),
        ]
        parts = []

        for i, hit in enumerate(hits, start=1):
            scores = ", ".join(
                f"{label}={hit[key]:.3f}"
                for label, key in score_fields
                if hit.get(key) is not None
            )
            parts.append(
                f"[Source {i}]\n"
                f"Recording: {hit.get('recording_name', 'Unknown Recording')}\n"
                f"Timestamp: {hit.get('timestamp') or 'N/A'}\n"
                f"Scores: {scores or 'no_scores'}\n\n"
                f"Excerpt:\n{hit['text'].strip()}"
            )

        return "\n\n".join(parts)

    @staticmethod
    def _build_sources(hits: List[dict]) -> List[SourceInfo]:
        """Return one source per unique (recording, timestamp) pair."""
        sources = {}
        for hit in hits:
            key = (hit["recording_name"], hit.get("timestamp"))
            sources.setdefault(
                key,
                SourceInfo(
                    recording_name=hit["recording_name"],
                    timestamp=hit.get("timestamp"),
                    chunk_id=hit["chunk_id"],
                ),
            )
        return list(sources.values())

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _call_llm(self, question: str, context: str, question_type: str = "general") -> str:
        """
        Generate an answer using OpenAI.
        """

        user_prompt = f"""
        Knowledge Base Excerpts:
        {context}

        User Question:
        {question}

        Question Type:
        {question_type}

        Answering instructions:
        - Answer only what is asked.
        - Use only information explicitly present in the excerpts.
        - If the question is about prerequisites, list only prerequisites.
        - If the question is about process/steps, give the steps in order.
        - If the question is about fields, list only the relevant fields.
        - If the question is broad, summarize only the relevant part.

        Format:
        Direct Answer:
        - bullet points answering the question directly

        Key Details:
        - supporting details only if present in the excerpts

        Important Notes:
        - constraints, warnings, dependencies, or conditions only if explicitly stated

        Omit any section that has no supporting information.
        """

        try:
            logger.info("Sending request to OpenAI...")

            response = self._openai.responses.create(
                model=settings.OPENAI_MODEL,
                input=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
            )

            answer = (response.output_text or "").strip()

            if not answer:
                logger.warning("OpenAI returned empty response.")
                return NOT_FOUND_MSG

            logger.info("Answer generated successfully via OpenAI.")
            return answer

        except Exception:
            logger.exception("Failed to generate answer using OpenAI.")
            raise HTTPException(
                status_code=500,
                detail="Failed to generate answer using OpenAI."
            )
