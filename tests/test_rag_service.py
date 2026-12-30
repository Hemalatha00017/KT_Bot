"""
KT Chatbot - RAG Service Tests
The vector store, reranker and OpenAI client are mocked: no network, no GPU.
Run: python -m pytest tests/test_rag_service.py -v
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from backend.services.answer_validator import AnswerValidator
from backend.services.bm25_service import BM25Service
from backend.services.conversation_memory import ConversationMemory
from backend.services.query_expander import QueryExpander
from backend.services.rag_service import NOT_FOUND_MSG, RAGService
from backend.services.rrf import ReciprocalRankFusion

TEXT = "Run docker compose up to deploy the application."


def make_chunk(idx=0, recording="Rec.mp4", timestamp="00:02:00", text=TEXT, score=0.85):
    return {
        "chunk_id": f"{recording}_chunk_{idx:03d}",
        "text": text,
        "recording_name": recording,
        "timestamp": timestamp,
        "score": score,
    }


def fake_rerank(question, hits, top_k=4):
    """Keep the incoming order, with descending scores."""
    return [{**h, "rerank_score": 0.9 - i * 0.1} for i, h in enumerate(hits)][:top_k]


@pytest.fixture
def svc():
    service = RAGService.__new__(RAGService)
    service._chroma = MagicMock()
    service._chroma.query.return_value = [make_chunk()]
    service._reranker = MagicMock()
    service._reranker.rerank.side_effect = fake_rerank
    service._openai = MagicMock()
    service._openai.responses.create.return_value.output_text = f"  {TEXT}  "
    service._bm25 = BM25Service()
    service._rrf = ReciprocalRankFusion()
    service._expander = QueryExpander()
    service._memory = ConversationMemory()
    service._validator = AnswerValidator()
    return service


class TestAnswer:

    def test_returns_stripped_answer_with_source(self, svc):
        result = svc.answer("How do I deploy?")
        assert result["answer"] == TEXT
        assert result["chunks_used"] == 1
        assert result["top_score"] == pytest.approx(0.9)
        assert result["sources"][0].recording_name == "Rec.mp4"
        assert result["sources"][0].timestamp == "00:02:00"

    def test_no_hits_skips_the_llm(self, svc):
        svc._chroma.query.return_value = []
        result = svc.answer("How do I deploy?")
        assert result["answer"] == NOT_FOUND_MSG
        assert result["sources"] == []
        svc._openai.responses.create.assert_not_called()

    def test_unsupported_answer_is_rejected(self, svc):
        svc._openai.responses.create.return_value.output_text = (
            "Bananas contain potassium while oranges provide vitamins."
        )
        assert svc.answer("How do I deploy?")["answer"] == NOT_FOUND_MSG

    def test_empty_llm_response_is_not_found(self, svc):
        svc._openai.responses.create.return_value.output_text = ""
        assert svc.answer("How do I deploy?")["answer"] == NOT_FOUND_MSG

    def test_context_is_limited_to_top_chunks(self, svc):
        svc._chroma.query.return_value = [make_chunk(i) for i in range(8)]
        assert svc.answer("deploy")["chunks_used"] == RAGService.MAX_CONTEXT_CHUNKS

    def test_same_recording_and_timestamp_deduplicated(self, svc):
        svc._chroma.query.return_value = [
            make_chunk(0),
            make_chunk(1),
            make_chunk(2, timestamp="00:10:00"),
        ]
        assert len(svc.answer("deploy")["sources"]) == 2

    def test_follow_up_searches_with_previous_question(self, svc):
        history = [
            {"role": "user", "content": "What is the billing module?"},
            {"role": "assistant", "content": "It creates invoices."},
        ]
        svc.answer("How does it work?", history=history)
        searched = svc._chroma.query.call_args.kwargs["question"]
        assert "billing module" in searched

    def test_llm_failure_raises_http_500(self, svc):
        svc._openai.responses.create.side_effect = RuntimeError("down")
        with patch.object(RAGService._call_llm.retry, "sleep"):
            with pytest.raises(HTTPException) as err:
                svc.answer("How do I deploy?")
        assert err.value.status_code == 500
        assert svc._openai.responses.create.call_count == 3


class TestSetup:

    def test_missing_api_key_raises(self):
        with patch("backend.services.rag_service.settings") as mock_settings:
            mock_settings.OPENAI_API_KEY = ""
            with pytest.raises(ValueError, match="OPENAI_API_KEY"):
                RAGService()

    def test_bm25_handles_empty_knowledge_base(self):
        bm25 = BM25Service()
        bm25.build([])
        assert bm25.search("anything") == []

    def test_context_lists_numbered_sources(self):
        context = RAGService._build_context([make_chunk(0), make_chunk(1)])
        assert "[Source 1]" in context and "[Source 2]" in context
        assert "Rec.mp4" in context and TEXT in context
