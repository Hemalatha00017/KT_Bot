"""
KT Chatbot - Chat Router Integration Tests
Uses FastAPI TestClient with mocked RAG service.
Run: venv/bin/python -m pytest tests/test_chat_router.py -v
"""

import sys
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from backend.main import app
from backend.database.db import init_db, SessionLocal, ChatMessage, ChatSession
from backend.models.schemas import SourceInfo


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def clean_db():
    """Reset DB tables between tests."""
    init_db()
    db = SessionLocal()
    db.query(ChatMessage).delete()
    db.query(ChatSession).delete()
    db.commit()
    db.close()
    yield
    db = SessionLocal()
    db.query(ChatMessage).delete()
    db.query(ChatSession).delete()
    db.commit()
    db.close()


@pytest.fixture
def mock_rag_good():
    """Patch the RAG singleton to return a clean answer."""
    with patch("backend.routers.chat.rag_service") as mock:
        mock.answer.return_value = {
            "answer":      "Run `docker compose up -d` from the project root.",
            "sources":     [SourceInfo(
                recording_name = "Recording_01.mp4",
                timestamp      = "00:14:22",
                chunk_id       = "Recording_01_chunk_003",
            )],
            "chunks_used": 3,
            "top_score":   0.92,
        }
        yield mock


@pytest.fixture
def mock_rag_not_found():
    with patch("backend.routers.chat.rag_service") as mock:
        mock.answer.return_value = {
            "answer":      "I couldn't find this information in the uploaded knowledge recordings.",
            "sources":     [],
            "chunks_used": 0,
            "top_score":   0.0,
        }
        yield mock


@pytest.fixture
def client():
    return TestClient(app)


SESSION = "test_session_abc123"


# ── POST /api/chat/ask ─────────────────────────────────────────────────────────

class TestAskEndpoint:

    def test_returns_200(self, client, mock_rag_good):
        r = client.post("/api/chat/ask", json={
            "session_id": SESSION, "question": "How do I deploy?"
        })
        assert r.status_code == 200

    def test_response_has_answer(self, client, mock_rag_good):
        r = client.post("/api/chat/ask", json={
            "session_id": SESSION, "question": "How do I deploy?"
        })
        assert "answer" in r.json()
        assert len(r.json()["answer"]) > 0

    def test_response_has_sources(self, client, mock_rag_good):
        r = client.post("/api/chat/ask", json={
            "session_id": SESSION, "question": "How do I deploy?"
        })
        sources = r.json()["sources"]
        assert isinstance(sources, list)
        assert sources[0]["recording_name"] == "Recording_01.mp4"
        assert sources[0]["timestamp"] == "00:14:22"

    def test_response_has_session_id(self, client, mock_rag_good):
        r = client.post("/api/chat/ask", json={
            "session_id": SESSION, "question": "How do I deploy?"
        })
        assert r.json()["session_id"] == SESSION

    def test_empty_question_returns_400(self, client, mock_rag_good):
        r = client.post("/api/chat/ask", json={
            "session_id": SESSION, "question": ""
        })
        assert r.status_code == 400

    def test_whitespace_question_returns_400(self, client, mock_rag_good):
        r = client.post("/api/chat/ask", json={
            "session_id": SESSION, "question": "   "
        })
        assert r.status_code == 400

    def test_question_too_long_returns_400(self, client, mock_rag_good):
        r = client.post("/api/chat/ask", json={
            "session_id": SESSION, "question": "x" * 2001
        })
        assert r.status_code == 400

    def test_messages_persisted_to_db(self, client, mock_rag_good):
        client.post("/api/chat/ask", json={
            "session_id": SESSION, "question": "How do I deploy?"
        })
        db = SessionLocal()
        msgs = db.query(ChatMessage).filter_by(session_id=SESSION).all()
        db.close()
        assert len(msgs) == 2
        assert msgs[0].role == "user"
        assert msgs[1].role == "assistant"

    def test_session_created_in_db(self, client, mock_rag_good):
        client.post("/api/chat/ask", json={
            "session_id": SESSION, "question": "Any question"
        })
        db = SessionLocal()
        session = db.query(ChatSession).filter_by(session_id=SESSION).first()
        db.close()
        assert session is not None

    def test_not_found_answer_still_200(self, client, mock_rag_not_found):
        r = client.post("/api/chat/ask", json={
            "session_id": SESSION, "question": "What is the meaning of life?"
        })
        assert r.status_code == 200
        assert "couldn't find" in r.json()["answer"]

    def test_source_stored_in_db(self, client, mock_rag_good):
        client.post("/api/chat/ask", json={
            "session_id": SESSION, "question": "Deploy question"
        })
        db = SessionLocal()
        assistant = (
            db.query(ChatMessage)
            .filter_by(session_id=SESSION, role="assistant")
            .first()
        )
        db.close()
        assert assistant.source_recording == "Recording_01.mp4"
        assert assistant.source_timestamp == "00:14:22"


    def test_follow_up_receives_earlier_turns_as_dicts(self, client, mock_rag_good):
        client.post("/api/chat/ask", json={"session_id": SESSION, "question": "What is X?"})
        client.post("/api/chat/ask", json={"session_id": SESSION, "question": "How does it work?"})
        history = mock_rag_good.answer.call_args.kwargs["history"]
        assert [m["role"] for m in history] == ["user", "assistant"]
        assert history[0]["content"] == "What is X?"


# ── GET /api/chat/history ──────────────────────────────────────────────────────

class TestHistoryEndpoint:

    def test_empty_history(self, client):
        r = client.get(f"/api/chat/history/{SESSION}")
        assert r.status_code == 200
        assert r.json()["messages"] == []

    def test_history_after_questions(self, client, mock_rag_good):
        client.post("/api/chat/ask", json={"session_id": SESSION, "question": "Q1"})
        client.post("/api/chat/ask", json={"session_id": SESSION, "question": "Q2"})
        r = client.get(f"/api/chat/history/{SESSION}")
        msgs = r.json()["messages"]
        assert len(msgs) == 4   # 2 user + 2 assistant

    def test_history_ordered_oldest_first(self, client, mock_rag_good):
        client.post("/api/chat/ask", json={"session_id": SESSION, "question": "First"})
        client.post("/api/chat/ask", json={"session_id": SESSION, "question": "Second"})
        msgs = client.get(f"/api/chat/history/{SESSION}").json()["messages"]
        assert msgs[0]["content"] == "First"
        assert msgs[0]["role"] == "user"

    def test_history_has_source_fields(self, client, mock_rag_good):
        client.post("/api/chat/ask", json={"session_id": SESSION, "question": "Q"})
        msgs = client.get(f"/api/chat/history/{SESSION}").json()["messages"]
        assistant = next(m for m in msgs if m["role"] == "assistant")
        assert "source_recording" in assistant
        assert assistant["source_recording"] == "Recording_01.mp4"


# ── DELETE /api/chat/history ───────────────────────────────────────────────────

class TestClearHistory:

    def test_clear_returns_200(self, client):
        r = client.delete(f"/api/chat/history/{SESSION}")
        assert r.status_code == 200

    def test_clear_removes_messages(self, client, mock_rag_good):
        client.post("/api/chat/ask", json={"session_id": SESSION, "question": "Q"})
        client.delete(f"/api/chat/history/{SESSION}")
        msgs = client.get(f"/api/chat/history/{SESSION}").json()["messages"]
        assert msgs == []

    def test_clear_reports_count(self, client, mock_rag_good):
        client.post("/api/chat/ask", json={"session_id": SESSION, "question": "Q"})
        r = client.delete(f"/api/chat/history/{SESSION}")
        assert r.json()["message"] == "Cleared 2 messages."


# ── GET /api/status/health ────────────────────────────────────────────────────

class TestHealthEndpoint:

    def test_health_returns_ok(self, client):
        r = client.get("/api/status/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
