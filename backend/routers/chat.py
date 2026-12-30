"""
KT Chatbot - Chat Router
POST   /api/chat/ask                      → ask a question via RAG
GET    /api/chat/history/{session_id}     → fetch full message history
DELETE /api/chat/history/{session_id}     → clear a session
GET    /api/chat/sessions                 → list all chat sessions for sidebar
DELETE /api/chat/sessions                 → clear all sessions
"""

import logging

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from backend.database.db import get_db, ChatMessage, ChatSession
from backend.models.schemas import (
    ChatRequest,
    ChatResponse,
    ChatHistoryResponse,
)
from backend.services.rag_instance import rag_service

logger = logging.getLogger(__name__)
router = APIRouter()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_session_title(messages):
    """
    Use first user message as session title.
    """
    first_user = next((m for m in messages if m.role == "user"), None)
    if not first_user or not first_user.content:
        return "New Chat"

    text = first_user.content.strip()
    return text if len(text) <= 60 else text[:60].rstrip() + "..."


def _build_preview(messages):
    """
    Use last assistant message if available, else last message.
    """
    if not messages:
        return ""

    last_assistant = next((m for m in reversed(messages) if m.role == "assistant"), None)
    last_msg = last_assistant or messages[-1]

    if not last_msg.content:
        return ""

    text = last_msg.content.strip().replace("\n", " ")
    return text if len(text) <= 100 else text[:100].rstrip() + "..."


def _session_last_updated(session, messages):
    """
    Use latest message timestamp if available, else session created_at.
    """
    if messages:
        latest = max(
            (m.created_at for m in messages if getattr(m, "created_at", None)),
            default=None
        )
        if latest:
            return latest
    return session.created_at


# ─────────────────────────────────────────────────────────────────────────────
# Ask
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/ask", response_model=ChatResponse)
def ask(request: ChatRequest, db: Session = Depends(get_db)):
    """
    Process a user question through the RAG pipeline.

    Workflow:
    1. Upsert the chat session record.
    2. Persist the user message.
    3. Run RAG (retrieve → filter → generate).
    4. Persist the assistant reply.
    5. Return answer + sources to frontend.
    """
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if len(question) > 2000:
        raise HTTPException(status_code=400, detail="Question exceeds 2000 character limit.")

    # Upsert session
    session = db.query(ChatSession).filter_by(session_id=request.session_id).first()
    if not session:
        session = ChatSession(session_id=request.session_id)
        db.add(session)
        db.commit()
        db.refresh(session)

    # Earlier turns only, so follow-ups are rewritten against the previous question
    history = [
        {"role": m.role, "content": m.content}
        for m in db.query(ChatMessage)
        .filter_by(session_id=request.session_id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    ]

    # Save user message
    user_msg = ChatMessage(
        session_id=request.session_id,
        role="user",
        content=question,
    )
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)

    logger.info("[Chat] session=%s Q=%s", request.session_id[:12], question[:100])

    try:
        result = rag_service.answer(
            question,
            history=history,
        )

    except HTTPException as e:
        logger.warning(
            "[Chat] session=%s RAG failed with HTTP %s: %s",
            request.session_id[:12],
            e.status_code,
            e.detail,
        )
        raise e

    except Exception:
        logger.exception(
            "[Chat] session=%s Unexpected error during RAG answer generation.",
            request.session_id[:12],
        )
        raise HTTPException(
            status_code=500,
            detail="Unexpected error while processing the chat request."
        )

    # Compact source storage
    primary = result["sources"][0] if result["sources"] else None
    source_rec = primary.recording_name if primary else None
    source_ts = primary.timestamp if primary else None

    # Save assistant reply
    assistant_msg = ChatMessage(
        session_id=request.session_id,
        role="assistant",
        content=result["answer"],
        source_recording=source_rec,
        source_timestamp=source_ts,
    )
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)

    logger.info(
        "[Chat] session=%s chunks=%s score=%.3f",
        request.session_id[:12],
        result.get("chunks_used", 0),
        result.get("top_score", 0.0),
    )

    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        session_id=request.session_id,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Get full history for one session
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/history/{session_id}", response_model=ChatHistoryResponse)
def get_history(session_id: str, db: Session = Depends(get_db)):
    """
    Return all messages for a session, oldest first.
    Used by frontend to restore a conversation.
    """
    messages = (
        db.query(ChatMessage)
        .filter_by(session_id=session_id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    )

    return ChatHistoryResponse(
        session_id=session_id,
        messages=messages,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Clear one session
# ─────────────────────────────────────────────────────────────────────────────

@router.delete("/history/{session_id}")
def clear_history(session_id: str, db: Session = Depends(get_db)):
    """
    Delete all messages + session row for one chat session.
    """
    deleted_messages = db.query(ChatMessage).filter_by(session_id=session_id).delete()
    db.query(ChatSession).filter_by(session_id=session_id).delete()
    db.commit()

    logger.info(
        "[Chat] Cleared session %s (%d messages)",
        session_id[:12],
        deleted_messages,
    )

    return JSONResponse({
        "message": f"Cleared {deleted_messages} messages.",
        "session_id": session_id,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Clear all sessions
# ─────────────────────────────────────────────────────────────────────────────

@router.delete("/sessions")
def clear_all_sessions(db: Session = Depends(get_db)):
    """
    Delete all chat sessions and messages.
    Useful for 'Clear conversations' button in sidebar.
    """
    deleted_messages = db.query(ChatMessage).delete()
    deleted_sessions = db.query(ChatSession).delete()
    db.commit()

    logger.info(
        "[Chat] Cleared all sessions (%d sessions, %d messages)",
        deleted_sessions,
        deleted_messages,
    )

    return JSONResponse({
        "message": "All chat sessions cleared.",
        "deleted_sessions": deleted_sessions,
        "deleted_messages": deleted_messages,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar session list
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/sessions")
def list_sessions(db: Session = Depends(get_db)):
    """
    Return chat sessions for sidebar listing.

    Response format:
    [
      {
        "session_id": "...",
        "title": "...",
        "preview": "...",
        "message_count": 4,
        "created_at": "...",
        "last_updated": "..."
      }
    ]
    """
    sessions = (
        db.query(ChatSession)
        .order_by(ChatSession.created_at.desc())
        .all()
    )

    result = []

    for session in sessions:
        messages = (
            db.query(ChatMessage)
            .filter_by(session_id=session.session_id)
            .order_by(ChatMessage.created_at.asc())
            .all()
        )

        title = _build_session_title(messages)
        preview = _build_preview(messages)
        last_updated = _session_last_updated(session, messages)

        result.append({
            "session_id": session.session_id,
            "title": title,
            "preview": preview,
            "message_count": len(messages),
            "created_at": session.created_at.isoformat() if session.created_at else None,
            "last_updated": last_updated.isoformat() if last_updated else None,
        })

    # sort by latest updated descending so newest active chat stays on top
    result.sort(
        key=lambda x: x["last_updated"] or "",
        reverse=True
    )

    return result
