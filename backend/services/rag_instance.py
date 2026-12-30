"""
Shared RAG service singleton.
Used by chat router and processing pipeline so they stay in sync.
"""

from backend.services.rag_service import RAGService

rag_service = RAGService()
