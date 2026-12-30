"""
KT Chatbot - Main FastAPI Application

Run from the project root:
    uvicorn backend.main:app --reload
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import settings
from backend.database.db import init_db
from backend.routers import chat, pages, status, upload

logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepare the database on startup and log shutdown."""
    logger.info("%s starting up (model: %s)", settings.APP_NAME, settings.OPENAI_MODEL)
    init_db()
    logger.info("Database ready.")
    yield
    logger.info("%s shutting down.", settings.APP_NAME)


def create_app() -> FastAPI:
    """Build the application: middleware, static files, then routes."""
    app = FastAPI(
        title=settings.APP_NAME,
        description="AI-powered Knowledge Transfer Chatbot",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.mount("/static", StaticFiles(directory=settings.STATIC_DIR), name="static")

    app.include_router(pages.router)
    app.include_router(upload.router, prefix="/api/upload", tags=["Upload"])
    app.include_router(chat.router, prefix="/api/chat", tags=["Chat"])
    app.include_router(status.router, prefix="/api/status", tags=["Status"])

    return app


app = create_app()
