"""
KT Chatbot - Central Configuration

Every setting can be overridden by an environment variable or a line in `.env`
(see `.env.example`). Secrets are never given a default value here.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # a blank line in .env falls back to the default
        extra="ignore",
    )

    # --- App ---
    APP_NAME: str = "KT Chatbot"
    DEBUG: bool = False

    # --- Paths ---
    BASE_DIR: Path = BASE_DIR
    STATIC_DIR: Path = BASE_DIR / "frontend" / "static"
    TEMPLATES_DIR: Path = BASE_DIR / "frontend" / "templates"
    UPLOAD_VIDEOS_DIR: Path = UPLOADS_DIR / "videos"
    UPLOAD_AUDIO_DIR: Path = UPLOADS_DIR / "audio"
    UPLOAD_TRANSCRIPTS_DIR: Path = UPLOADS_DIR / "transcripts"
    UPLOAD_EMBEDDINGS_DIR: Path = UPLOADS_DIR / "embeddings"
    DATABASE_DIR: Path = UPLOADS_DIR / "database"

    # --- Database ---
    SQLITE_DB_PATH: str = str(UPLOADS_DIR / "database" / "kt_chatbot.db")

    # --- ChromaDB ---
    CHROMA_PERSIST_DIR: str = str(UPLOADS_DIR / "embeddings")
    CHROMA_COLLECTION_NAME: str = "kt_recordings"

    # --- Embeddings ---
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # --- Speech-to-text (faster-whisper) ---
    WHISPER_MODEL_SIZE: str = "small"  # tiny | base | small | medium | large-v2
    WHISPER_DEVICE: str = "cpu"  # cpu | cuda
    WHISPER_COMPUTE_TYPE: str = "int8"

    # --- Chunking ---
    CHUNK_SIZE_WORDS: int = 180
    CHUNK_OVERLAP_WORDS: int = 40

    # --- Retrieval ---
    TOP_K_CHUNKS: int = 15

    # --- OpenAI ---
    OPENAI_API_KEY: str = ""  # required; set it in .env, never here
    OPENAI_MODEL: str = "gpt-5-mini"

    # --- Filler words removed during transcript cleaning ---
    FILLER_WORDS: list[str] = ["uh", "um", "hmm", "hm", "okay", "actually", "like", "you know"]

    # --- Allowed video extensions ---
    ALLOWED_VIDEO_EXTENSIONS: set[str] = {".mp4", ".mkv", ".avi", ".mov"}

    def ensure_directories(self) -> None:
        """Create the runtime data folders if they don't exist yet."""
        for directory in (
            self.UPLOAD_VIDEOS_DIR,
            self.UPLOAD_AUDIO_DIR,
            self.UPLOAD_TRANSCRIPTS_DIR,
            self.UPLOAD_EMBEDDINGS_DIR,
            self.DATABASE_DIR,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
