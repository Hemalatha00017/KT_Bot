"""
Test environment: a throwaway database and vector store, and a dummy API key,
so tests never touch real data in uploads/ or call OpenAI.
"""

import os
import sys
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="ktbot_tests_"))
os.environ["SQLITE_DB_PATH"] = str(_tmp / "test.db")
os.environ["CHROMA_PERSIST_DIR"] = str(_tmp / "chroma")
os.environ["OPENAI_API_KEY"] = "dummy-key-for-tests"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
