#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# KT Chatbot — Environment Setup Script
# Run once after cloning: bash setup.sh
# ─────────────────────────────────────────────────────────────────────────────
set -e

echo ""
echo "╔══════════════════════════════════════╗"
echo "║    KT Chatbot — Environment Setup    ║"
echo "╚══════════════════════════════════════╝"
echo ""

# ── 1. Python version check ───────────────────────────────────────────────────
echo "▶ Checking Python version..."
PYTHON=$(command -v python3 || command -v python)
PY_VER=$($PYTHON --version 2>&1)
echo "  Found: $PY_VER"

# ── 2. ffmpeg check ───────────────────────────────────────────────────────────
echo "▶ Checking ffmpeg..."
if command -v ffmpeg &> /dev/null; then
    echo "  Found: $(ffmpeg -version 2>&1 | head -1)"
else
    echo "  ❌ ffmpeg not found!"
    echo "     Install it:"
    echo "       Ubuntu/Debian:  sudo apt install ffmpeg"
    echo "       macOS:          brew install ffmpeg"
    echo "       Windows:        https://ffmpeg.org/download.html"
    exit 1
fi

# ── 3. Virtual environment ────────────────────────────────────────────────────
echo "▶ Creating virtual environment..."
$PYTHON -m venv venv
echo "  Created venv/"

# ── 4. Upgrade pip ────────────────────────────────────────────────────────────
echo "▶ Upgrading pip..."
venv/bin/pip install --upgrade pip --quiet

# ── 5. Install dependencies ───────────────────────────────────────────────────
echo "▶ Installing dependencies (this may take a few minutes)..."
venv/bin/pip install -r requirements.txt --quiet
echo "  All packages installed."

# ── 6. Copy .env if missing ───────────────────────────────────────────────────
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo ""
    echo "  ⚠️  .env file created from .env.example"
    echo "  ➡  IMPORTANT: Open .env and set your OPENAI_API_KEY before starting."
    echo ""
fi

# ── 7. Create upload directories ─────────────────────────────────────────────
mkdir -p uploads/{videos,audio,transcripts,embeddings,database}
echo "  Upload directories ready."

# ── 8. Done ───────────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════╗"
echo "║           Setup Complete ✅           ║"
echo "╚══════════════════════════════════════╝"
echo ""
echo "  Next steps:"
echo "  1. Edit .env → add your OPENAI_API_KEY"
echo "  2. Run:  venv/bin/uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000"
echo "  3. Open: http://localhost:8000"
echo ""
