# KT Chatbot

**An AI assistant that turns recorded Knowledge Transfer (KT) sessions into answers you can search.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6F61)
![OpenAI](https://img.shields.io/badge/OpenAI-answers-412991)

Upload KT videos and ask questions in plain language. The chatbot answers only from what was said in the recordings, and shows the recording and timestamp behind each answer.

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Using the app](#using-the-app)
- [API reference](#api-reference)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Security](#security)
- [Troubleshooting](#troubleshooting)
- [License](#license)
- [Author](#author)

## Features

- **Video to knowledge base:** upload `.mp4`, `.mkv`, `.avi` or `.mov` files, one or several at a time.
- **Local transcription:** speech is transcribed on your machine with faster-whisper.
- **Hybrid search:** semantic and keyword results are combined, then reranked.
- **Grounded answers:** answers that don't overlap enough with the retrieved text are replaced with a "not found" message.
- **Sources:** each answer lists the recording name and timestamp.
- **Follow-up questions:** "How does it work?" is understood using the previous question.
- **Chat history:** conversations are stored in SQLite.

## How it works

```mermaid
flowchart TD
    subgraph Ingest["1. Processing a recording"]
        A[KT video] --> B[Extract audio<br/>FFmpeg]
        B --> C[Transcribe<br/>faster-whisper]
        C --> D[Clean transcript]
        D --> E[Split into chunks]
        E --> F[Embed<br/>Sentence Transformers]
        F --> G[(ChromaDB)]
    end

    subgraph Ask["2. Answering a question"]
        Q[Question] --> R[Rewrite and expand]
        R --> S[Semantic search]
        R --> K[BM25 keyword search]
        S --> M[Reciprocal Rank Fusion]
        K --> M
        M --> N[Cross-encoder reranking]
        N --> O[Generate answer<br/>OpenAI]
        O --> V[Validate against context]
        V --> W[Answer with sources]
    end

    G --> S
    G --> K
```

## Tech stack

| Layer | Technology |
|---|---|
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript, Bootstrap 5 |
| Database | SQLite with SQLAlchemy |
| Speech-to-text | faster-whisper |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB |
| Keyword search | BM25 (`rank-bm25`) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Answer generation | OpenAI (`gpt-5-mini` by default) |

## Getting started

### Prerequisites

- Python 3.11 or newer
- [FFmpeg](https://ffmpeg.org/download.html), including `ffprobe`
- An [OpenAI API key](https://platform.openai.com/api-keys)
- Internet access on first use, to download the speech and embedding models

**Installing FFmpeg**

| System | Command |
|---|---|
| Windows | `winget install Gyan.FFmpeg` |
| macOS | `brew install ffmpeg` |
| Ubuntu / Debian | `sudo apt install ffmpeg` |

On Windows you can instead place `ffmpeg.exe` and `ffprobe.exe` in a folder named `ffmpeg/` in the project root. That folder is ignored by Git.

### 1. Clone the repository

```bash
git clone https://github.com/Hemalatha00017/KT_Bot.git
cd KT_Bot
```

### 2. Install

**Windows (PowerShell)**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
bash setup.sh
source venv/bin/activate
```

### 3. Add your API key

Open `.env` and set:

```text
OPENAI_API_KEY=your_openai_api_key
```

### 4. Run

```bash
uvicorn backend.main:app --reload
```

Open <http://127.0.0.1:8000>.

## Configuration

Settings are read from `.env`. Only the API key is required; blank lines use the default.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | none (**required**) | Used to generate answers |
| `OPENAI_MODEL` | `gpt-5-mini` | OpenAI model name |
| `WHISPER_MODEL_SIZE` | `small` | `tiny`, `base`, `small`, `medium` or `large-v2` |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `WHISPER_COMPUTE_TYPE` | `int8` | Precision used by faster-whisper |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers model |
| `CHUNK_SIZE_WORDS` | `180` | Words per transcript chunk |
| `CHUNK_OVERLAP_WORDS` | `40` | Words shared by neighbouring chunks |
| `DEBUG` | `false` | Verbose logging |

`.env.example` sets `WHISPER_MODEL_SIZE=base`, which is faster and suits development.

## Using the app

| Page | Address | What it does |
|---|---|---|
| Home | `/` | Statistics and navigation |
| Upload | `/upload` | Add recordings and follow their processing status |
| Chat | `/chat` | Ask questions and see sources |

A recording can be searched once its status is `completed`.

## API reference

Interactive documentation is available at `/docs` while the app is running.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/upload/video` | Upload one or more videos |
| `GET` | `/api/upload/recordings` | List recordings |
| `GET` | `/api/upload/recordings/{id}` | Get one recording |
| `DELETE` | `/api/upload/recordings/{id}` | Delete a recording and its data |
| `POST` | `/api/chat/ask` | Ask a question |
| `GET` | `/api/chat/sessions` | List chat sessions |
| `GET` | `/api/chat/history/{session_id}` | Get a session's messages |
| `DELETE` | `/api/chat/history/{session_id}` | Clear a session |
| `GET` | `/api/status/stats` | Recording and chunk counts |
| `GET` | `/api/status/health` | Health check |

```bash
curl -X POST http://127.0.0.1:8000/api/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "question": "How do I deploy the application?"}'
```

## Project structure

```text
KT_Bot/
├── backend/
│   ├── main.py            # Application setup and routing
│   ├── config.py          # Settings loaded from .env
│   ├── database/          # SQLAlchemy models and sessions
│   ├── models/            # Request and response schemas
│   ├── routers/           # Pages, upload, chat and status endpoints
│   └── services/          # Audio, transcription, search and RAG logic
├── frontend/
│   ├── static/            # CSS and JavaScript
│   └── templates/         # HTML pages
├── scripts/
│   └── check_video_processing.py
├── tests/
├── uploads/               # Runtime data, not committed
├── LICENSE
├── .env.example           # Template for your .env
├── requirements.txt
├── requirements-dev.txt
└── setup.sh               # macOS / Linux setup
```

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests use a temporary database and mocked models, so they need no API key. To check your FFmpeg installation:

```bash
python scripts/check_video_processing.py
```

## Security

- Keep your API key in `.env`. Git ignores it, along with recordings, transcripts and the database.
- If a key is ever committed, revoke it in the OpenAI dashboard. Deleting the file does not remove it from Git history.
- Transcription runs locally, but questions and the matching transcript excerpts are sent to OpenAI.
- The app has no login and accepts requests from any origin. Add authentication and restrict CORS before exposing it beyond your own machine.

## Troubleshooting

| Problem | Fix |
|---|---|
| `OPENAI_API_KEY is missing` | Create `.env` in the project root and set the key |
| `ffmpeg not found` | Install FFmpeg, add it to `PATH`, and restart the terminal |
| PowerShell blocks activation | Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` |
| Model download fails | Check your connection, and SSL certificates if behind a corporate proxy |
| Slow transcription | Use `WHISPER_MODEL_SIZE=base` or `tiny` |

## License

Released under the [MIT License](LICENSE). You may use, change and share this project, provided you keep the copyright and license notice.

## Author

Created and maintained by [**@Hemalatha00017**](https://github.com/Hemalatha00017).
