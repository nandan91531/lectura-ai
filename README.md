# Lectura AI — Lecture RAG Study Assistant

Turn YouTube lectures or uploaded audio/video files into timestamped transcripts, structured study summaries, extracted assignments/questions, and an interactive Q&A assistant backed by Retrieval-Augmented Generation (RAG).

## How It Works

1. **Ingestion (`src/rag/ingestion.py`)** — Downloads YouTube audio via `yt-dlp` (or accepts an uploaded file), converts it to 16kHz mono WAV using `ffmpeg` / `pydub`, splits it into chunks, and transcribes with OpenAI Whisper.
2. **Chunking & Indexing (`src/rag/chunking.py`, `src/rag/vector_store.py`)** — Groups transcript segments into overlapping character-bounded chunks with start/end timestamps, embeds them with `sentence-transformers/all-MiniLM-L6-v2`, and stores them in ChromaDB.
3. **Grounded RAG Q&A (`src/rag/retriever.py`, `src/rag/generation.py`)** — Retrieves the top-k matching chunks and prompts Mistral AI to answer strictly from the retrieved lecture context with timestamp citations.
4. **Study Aids & Export (`src/services/`)** — Generates map-reduce summaries, extracts questions/homework tasks, and exports notes as PDF (`fpdf2`) or plain text.

## Project Structure

```text
rag-based-ai/
├── server.py                  # ASGI entrypoint (uvicorn server:app)
├── requirements.txt           # Python dependencies
├── Dockerfile                 # CPU-only PyTorch + pre-cached models
├── docker-compose.yml         # Local Docker setup
├── render.yaml                # Render deployment blueprint
├── .env.example               # Environment variable template
│
├── src/
│   ├── config.py              # Paths, model names, and RAG settings
│   ├── prompts.py             # Prompt templates
│   ├── helpers.py             # Timestamp formatting, JSON I/O, response cleanup
│   ├── rag/
│   │   ├── ingestion.py       # Audio download, conversion, chunking & Whisper
│   │   ├── chunking.py        # Overlapping timestamped transcript chunks
│   │   ├── embeddings.py      # Cached HuggingFace embeddings
│   │   ├── vector_store.py    # ChromaDB setup and indexing
│   │   ├── retriever.py       # Similarity search & citation builder
│   │   ├── llm.py             # Mistral AI client
│   │   ├── generation.py      # RAG QA chain
│   │   └── pipeline.py        # Full indexing pipeline
│   ├── services/
│   │   ├── summarizer.py      # Map-reduce lecture summary
│   │   ├── task_extractor.py  # Instructor questions & homework extraction
│   │   └── exporter.py        # PDF and TXT export
│   └── api/
│       ├── app.py             # FastAPI app setup & middleware
│       ├── routes.py          # REST & health endpoints
│       ├── schemas.py         # Pydantic request/response models
│       └── state.py           # Active session state
│
├── scripts/
│   └── chat_cli.py            # Terminal RAG chatbot
├── tests/
│   ├── test_rag.py            # Unit tests for RAG helpers & chunking
│   └── test_api.py            # FastAPI route & schema tests
├── static/index.html          # Web UI
├── data/                      # Generated transcripts, summaries & ChromaDB
└── downloads/                 # Uploaded media & exported PDFs
```

## Setup & Running Locally

### Prerequisites
- Python 3.10+
- `ffmpeg` installed and available on `PATH`
- A Mistral AI API key (`MISTRAL_API_KEY`)

### Install & Run

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # add your MISTRAL_API_KEY

uvicorn server:app --reload
```

Open `http://localhost:8000` for the web UI, or `http://localhost:8000/docs` for Swagger API docs.

### CLI Usage

```bash
python -m src.rag.pipeline "https://youtu.be/..."   # run full indexing pipeline
python -m scripts.chat_cli                          # interactive terminal chat
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Web frontend |
| `GET` | `/health` | Health check |
| `GET` | `/api/status` | Indexing & background job status |
| `POST` | `/api/ingest` | Start YouTube URL or file ingestion |
| `POST` | `/api/chat` | Ask a question with timestamped sources |
| `GET` | `/api/summary` | Get generated lecture summary |
| `GET` | `/api/transcript` | Get timestamped transcript segments |
| `GET` | `/api/tasks` | Get extracted questions & tasks |
| `POST` | `/api/tasks/reextract` | Re-run task extraction |
| `GET` | `/api/export/pdf` | Download study notes as PDF |
| `GET` | `/api/export/txt` | Download study notes as TXT |

## Docker & Render Deployment

```bash
docker compose up --build
```

For Render, connect the GitHub repository (Render detects `Dockerfile` and `render.yaml`), set `MISTRAL_API_KEY` in Environment Variables, and deploy.

## Running Tests

```bash
python -m unittest discover -s tests -v
```
