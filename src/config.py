import os
from dotenv import load_dotenv

load_dotenv()

APP_NAME = "Lectura AI"
APP_VERSION = "2.0.0"

# Paths
DATA_DIR = os.getenv("DATA_DIR", "data")
DOWNLOADS_DIR = os.getenv("DOWNLOADS_DIR", "downloads")
STATIC_DIR = os.getenv("STATIC_DIR", "static")
AUDIO_CHUNKS_DIR = os.path.join(DOWNLOADS_DIR, "audio_chunks")

TRANSCRIPTION_FILE = os.path.join(DATA_DIR, "transcription.json")
DOCUMENTS_FILE = os.path.join(DATA_DIR, "documents.json")
SUMMARY_FILE = os.path.join(DATA_DIR, "summary.txt")
TASKS_FILE = os.path.join(DATA_DIR, "extracted_tasks.json")
PDF_EXPORT_FILE = os.path.join(DOWNLOADS_DIR, "Lecture_Notes.pdf")
CHROMA_DIR = os.path.join(DATA_DIR, "vector_db")

# Whisper / audio
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_TASK = os.getenv("WHISPER_TASK", "transcribe")
AUDIO_CHUNK_MINUTES = int(os.getenv("AUDIO_CHUNK_MINUTES", "10"))

# Chunking & retrieval
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "250"))
CHUNK_OVERLAP_SEGMENTS = int(os.getenv("CHUNK_OVERLAP_SEGMENTS", "1"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "youtube_transcript")
TOP_K = int(os.getenv("TOP_K", "2"))

# LLM (Mistral)
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "ministral-3b-2512")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
DEFAULT_YOUTUBE_URL = os.getenv(
    "DEFAULT_YOUTUBE_URL",
    "https://youtu.be/XN3xNJvWXsc?si=3BKO-0-kD-eylrFEW",
)


def get_mistral_key(override: str | None = None) -> str | None:
    return override or os.getenv("MISTRAL_API_KEY")


def ensure_dirs() -> None:
    for folder in (DATA_DIR, DOWNLOADS_DIR, STATIC_DIR):
        os.makedirs(folder, exist_ok=True)
