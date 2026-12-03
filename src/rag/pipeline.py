import logging

from src import config
from src.helpers import save_json
from src.rag.chunking import create_chunks
from src.rag.ingestion import ingest
from src.rag.vector_store import build_vector_store
from src.services.summarizer import generate_summary
from src.services.task_extractor import extract_questions_and_tasks

logger = logging.getLogger(__name__)


def run_ingest_pipeline(
    audio_file: str | None = None,
    youtube_url: str | None = None,
    model_name: str = config.WHISPER_MODEL,
    task: str = config.WHISPER_TASK,
    mistral_key: str | None = None,
    on_step=None,
) -> list[dict]:
    step = on_step or (lambda msg: None)

    logger.info("Running pipeline (youtube=%s, file=%s)", youtube_url, audio_file)
    segments = ingest(
        audio_file=audio_file,
        youtube_url=youtube_url,
        model_name=model_name,
        task=task,
        on_step=step,
    )

    step("Building Vector Database...")
    chunks = create_chunks(segments_input=segments)
    build_vector_store(chunks_input=chunks)

    step("Generating AI Summary...")
    generate_summary(transcription_input=segments, mistral_api_key=mistral_key)

    step("Extracting Questions & Study Tasks...")
    tasks = extract_questions_and_tasks(transcription_input=segments, mistral_api_key=mistral_key)
    save_json(tasks, config.TASKS_FILE)

    return segments


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.rag.pipeline <youtube_url | audio_file>")
        sys.exit(1)
    arg = sys.argv[1]
    is_url = arg.startswith("http")
    run_ingest_pipeline(
        audio_file=None if is_url else arg,
        youtube_url=arg if is_url else None,
        on_step=print,
    )
    print("Pipeline completed.")
