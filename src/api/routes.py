import json
import logging
import os
from pathlib import Path
import shutil
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from src import config
from src.api.schemas import ChatRequest, ChatResponse, HealthResponse, IngestResponse, StatusResponse
from src.api.state import workspace_state
from src.helpers import save_json
from src.rag.generation import ask_question
from src.rag.pipeline import run_ingest_pipeline
from src.services.exporter import generate_pdf_notes, generate_txt_export
from src.services.task_extractor import extract_questions_and_tasks

logger = logging.getLogger(__name__)
router = APIRouter()


def _run_background_ingest(
    audio_file: Optional[str],
    youtube_url: Optional[str],
    model_name: str,
    task: str,
    mistral_key: str,
) -> None:
    try:
        workspace_state.is_processing = True
        workspace_state.error_message = None

        def on_step(msg: str) -> None:
            workspace_state.processing_step = msg

        run_ingest_pipeline(
            audio_file=audio_file,
            youtube_url=youtube_url,
            model_name=model_name,
            task=task,
            mistral_key=mistral_key,
            on_step=on_step,
        )
        workspace_state.is_processing = False
        workspace_state.processing_step = "Completed"
    except Exception as exc:
        logger.exception("Ingestion pipeline failed")
        workspace_state.is_processing = False
        workspace_state.processing_step = "Error"
        workspace_state.error_message = str(exc)


@router.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = Path(config.STATIC_DIR) / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse("<h1>Lectura AI API Server is Running</h1>")


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    return HealthResponse(status="ok", app=config.APP_NAME, version=config.APP_VERSION)


@router.get("/api/status", response_model=StatusResponse, tags=["System"])
async def get_status():
    has_db = os.path.exists(config.CHROMA_DIR)
    has_trans = os.path.exists(config.TRANSCRIPTION_FILE)
    has_sum = os.path.exists(config.SUMMARY_FILE)
    has_tasks = os.path.exists(config.TASKS_FILE)

    num_segments = 0
    if has_trans:
        try:
            with open(config.TRANSCRIPTION_FILE, "r", encoding="utf-8") as f:
                num_segments = len(json.load(f))
        except Exception:
            pass

    return StatusResponse(
        has_vector_db=has_db,
        has_transcription=has_trans,
        has_summary=has_sum,
        has_tasks=has_tasks,
        num_segments=num_segments,
        youtube_url=workspace_state.youtube_url,
        media_file_path=workspace_state.media_file_path,
        has_mistral_key=bool(workspace_state.resolve_api_key()),
        is_processing=workspace_state.is_processing,
        processing_step=workspace_state.processing_step,
        error_message=workspace_state.error_message,
    )


@router.post("/api/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_media(
    background_tasks: BackgroundTasks,
    youtube_url: Optional[str] = Form(None),
    model_name: Optional[str] = Form(config.WHISPER_MODEL),
    task: Optional[str] = Form(config.WHISPER_TASK),
    api_key: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    mistral_key = workspace_state.resolve_api_key(api_key)
    if not mistral_key:
        raise HTTPException(status_code=400, detail="Mistral API Key is required.")

    if workspace_state.is_processing:
        raise HTTPException(status_code=400, detail="Processing is already running in background. Please wait.")

    try:
        audio_file = None
        if file and file.filename:
            safe_name = Path(file.filename).name
            save_path = os.path.join(config.DOWNLOADS_DIR, safe_name)
            with open(save_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            audio_file = save_path
            workspace_state.youtube_url = ""
            workspace_state.media_file_path = f"/downloads/{safe_name}"
        elif youtube_url:
            workspace_state.youtube_url = youtube_url
            workspace_state.media_file_path = None
        else:
            raise HTTPException(status_code=400, detail="Please provide a YouTube URL or upload a file.")

        background_tasks.add_task(
            _run_background_ingest,
            audio_file=audio_file,
            youtube_url=youtube_url if not audio_file else None,
            model_name=model_name or config.WHISPER_MODEL,
            task=task or config.WHISPER_TASK,
            mistral_key=mistral_key,
        )

        return IngestResponse(
            status="processing",
            message="Processing started in background!",
            youtube_url=workspace_state.youtube_url,
            media_file_path=workspace_state.media_file_path,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to schedule ingestion")
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/api/chat", response_model=ChatResponse, tags=["RAG"])
async def chat_with_lecture(req: ChatRequest):
    mistral_key = workspace_state.resolve_api_key(req.api_key)
    if not mistral_key:
        raise HTTPException(status_code=400, detail="Mistral API Key is required.")

    if not os.path.exists(config.CHROMA_DIR):
        raise HTTPException(status_code=400, detail="No processed lecture found. Ingest a video first.")

    try:
        answer, sources = ask_question(
            question=req.question,
            chroma_dir=config.CHROMA_DIR,
            collection_name=config.COLLECTION_NAME,
            mistral_api_key=mistral_key,
            top_k=req.top_k or config.TOP_K,
        )
        workspace_state.chat_history.append({"role": "user", "content": req.question})
        workspace_state.chat_history.append({"role": "assistant", "content": answer})
        return ChatResponse(answer=answer, sources=sources)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("RAG chat failed")
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/api/summary", tags=["Study Aids"])
async def get_summary():
    if os.path.exists(config.SUMMARY_FILE):
        with open(config.SUMMARY_FILE, "r", encoding="utf-8") as f:
            return {"summary": f.read()}
    return {"summary": "No summary generated yet."}


@router.get("/api/transcript", tags=["Study Aids"])
async def get_transcript():
    if os.path.exists(config.TRANSCRIPTION_FILE):
        with open(config.TRANSCRIPTION_FILE, "r", encoding="utf-8") as f:
            return {"transcript": json.load(f)}
    return {"transcript": []}


@router.get("/api/tasks", tags=["Study Aids"])
async def get_tasks():
    if os.path.exists(config.TASKS_FILE):
        with open(config.TASKS_FILE, "r", encoding="utf-8") as f:
            return {"tasks": json.load(f)}
    return {"tasks": []}


@router.post("/api/tasks/reextract", tags=["Study Aids"])
async def reextract_tasks(api_key: Optional[str] = Form(None)):
    mistral_key = workspace_state.resolve_api_key(api_key)
    if not mistral_key:
        raise HTTPException(status_code=400, detail="Mistral API Key is required.")

    if not os.path.exists(config.TRANSCRIPTION_FILE):
        raise HTTPException(status_code=400, detail="No transcription found. Ingest a video first.")

    try:
        extracted_tasks = extract_questions_and_tasks(
            transcription_input=config.TRANSCRIPTION_FILE,
            mistral_api_key=mistral_key,
        )
        save_json(extracted_tasks, config.TASKS_FILE)
        return {"status": "success", "tasks": extracted_tasks}
    except Exception as exc:
        logger.exception("Task re-extraction failed")
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/api/export/pdf", tags=["Exports"])
async def export_pdf():
    summary_str = ""
    if os.path.exists(config.SUMMARY_FILE):
        with open(config.SUMMARY_FILE, "r", encoding="utf-8") as f:
            summary_str = f.read()

    pdf_path = generate_pdf_notes(
        video_title=workspace_state.youtube_url or "Uploaded Lecture File",
        summary_text=summary_str,
        chat_history=workspace_state.chat_history,
        output_path=config.PDF_EXPORT_FILE,
    )
    return FileResponse(pdf_path, media_type="application/pdf", filename="Lecture_Notes.pdf")


@router.get("/api/export/txt", tags=["Exports"])
async def export_txt():
    t_data = []
    if os.path.exists(config.TRANSCRIPTION_FILE):
        with open(config.TRANSCRIPTION_FILE, "r", encoding="utf-8") as f:
            t_data = json.load(f)

    sum_str = ""
    if os.path.exists(config.SUMMARY_FILE):
        with open(config.SUMMARY_FILE, "r", encoding="utf-8") as f:
            sum_str = f.read()

    txt_content = generate_txt_export(sum_str, t_data, workspace_state.chat_history)
    return HTMLResponse(content=txt_content, media_type="text/plain")
