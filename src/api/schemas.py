from typing import Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=2, ge=1, le=10)
    api_key: Optional[str] = None


class SourceCitation(BaseModel):
    start: float
    end: float
    start_fmt: str
    end_fmt: str
    content: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]


class StatusResponse(BaseModel):
    has_vector_db: bool
    has_transcription: bool
    has_summary: bool
    has_tasks: bool
    num_segments: int
    youtube_url: str
    media_file_path: Optional[str] = None
    has_mistral_key: bool
    is_processing: bool
    processing_step: str
    error_message: Optional[str] = None


class IngestResponse(BaseModel):
    status: str
    message: str
    youtube_url: str
    media_file_path: Optional[str] = None
