import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from src.api.app import create_app
from src.api.routes import chat_with_lecture, get_status, health_check
from src.api.schemas import ChatRequest
from src.api.state import workspace_state


def _run_sync(coro):
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("Coroutine did not finish synchronously")


class TestApiLayer(unittest.TestCase):
    def test_app_registers_expected_routes(self):
        app = create_app()
        paths = set(app.openapi()["paths"].keys())
        for expected in (
            "/",
            "/health",
            "/api/status",
            "/api/ingest",
            "/api/chat",
            "/api/summary",
            "/api/transcript",
            "/api/tasks",
            "/api/tasks/reextract",
            "/api/export/pdf",
            "/api/export/txt",
        ):
            self.assertIn(expected, paths)

    def test_health_endpoint(self):
        payload = _run_sync(health_check())
        self.assertEqual(payload.status, "ok")
        self.assertEqual(payload.app, "Lectura AI")

    def test_status_endpoint_shape(self):
        payload = _run_sync(get_status())
        data = payload.model_dump()
        for key in (
            "has_vector_db",
            "has_transcription",
            "has_summary",
            "has_tasks",
            "num_segments",
            "is_processing",
            "processing_step",
        ):
            self.assertIn(key, data)

    def test_chat_requires_api_key(self):
        env_without_key = {k: v for k, v in os.environ.items() if k != "MISTRAL_API_KEY"}
        with patch.dict(os.environ, env_without_key, clear=True):
            workspace_state.runtime_api_key = None
            with self.assertRaises(HTTPException) as ctx:
                _run_sync(chat_with_lecture(ChatRequest(question="What is RAG?")))
            self.assertEqual(ctx.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
