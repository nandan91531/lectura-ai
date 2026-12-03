from types import SimpleNamespace
import unittest

from src.helpers import clean_llm_response, format_timestamp, parse_json_array
from src.rag.chunking import create_chunks
from src.rag.retriever import build_context
from src.services.task_extractor import normalize_extracted_tasks


class TestRagComponents(unittest.TestCase):
    def test_format_timestamp(self):
        self.assertEqual(format_timestamp(378.4), "06:18")
        self.assertEqual(format_timestamp(3725), "01:02:05")
        self.assertEqual(format_timestamp(None), "00:00")

    def test_chunking_overlap_and_timestamps(self):
        segs = [{"start": i * 5, "end": i * 5 + 5, "text": "x" * 100} for i in range(6)]
        chunks = create_chunks(segments_input=segs, output_file=None, max_chunk_size=250, overlap_segments=1)
        self.assertEqual(chunks[0]["metadata"], {"start": 0.0, "end": 15.0})
        self.assertEqual(chunks[1]["metadata"]["start"], 10.0)

    def test_parse_json_array(self):
        self.assertEqual(parse_json_array('```json\n[{"a": 1}]\n```'), [{"a": 1}])
        self.assertIsNone(parse_json_array("not json"))

    def test_clean_llm_response(self):
        raw = "Based on the provided lecture snippets:\n---\n**RAG** retrieves context."
        self.assertEqual(clean_llm_response(raw), "**RAG** retrieves context.")

    def test_build_context_deduplicates_sources(self):
        docs = [
            SimpleNamespace(page_content="First chunk", metadata={"start": 10.0, "end": 25.0}),
            SimpleNamespace(page_content="Duplicate chunk", metadata={"start": 10.0, "end": 25.0}),
            SimpleNamespace(page_content="Second chunk", metadata={"start": 30.0, "end": 45.0}),
        ]
        context_str, sources = build_context(docs)
        self.assertIn("Source [1]", context_str)
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0]["start_fmt"], "00:10")
        self.assertEqual(sources[1]["end_fmt"], "00:45")

    def test_normalize_extracted_tasks(self):
        raw_tasks = [
            {"timestamp": "01:20", "type": "Homework", "task": ["Task A", "Task B"], "explanation": "Practice"},
            {"timestamp": "02:00", "type": "Question", "task": "What is RAG?", "explanation": "Concept check"},
        ]
        normalized = normalize_extracted_tasks(raw_tasks)
        self.assertEqual(len(normalized), 3)
        self.assertTrue(all(isinstance(item["task"], str) for item in normalized))


if __name__ == "__main__":
    unittest.main()
