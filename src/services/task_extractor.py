import logging
import re

from src import config
from src.helpers import load_segments, parse_json_array
from src.prompts import TASK_EXTRACTION_PROMPT
from src.rag.llm import get_llm

logger = logging.getLogger(__name__)


def extract_questions_and_tasks(
    transcription_input=config.TRANSCRIPTION_FILE,
    mistral_api_key: str | None = None,
    model_name: str = config.MISTRAL_MODEL,
) -> list[dict]:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    if not config.get_mistral_key(mistral_api_key):
        return []
    segments = load_segments(transcription_input)
    if not segments:
        return []

    lines = []
    for seg in segments:
        start = seg.get("start", 0)
        lines.append(f"[{int(start // 60):02d}:{int(start % 60):02d}] {seg.get('text', '')}")
    transcript = "\n".join(lines)[:14000]

    llm = get_llm(mistral_api_key, model_name, temperature=0.1)
    chain = ChatPromptTemplate.from_template(TASK_EXTRACTION_PROMPT) | llm | StrOutputParser()
    try:
        raw = chain.invoke({"transcript": transcript})
    except Exception as exc:
        logger.error("Task extraction failed: %s", exc)
        return []

    parsed = parse_json_array(raw)
    if parsed:
        return normalize_extracted_tasks(parsed)
    return normalize_extracted_tasks(_fallback_parse(raw))


def _fallback_parse(raw: str) -> list[dict]:
    cleaned = re.sub(r"```(?:json)?", "", raw).strip()
    tasks = []
    for line in cleaned.split("\n"):
        line = line.strip()
        if not line:
            continue
        ts_match = re.search(r"\[?(\d{1,2}:\d{2})\]?", line)
        low = line.lower()
        if "question" in low or "?" in line:
            t_type = "Question"
        elif "homework" in low or "assignment" in low or "task" in low:
            t_type = "Homework"
        else:
            t_type = "Discussion"
        text = re.sub(r"^[-\*\d\.\s]+", "", line)
        if len(text) > 10:
            tasks.append(
                {
                    "timestamp": ts_match.group(1) if ts_match else "00:00",
                    "type": t_type,
                    "task": text[:120],
                    "explanation": "Extracted from lecture discussion.",
                }
            )
    return tasks


def normalize_extracted_tasks(tasks) -> list[dict]:
    """Flatten nested task objects/lists from LLM responses into uniform string fields."""
    normalized = []
    if not isinstance(tasks, list):
        return normalized
    for item in tasks:
        if not isinstance(item, dict):
            continue
        ts = item.get("timestamp", "00:00")
        t_type = item.get("type", "Question")
        task_val = item.get("task", "")
        exp_val = item.get("explanation", "")

        if isinstance(task_val, list):
            for sub in task_val:
                if isinstance(sub, dict):
                    normalized.append(
                        {
                            "timestamp": sub.get("timestamp", ts),
                            "type": t_type,
                            "task": str(sub.get("task") or sub.get("explanation") or "Task Item"),
                            "explanation": str(sub.get("explanation", "")),
                        }
                    )
                elif isinstance(sub, str):
                    normalized.append(
                        {
                            "timestamp": ts,
                            "type": t_type,
                            "task": sub,
                            "explanation": str(exp_val) if isinstance(exp_val, str) else "",
                        }
                    )
        elif isinstance(task_val, dict):
            normalized.append(
                {
                    "timestamp": task_val.get("timestamp", ts),
                    "type": t_type,
                    "task": str(task_val.get("task") or task_val.get("explanation") or "Task Item"),
                    "explanation": str(task_val.get("explanation", "")),
                }
            )
        else:
            normalized.append(
                {
                    "timestamp": str(ts),
                    "type": str(t_type),
                    "task": str(task_val),
                    "explanation": str(exp_val) if exp_val else "",
                }
            )
    return normalized
