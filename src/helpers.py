import json
import os
import re


def format_timestamp(seconds) -> str:
    if seconds is None:
        return "00:00"
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    rem = seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{rem:02d}"
    return f"{minutes:02d}:{rem:02d}"


def load_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: str) -> None:
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def load_segments(source, missing_ok: bool = True):
    if not isinstance(source, str):
        return source
    if not os.path.exists(source):
        if missing_ok:
            return []
        raise FileNotFoundError(f"File not found: {source}")
    return load_json(source, default=[])


def parse_json_array(raw_text: str):
    """Extract a JSON array from raw LLM text, stripping markdown code fences if present."""
    cleaned = re.sub(r"```(?:json)?", "", raw_text or "").strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except Exception:
        pass

    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return None


def clean_llm_response(text: str) -> str:
    if not text:
        return ""
    text = re.sub(
        r"^(Here's|Here is|Based on the provided|Below is|According to the).*?:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^\s*---\s*", "", text)
    text = re.sub(r"^\s*###?\s*\*\*Answer.*?\*\*\s*:?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"([^\n])\n(#{1,6}\s+)", r"\1\n\n\2", text)
    text = re.sub(r"([^\n])\n([*\-]\s+)", r"\1\n\n\2", text)
    return text.strip()
