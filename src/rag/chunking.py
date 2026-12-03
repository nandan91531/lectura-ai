from src import config
from src.helpers import load_segments, save_json


def _make_doc(segments: list[dict]) -> dict:
    return {
        "text": " ".join(s["text"] for s in segments),
        "metadata": {
            "start": float(segments[0]["start"]),
            "end": float(segments[-1]["end"]),
        },
    }


def create_chunks(
    segments_input=config.TRANSCRIPTION_FILE,
    output_file: str | None = config.DOCUMENTS_FILE,
    max_chunk_size: int = config.CHUNK_MAX_CHARS,
    overlap_segments: int = config.CHUNK_OVERLAP_SEGMENTS,
) -> list[dict]:
    segments = load_segments(segments_input, missing_ok=False)

    chunks, current, current_len = [], [], 0
    for seg in segments:
        current.append(seg)
        current_len += len(seg["text"])
        if current_len >= max_chunk_size:
            chunks.append(_make_doc(current))
            # Keep last N segments as overlap so context doesn't break at chunk boundaries
            current = current[-overlap_segments:] if overlap_segments > 0 else []
            current_len = sum(len(s["text"]) for s in current)

    if current:
        chunks.append(_make_doc(current))

    if output_file:
        save_json(chunks, output_file)
    return chunks


if __name__ == "__main__":
    print(f"{len(create_chunks())} chunks -> {config.DOCUMENTS_FILE}")
