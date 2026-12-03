from src import config
from src.helpers import format_timestamp
from src.rag.vector_store import get_vector_store


def retrieve(question: str, top_k: int = config.TOP_K, **store_kwargs) -> list:
    k = min(top_k, config.TOP_K) if top_k else config.TOP_K
    return get_vector_store(**store_kwargs).similarity_search(question, k=k)


def build_context(results: list) -> tuple[str, list[dict]]:
    context_parts, sources, seen = [], [], set()

    for idx, doc in enumerate(results):
        start = doc.metadata.get("start", 0)
        end = doc.metadata.get("end", 0)
        start_fmt, end_fmt = format_timestamp(start), format_timestamp(end)

        context_parts.append(
            f"--- Source [{idx + 1}] (Timestamp: {start_fmt} to {end_fmt}) ---\n{doc.page_content}"
        )

        key = (round(start, 2), round(end, 2))
        if key not in seen:
            seen.add(key)
            sources.append(
                {
                    "start": start,
                    "end": end,
                    "start_fmt": start_fmt,
                    "end_fmt": end_fmt,
                    "content": doc.page_content,
                }
            )

    return "\n\n".join(context_parts), sources[: config.TOP_K]
