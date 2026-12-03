import logging
import os

from src import config
from src.helpers import load_segments
from src.rag.embeddings import get_embeddings

logger = logging.getLogger(__name__)


def vector_db_exists(chroma_dir: str = config.CHROMA_DIR) -> bool:
    return os.path.exists(chroma_dir)


def get_vector_store(
    chroma_dir: str = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
    embedding_model: str = config.EMBEDDING_MODEL,
):
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(embedding_model),
        persist_directory=chroma_dir,
    )


def build_vector_store(
    chunks_input=config.DOCUMENTS_FILE,
    chroma_dir: str = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
    embedding_model: str = config.EMBEDDING_MODEL,
    reset: bool = True,
):
    from langchain_core.documents import Document

    data = load_segments(chunks_input, missing_ok=False)
    documents = [Document(page_content=d["text"], metadata=d["metadata"]) for d in data]

    store = get_vector_store(chroma_dir, collection_name, embedding_model)

    if reset:
        try:
            existing_ids = store.get()["ids"]
            if existing_ids:
                store.delete(ids=existing_ids)
        except Exception as exc:
            logger.warning("Could not clear old Chroma records: %s", exc)

    store.add_documents(documents)
    logger.info("Indexed %d chunks into %s", len(documents), chroma_dir)
    return store


if __name__ == "__main__":
    build_vector_store()
    print(f"Vector DB ready -> {config.CHROMA_DIR}")
