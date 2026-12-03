from functools import lru_cache

from src import config


@lru_cache(maxsize=2)
def get_embeddings(model_name: str = config.EMBEDDING_MODEL):
    # Cache model in memory instead of reloading on every query
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model_name)
