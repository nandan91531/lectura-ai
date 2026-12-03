from src import config
from src.helpers import clean_llm_response
from src.prompts import RAG_HUMAN_PROMPT, RAG_SYSTEM_PROMPT
from src.rag.llm import get_llm
from src.rag.retriever import build_context, retrieve
from src.rag.vector_store import vector_db_exists


def ask_question(
    question: str,
    chroma_dir: str = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
    embedding_model: str = config.EMBEDDING_MODEL,
    mistral_api_key: str | None = None,
    model_name: str = config.MISTRAL_MODEL,
    top_k: int = config.TOP_K,
    temperature: float = config.LLM_TEMPERATURE,
) -> tuple[str, list[dict]]:
    from langchain_core.prompts import ChatPromptTemplate

    llm = get_llm(mistral_api_key, model_name, temperature, max_tokens=config.LLM_MAX_TOKENS)

    if not vector_db_exists(chroma_dir):
        return "Vector database not found. Please upload or ingest a lecture video/audio first.", []

    results = retrieve(
        question,
        top_k=top_k,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        embedding_model=embedding_model,
    )
    if not results:
        return "No relevant information found in the video transcript for your question.", []

    context_str, sources = build_context(results)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", RAG_HUMAN_PROMPT),
        ]
    )
    response = llm.invoke(prompt.format_messages(context=context_str, question=question))

    return clean_llm_response(response.content), sources
