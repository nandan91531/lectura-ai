import os

from src import config
from src.helpers import load_segments
from src.prompts import CHUNK_SUMMARY_PROMPT, FINAL_SUMMARY_PROMPT
from src.rag.llm import get_llm


def generate_summary(
    transcription_input=config.TRANSCRIPTION_FILE,
    output_file: str | None = config.SUMMARY_FILE,
    mistral_api_key: str | None = None,
    model_name: str = config.MISTRAL_MODEL,
    progress_callback=None,
) -> str:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    llm = get_llm(mistral_api_key, model_name, temperature=0.2)
    documents = load_segments(transcription_input, missing_ok=False)

    full_text = " ".join(doc.get("text", "") for doc in documents)
    if not full_text.strip():
        return "No text available to summarize."

    # Map-reduce summarization for long transcripts
    chunks = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200).split_text(full_text)
    chunk_chain = ChatPromptTemplate.from_template(CHUNK_SUMMARY_PROMPT) | llm | StrOutputParser()

    summaries = []
    total = len(chunks)
    for idx, chunk in enumerate(chunks):
        if progress_callback:
            progress_callback(idx, total, f"Summarizing section {idx + 1}/{total}...")
        summaries.append(chunk_chain.invoke({"text": chunk}))

    if progress_callback:
        progress_callback(total, total, "Generating final synthesized summary...")
    final_chain = ChatPromptTemplate.from_template(FINAL_SUMMARY_PROMPT) | llm | StrOutputParser()
    final_summary = final_chain.invoke({"text": "\n\n".join(summaries)})

    if output_file:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(final_summary)
    return final_summary


if __name__ == "__main__":
    print(generate_summary())
