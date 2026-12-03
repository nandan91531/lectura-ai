from src import config


def get_llm(
    api_key: str | None = None,
    model_name: str = config.MISTRAL_MODEL,
    temperature: float = config.LLM_TEMPERATURE,
    **kwargs,
):
    from langchain_mistralai import ChatMistralAI

    key = config.get_mistral_key(api_key)
    if not key:
        raise ValueError("Mistral API Key is missing. Set it in .env or pass it in the request.")
    return ChatMistralAI(model=model_name, temperature=temperature, api_key=key, **kwargs)
