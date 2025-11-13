# app/llm_providers.py
from typing import Optional

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_groq import ChatGroq
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.embeddings import Embeddings

from .config import settings


def get_chat_model(provider: Optional[str] = None) -> BaseChatModel:
    """
    Adapter: switch between Groq (Llama 3.3) and OpenAI via a simple flag.
    """
    provider = (provider or settings.LLM_PROVIDER).lower()

    if provider == "openai":
        if not settings.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set")
        return ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=0.0,
            api_key=settings.OPENAI_API_KEY,  # 👈 pass key explicitly
        )

    if provider == "groq":
        if not settings.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set")
        return ChatGroq(
            model_name=settings.GROQ_MODEL,
            temperature=0.0,
            api_key=settings.GROQ_API_KEY,     # 👈 pass key explicitly
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")


def get_embeddings() -> Embeddings:
    """
    Embeddings adapter – for now we just use OpenAI embeddings.
    You can easily swap this later if you want a non-OpenAI embedding model.
    """
    if not settings.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set for embeddings")
    return OpenAIEmbeddings(
        model=settings.OPENAI_EMBEDDING_MODEL,
        api_key=settings.OPENAI_API_KEY,  # 👈 pass key explicitly
    )
