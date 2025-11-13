# app/config.py
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    MESSAGES_API_BASE: str = Field("https://november7-730026606190.europe-west1.run.app")
    MESSAGES_PAGE_SIZE: int = Field(100)

    LLM_PROVIDER: str = Field("groq")
    GROQ_MODEL: str = Field("llama-3.3-70b-versatile")
    OPENAI_MODEL: str = Field("gpt-4o-mini")
    OPENAI_EMBEDDING_MODEL: str = Field("text-embedding-3-small")

    INDEX_TTL_SECONDS: int = Field(300)

    OPENAI_API_KEY: str | None = None
    GROQ_API_KEY: str | None = None

    GRADIO_PORT: int = Field(7872)

    class Config:
        env_file = ".env"


settings = Settings()
