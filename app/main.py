# app/main.py
from typing import Optional

import logging

from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel

from .qa_chain import build_qa_chain
from .message_index import message_index
from .config import settings

logger = logging.getLogger("member_qa")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Member QA Service",
    version="0.1.0",
    description="Question-answering over November7 /messages API.",
)


class AskRequest(BaseModel):
    question: str
    provider: Optional[str] = None  # "groq" | "openai"


class AskResponse(BaseModel):
    answer: str


@app.get("/healthz")
def health():
    return {
        "status": "ok",
        "indexed_messages": message_index.total_messages,
        "llm_provider": settings.LLM_PROVIDER,
    }


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    try:
        chain = build_qa_chain(provider=body.provider)
        answer = await chain.ainvoke(body.question)
    except Exception as e:
        logger.exception("Error while answering question")
        raise HTTPException(status_code=500, detail="Internal error") from e

    return AskResponse(answer=answer)


@app.get("/ask", response_model=AskResponse)
async def ask_get(
    question: str = Query(..., description="Natural language question"),
    provider: Optional[str] = Query(
        None, description="LLM provider: 'groq' or 'openai'"
    ),
):
    body = AskRequest(question=question, provider=provider)
    return await ask(body)
