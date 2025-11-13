# app/qa_chain.py
from typing import Optional, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.documents import Document

from .llm_providers import get_chat_model
from .message_index import message_index


def _format_docs(docs: List[Document]) -> str:
    lines = []
    for d in docs:
        md = d.metadata or {}
        user = md.get("user_name", "unknown")
        ts = md.get("timestamp", "")
        lines.append(f"[{user} @ {ts}]\n{d.page_content}")
    text = "\n\n".join(lines)
    print("---- RETRIEVED CONTEXT ----")
    print(text[:4000])  # avoid insane logs
    print("---------------------------")
    return text


def build_qa_chain(provider: Optional[str] = None):
    """
    Question → docs (user-based retrieval + semantic fallback) → LLM answer.
    """
    llm = get_chat_model(provider)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You answer questions about members based ONLY on the provided messages.\n\n"
                    "Context messages:\n{context}\n\n"
                    "Rules:\n"
                    "- Use the messages to infer the answer (dates, counts, preferences, etc.).\n"
                    "- If there truly is not enough information in the messages, reply exactly:\n"
                    "  'I don't know based on the available messages.'\n"
                    "- Be concise and answer directly.\n"
                    "- Pay attention to user names (e.g., Layla, Vikram Desai, Amira).\n"
                ),
            ),
            ("human", "{question}"),
        ]
    )

    def retrieve(question: str) -> List[Document]:
        return message_index.find_docs_for_question(question)

    context_chain = RunnableLambda(retrieve) | RunnableLambda(_format_docs)

    chain = (
        {
            "question": RunnablePassthrough(),
            "context": context_chain,
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain
