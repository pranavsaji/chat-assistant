# app/message_index.py

import threading
import time
from typing import List, Dict, Any, Optional

import httpx
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from .config import settings
from .llm_providers import get_embeddings


class MessageIndex:
    """
    Fetches messages from the November7 API and builds:
    - In-memory docs
    - Docs grouped by user_name
    - FAISS vector index (for fallback semantic search)

    Retrieval strategy:
    - Prefer user_name matching from the question.
    - Fallback to vector search if needed.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vectorstore: FAISS | None = None
        self._last_built: float = 0.0
        self._total_messages: int = 0

        self._docs: List[Document] = []
        self._docs_by_user: Dict[str, List[Document]] = {}

    # -------------------- Fetch -------------------- #

    def _fetch_messages(self) -> List[Dict[str, Any]]:
        """
        Fetch ONLY the first page (API returns 402 on further pages).
        """
        print("⚠️  Pagination disabled — only fetching first 100 messages")

        with httpx.Client(
            base_url=settings.MESSAGES_API_BASE,
            timeout=10.0,
        ) as client:
            resp = client.get(
                "/messages/",
                params={"skip": 0, "limit": settings.MESSAGES_PAGE_SIZE},
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("items", [])

    # -------------------- Index build -------------------- #

    def _build_vectorstore(self) -> None:
        print("🔄 Fetching messages and building vector index...")

        messages = self._fetch_messages()
        self._total_messages = len(messages)

        docs: List[Document] = []
        docs_by_user: Dict[str, List[Document]] = {}

        for m in messages:
            content = m.get("message", "")
            user_name = m.get("user_name", "unknown")
            user_id = m.get("user_id", "unknown")
            ts = m.get("timestamp", "")

            # Put user_name INTO the content so semantic search sees it
            page_content = (
                f"User: {user_name}\n"
                f"User ID: {user_id}\n"
                f"Timestamp: {ts}\n"
                f"Message: {content}"
            )

            metadata = {
                "id": m.get("id"),
                "user_id": user_id,
                "user_name": user_name,
                "timestamp": ts,
            }

            doc = Document(page_content=page_content, metadata=metadata)
            docs.append(doc)

            key = user_name.lower()
            docs_by_user.setdefault(key, []).append(doc)

        self._docs = docs
        self._docs_by_user = docs_by_user

        if not docs:
            print("⚠️  No messages found in API. Index will be empty.")
            self._vectorstore = None
            self._last_built = time.time()
            return

        embeddings = get_embeddings()
        self._vectorstore = FAISS.from_documents(docs, embeddings)
        self._last_built = time.time()

        print(f"✅ Index built with {self._total_messages} messages "
              f"and {len(self._docs_by_user)} distinct users.")

    # -------------------- Freshness -------------------- #

    def _ensure_fresh_index(self) -> None:
        with self._lock:
            expired = (time.time() - self._last_built) > settings.INDEX_TTL_SECONDS
            if self._vectorstore is None or expired:
                self._build_vectorstore()

    # -------------------- Retrieval helpers -------------------- #

    def _match_user_name_from_question(self, question: str) -> Optional[str]:
        """
        Try to infer which user the question is about by simple string matching.
        We compare the lowercase question to lowercase user_name keys.
        """
        q = question.lower()

        candidates = []
        for user_key in self._docs_by_user.keys():
            if user_key and user_key in q:
                candidates.append(user_key)

        if not candidates:
            return None

        # Prefer the longest matching name (e.g., "vikram desai" over "vikram")
        candidates.sort(key=len, reverse=True)
        return candidates[0]

    def find_docs_for_question(self, question: str) -> List[Document]:
        """
        Primary retrieval: find docs based on user_name in question.
        Fallback: semantic search if no user_name matches.
        """
        self._ensure_fresh_index()

        # Try to infer user_name
        user_key = self._match_user_name_from_question(question)
        if user_key:
            docs = self._docs_by_user.get(user_key, [])
            if docs:
                print(f"🔍 Matched user '{user_key}' from question.")
                return docs

        # Fallback: semantic search using vectorstore
        if self._vectorstore is not None:
            print("🔍 No user match, falling back to semantic search.")
            retriever = self._vectorstore.as_retriever(search_kwargs={"k": 8})
            return retriever.invoke(question)

        print("⚠️ No vectorstore and no user match; returning empty list.")
        return []

    @property
    def total_messages(self) -> int:
        return self._total_messages


message_index = MessageIndex()
