"""Retrieval-augmented answering: find the chunks for a question in the whole Code, then let the chat model
answer from them (common/chat_system.py ChatSystem, same task prompt as everywhere).

evaluation/run.py loads this with --context open --system azqanun.rag.systems:build
  --system-arg retriever=rerank (bm25 | dense | hybrid | rerank, default rerank)
  --system-arg depth=20         (candidates the reranker rescores)
"""
from pathlib import Path

from azqanun.common.chat_system import Answer
from azqanun.common.task_prompt import CONTEXT_SIZE
from azqanun.rag.retrievers import CLEAN_DIR, RETRIEVERS, build_retrievers


class RetrieveThenAnswer:
    """Retrieve the top k chunks (never a hidden one), then ask the chat system with them as context."""

    def __init__(self, retriever, chat, k: int = CONTEXT_SIZE):
        """retriever: .search(query, k, exclude) -> [(chunk, score)]; chat: a system answering from a context."""
        self.retriever, self.chat, self.k = retriever, chat, k

    async def answer(self, question, context=None, hidden=frozenset()):
        # retrieval runs synchronously (GPU models, one query at a time); the chat requests then run concurrently
        found = [c for c, _ in self.retriever.search(question, self.k, hidden)]
        context = [{"chunk_id": c["chunk_id"], "text": c["text"]} for c in found]
        ans = await self.chat.answer(question, context, hidden)
        return Answer(raw=ans.raw, context=context,
                      trace={**ans.trace, "retrieved": [c["chunk_id"] for c in context]})


def build(chat, retriever: str = "rerank", depth: str = "20", clean: str = str(CLEAN_DIR)) -> RetrieveThenAnswer:
    """Factory for evaluation/run.py: --system-arg values arrive as strings."""
    if retriever not in RETRIEVERS:
        raise ValueError(f"unknown retriever {retriever!r}; choose from {RETRIEVERS}")
    return RetrieveThenAnswer(build_retrievers([retriever], Path(clean), int(depth))[retriever], chat)
