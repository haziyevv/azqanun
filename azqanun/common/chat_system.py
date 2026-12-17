"""The plain chat-model system and Answer, the result every answering system returns.

A system is any object with
    async def answer(question: str, context: list[dict] | None, hidden: frozenset[str]) -> Answer
context: the chunks to answer from (None = the system finds them itself, e.g. rag/systems.py);
hidden: chunk ids the system must not use (lets an unanswerable benchmark item stay unanswerable when
the system searches the whole Code).

Systems are product code, not evaluation code: ChatSystem here, RetrieveThenAnswer in rag/systems.py.
evaluation/run.py only calls them (and keeps its test-only MockSystem in evaluation/mock_system.py). Living in common, they can be
used by rag and evaluation without those two packages importing each other.
"""
import asyncio
from dataclasses import dataclass, field

from azqanun.common.llm_client import chat_request
from azqanun.common.task_prompt import SYSTEM_PROMPT, format_user


@dataclass
class Answer:
    raw: str                                  # the model's final output text, scored as is
    context: list[dict] | None = None         # chunks the system actually saw; None = the context it was given
    trace: dict = field(default_factory=dict)  # free-form diagnostics: completion tokens, retrieved ids, steps


class ChatSystem:
    """The model answers from the context it is given, in a single request."""

    def __init__(self, client, model, temperature=0.0, max_tokens=768, concurrency=16, no_think=False, progress=None):
        """client: an OpenAI-compatible async client (llm_client.async_client); progress: see chat_request."""
        self.client, self.model, self.progress = client, model, progress
        self.temperature, self.max_tokens = temperature, max_tokens
        self.sem = asyncio.Semaphore(concurrency)
        self.extra = {"chat_template_kwargs": {"enable_thinking": False}} if no_think else {}

    async def answer(self, question, context, hidden=frozenset()):
        if context is None:
            raise ValueError("ChatSystem answers from a given context; a system that retrieves wraps it (rag/systems.py)")
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": format_user(question, context)}]
        raw, ntok = await chat_request(self.client, self.sem, self.model, messages, self.temperature,
                                       self.max_tokens, self.extra, self.progress)
        return Answer(raw=raw, trace={"completion_tokens": ntok})
