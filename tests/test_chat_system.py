"""common/chat_system.py: the plain chat-model system."""
import asyncio

import pytest
from types import SimpleNamespace

from azqanun.common.chat_system import Answer, ChatSystem
from azqanun.common.task_prompt import SYSTEM_PROMPT, format_user

CONTEXT = [{"chunk_id": "c0001", "text": "Maddə 1. Test\n1.1. Vergi ödəyicisi bəyannamə verir."}]
QUESTION = "Bəyannaməni kim verir?"


class FakeClient:
    """Records the request and replies with fixed text, shaped like the openai client."""

    def __init__(self, reply):
        self.sent = []
        create = self._create
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
        self.reply = reply

    async def _create(self, **kw):
        self.sent.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))],
                               usage=SimpleNamespace(completion_tokens=7))


def test_chat_system_sends_task_prompt_and_returns_answer():
    client = FakeClient('{"answerable": true}')
    system = ChatSystem(client, "m", temperature=0.0, max_tokens=100, no_think=True)
    ans = asyncio.run(system.answer(QUESTION, CONTEXT, frozenset()))
    assert ans == Answer(raw='{"answerable": true}', context=None, trace={"completion_tokens": 7})
    sent = client.sent[0]
    assert sent["model"] == "m" and sent["max_tokens"] == 100
    assert sent["messages"] == [{"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": format_user(QUESTION, CONTEXT)}]
    assert sent["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}




def test_chat_system_needs_a_context():
    with pytest.raises(ValueError, match="given context"):
        asyncio.run(ChatSystem(FakeClient("{}"), "m").answer(QUESTION, None))
