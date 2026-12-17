"""common/llm_client.py: model-client helpers."""
import asyncio
from types import SimpleNamespace

import httpx
import openai

from azqanun.common import llm_client
from azqanun.common.llm_client import chat_request, strip_thinking


def test_strip_thinking():
    assert strip_thinking("<think>a</think> {\"x\": 1} ") == '{"x": 1}'
    assert strip_thinking("half</think>ok") == "ok"


def _status_error(cls, code):
    response = httpx.Response(code, request=httpx.Request("POST", "http://test/v1/chat/completions"))
    return cls(f"status {code}", response=response, body=None)


class FailingClient:
    """Raises the given errors in turn, then answers 'ok'."""

    def __init__(self, *errors):
        self.errors, self.calls = list(errors), 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))], usage=None)


_real_sleep = asyncio.sleep


async def NO_WAIT(seconds):
    await _real_sleep(0)


def _request(client):
    return asyncio.run(chat_request(client, asyncio.Semaphore(1), "m", [], temperature=0.0, max_tokens=10))


def test_chat_request_fails_at_once_on_a_bad_request(monkeypatch):
    monkeypatch.setattr(llm_client.asyncio, "sleep", NO_WAIT)
    client = FailingClient(_status_error(openai.BadRequestError, 400))
    text, _ = _request(client)
    assert text.startswith("__ERROR__ BadRequestError") and client.calls == 1


def test_chat_request_retries_server_errors(monkeypatch):
    monkeypatch.setattr(llm_client.asyncio, "sleep", NO_WAIT)
    client = FailingClient(_status_error(openai.InternalServerError, 500), _status_error(openai.RateLimitError, 429))
    assert _request(client) == ("ok", None) and client.calls == 3
