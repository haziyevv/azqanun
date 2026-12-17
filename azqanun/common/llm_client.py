"""HTTP client for OpenAI-compatible model servers (vLLM, Ollama, OpenRouter, Gemini), shared by the eval runner and the
training-data generator. No model is loaded here: open models run in a separate server (e.g. vllm serve).
"""
import asyncio
import os
import re
import time
from urllib.parse import urlparse

LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "::1")


def strip_thinking(text: str) -> str:
    """Drop <think>...</think> blocks (and anything before a dangling </think>)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return text.split("</think>")[-1].strip()


def is_local(base_url: str) -> bool:
    return urlparse(base_url).hostname in LOCAL_HOSTS


def local_http_client(base_url: str):
    """For a local server, ignore HTTP(S)_PROXY env vars, which otherwise break localhost calls in WSL."""
    if is_local(base_url):
        import httpx   # installed with openai
        return httpx.AsyncClient(trust_env=False)
    return None


def async_client(base_url: str, api_key_env: str, timeout: float, max_retries: int):
    from openai import AsyncOpenAI
    return AsyncOpenAI(base_url=base_url, api_key=os.environ.get(api_key_env, "EMPTY"), timeout=timeout,
                       max_retries=max_retries, http_client=local_http_client(base_url))


ATTEMPTS = 4


def is_retryable(error: Exception) -> bool:
    """Worth another try: lost connection, timeout, rate limit (429) or a server error (5xx).
    A 400 (e.g. context too long) or a bug in our code fails the same way every time."""
    import openai
    if isinstance(error, (openai.APIConnectionError, openai.RateLimitError)):   # timeouts are connection errors
        return True
    return isinstance(error, openai.APIStatusError) and error.status_code >= 500


async def chat_request(client, sem, model, messages, temperature, max_tokens, extra_body=None, progress=None):
    """One chat request -> (text, completion tokens). Never raises: a request that fails for good comes back
    as '__ERROR__ ...' text, so one bad item does not stop a whole run.
    progress: optional shared dict {done, total, t0, label}; a line is printed every 10 requests."""
    try:
        return await _chat_request(client, sem, model, messages, temperature, max_tokens, extra_body)
    finally:
        if progress is not None:
            progress["done"] += 1
            d, n = progress["done"], progress["total"]
            if d == 1 or d % 10 == 0 or d == n:
                print(f"  {progress['label']}: {d}/{n}  ({time.time() - progress['t0']:.0f}s)", flush=True)


async def _chat_request(client, sem, model, messages, temperature, max_tokens, extra_body):
    async with sem:
        for attempt in range(ATTEMPTS):
            try:
                r = await client.chat.completions.create(
                    model=model, messages=messages, temperature=temperature,
                    max_tokens=max_tokens, extra_body=extra_body or None)
                return r.choices[0].message.content or "", r.usage.completion_tokens if r.usage else None
            except Exception as e:
                if attempt == ATTEMPTS - 1 or not is_retryable(e):
                    return f"__ERROR__ {type(e).__name__}: {e}", None
                await asyncio.sleep(2 ** attempt)
