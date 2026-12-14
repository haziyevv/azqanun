"""OpenAI-compatible client helpers shared by the eval runner and the training-data generator."""
import os
import re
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
        try:
            import httpx
        except ImportError:
            return None
        return httpx.AsyncClient(trust_env=False)
    return None


def async_client(base_url: str, api_key_env: str, timeout: float, max_retries: int):
    from openai import AsyncOpenAI
    return AsyncOpenAI(base_url=base_url, api_key=os.environ.get(api_key_env, "EMPTY"), timeout=timeout,
                       max_retries=max_retries, http_client=local_http_client(base_url))
