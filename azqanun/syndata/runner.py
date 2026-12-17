"""Send many chat requests to an OpenAI-compatible endpoint, check each reply, cache the good ones.

A Request carries a `check` function: it turns the raw reply into a value, or raises BadReply with a
reason. A bad reply is asked for again (up to `attempts` times), then dropped and logged to
<cache_dir>/<step>.rejected.jsonl. Accepted replies are stored in <cache_dir>/<step>.jsonl under a
hash of (model, temperature, messages); a later run reuses them without calling the API.
"""
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from azqanun.common.llm_client import async_client, is_local, strip_thinking


class BadReply(Exception):
    """The reply breaks a rule; the message says which."""


@dataclass
class Request:
    name: str                       # readable id for logs, e.g. "w001_b2"
    messages: list[dict]
    check: Callable[[str], Any]     # raw reply -> value, or raise BadReply


@dataclass
class Settings:
    model: str
    base_url: str
    api_key_env: str
    temperature: float
    max_tokens: int = 8192
    concurrency: int = 16
    attempts: int = 3
    timeout: float = 600            # seconds for one call, the client's own network retries included


def parse_json(reply: str):
    """The first JSON value in a reply, ignoring thinking blocks, code fences and surrounding text."""
    text = strip_thinking(reply)
    starts = [i for i in (text.find("["), text.find("{")) if i >= 0]
    if not starts:
        raise BadReply("no JSON in the reply")
    try:
        value, _ = json.JSONDecoder().raw_decode(text[min(starts):])
    except json.JSONDecodeError as e:
        raise BadReply(f"invalid JSON: {e}") from None
    return value


class Runner:
    def __init__(self, settings: Settings, cache_dir: Path, step: str):
        self.s = settings
        self.step = step
        self.cache_path = cache_dir / f"{step}.jsonl"
        self.rejected_path = cache_dir / f"{step}.rejected.jsonl"
        self.cache = {}
        if self.cache_path.exists():
            for line in open(self.cache_path, encoding="utf-8"):
                rec = json.loads(line)
                self.cache[rec["key"]] = rec["reply"]

    def key(self, req: Request) -> str:
        blob = json.dumps([self.s.model, self.s.temperature, req.messages], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _append(self, path: Path, record: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run(self, requests: list[Request]) -> dict[str, Any]:
        """{request name: checked value} for every request that got an acceptable reply."""
        done, todo = {}, []
        for req in requests:
            reply = self.cache.get(self.key(req))
            if reply is not None:
                try:
                    done[req.name] = req.check(reply)
                    continue
                except BadReply:
                    pass  # the checks got stricter since: ask again
            todo.append(req)
        print(f"[{self.step}] {len(requests)} requests: {len(done)} from cache, {len(todo)} to send", flush=True)
        if todo:
            done.update(asyncio.run(self._send_all(todo)))
        print(f"[{self.step}] accepted {len(done)}/{len(requests)}", flush=True)
        return done

    async def _send_all(self, requests: list[Request]) -> dict[str, Any]:
        if not is_local(self.s.base_url) and not os.environ.get(self.s.api_key_env):
            sys.exit(f"{self.s.api_key_env} is not set: export it or put {self.s.api_key_env}=... in the repo's .env")
        client = async_client(self.s.base_url, self.s.api_key_env, self.s.timeout, max_retries=3)
        limit = asyncio.Semaphore(self.s.concurrency)
        results, failures, started, finished = {}, {}, time.time(), [0]

        async def one(req: Request):
            async with limit:
                reason = "no attempt made"
                for _ in range(self.s.attempts):
                    try:
                        r = await asyncio.wait_for(client.chat.completions.create(
                            model=self.s.model, messages=req.messages,
                            temperature=self.s.temperature, max_tokens=self.s.max_tokens), self.s.timeout)
                    except asyncio.TimeoutError:
                        reason = f"no reply within {self.s.timeout:g}s (--timeout)"
                        break
                    except Exception as e:  # the client already retried network errors
                        reason = f"{type(e).__name__}: {e}"
                        break
                    reply = r.choices[0].message.content or ""
                    if r.choices[0].finish_reason == "length":
                        reason = f"reply cut off at {self.s.max_tokens} tokens (raise --max-tokens)"
                        break
                    try:
                        results[req.name] = req.check(reply)
                    except BadReply as e:
                        reason = f"rule: {e}"
                        self._append(self.rejected_path, {"name": req.name, "reason": reason, "reply": reply})
                        continue
                    self.cache[self.key(req)] = reply
                    self._append(self.cache_path, {"key": self.key(req), "name": req.name, "model": self.s.model,
                                                   "reply": reply, "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
                    break
                if req.name not in results:
                    failures[req.name] = reason
                    if not reason.startswith("rule: "):   # rule breaks are already logged with their reply
                        self._append(self.rejected_path, {"name": req.name, "reason": reason, "reply": None})
            finished[0] += 1
            n = finished[0]
            if len(requests) <= 30 or n % 10 == 0 or n == len(requests):
                print(f"  {self.step}: {n}/{len(requests)} ({time.time() - started:.0f}s)", flush=True)

        await asyncio.gather(*(one(r) for r in requests))
        if failures:
            print(f"[{self.step}] {len(failures)} dropped, e.g. {next(iter(failures.items()))}", flush=True)
            if len(failures) == len(requests):
                sys.exit(f"[{self.step}] every request failed; check --model, --base-url and the API key")
        return results


def clean_id(text: str) -> str:
    """Short stable id from a text (question ids)."""
    return hashlib.sha1(re.sub(r"\s+", " ", text.strip()).encode("utf-8")).hexdigest()[:8]
