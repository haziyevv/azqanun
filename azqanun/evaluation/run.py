"""Run AzLegal-Bench against any OpenAI-compatible endpoint (vLLM, llama.cpp, Ollama, OpenAI, OpenRouter...).

Example (model served locally with vLLM):
  python -m azqanun.evaluation.run --model Qwen/Qwen3-4B --base-url http://localhost:8000/v1 --no-think

Optional LLM judge for answer correctness:
  ... --judge-model gpt-5.4-mini --judge-base-url https://api.openai.com/v1 --judge-key-env OPENAI_API_KEY

Pipeline check without any model:  python -m azqanun.evaluation.run --mock oracle
Outputs go to outputs/eval/<run-name>/: predictions.jsonl, metrics.json, summary.md
"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

from azqanun.evaluation.metrics import aggregate, parse_output, score_item
from azqanun.evaluation.report import headline, summary_md
from azqanun.common.io import load_jsonl, write_jsonl
from azqanun.common.tax_code import NO_ANSWER
from azqanun.common.llm import async_client
from azqanun.common.task_prompt import SYSTEM_PROMPT, format_user
from azqanun.evaluation.judge_prompt import JUDGE_SYSTEM, format_judge


def load_bench(path, limit=None):
    items = load_jsonl(path)
    return items[:limit] if limit else items


async def preflight(client, base_url, model):
    """Fail fast with a clear message if the server is down or does not serve this model."""
    try:
        served = [m.id async for m in client.models.list()]
    except Exception as e:
        sys.exit(f"Cannot reach {base_url}: {type(e).__name__}: {e}\n"
                 f"Is the model server running? Try: curl {base_url.rstrip('/')}/models")
    print(f"Server OK. Models served: {served}", flush=True)
    if served and model not in served:
        sys.exit(f"Model '{model}' is not served here. Use --model with one of: {served}")


def mock_output(item, mode):
    g = item["gold"]
    if mode == "oracle":
        return json.dumps({"answerable": g["answerable"], "cited": g["cited"], "answer": g["reference_answer"]}, ensure_ascii=False)
    if mode == "always_abstain":
        return json.dumps({"answerable": False, "cited": [], "answer": NO_ANSWER}, ensure_ascii=False)
    return "not json"


async def call(client, sem, model, messages, args, extra_body, progress=None):
    try:
        return await _call(client, sem, model, messages, args, extra_body)
    finally:
        if progress is not None:
            progress["done"] += 1
            d, n = progress["done"], progress["total"]
            if d == 1 or d % 10 == 0 or d == n:
                print(f"  {progress['label']}: {d}/{n}  ({time.time() - progress['t0']:.0f}s)", flush=True)


async def _call(client, sem, model, messages, args, extra_body):
    async with sem:
        for attempt in range(4):
            try:
                r = await client.chat.completions.create(
                    model=model, messages=messages, temperature=args.temperature,
                    max_tokens=args.max_tokens, extra_body=extra_body or None)
                return r.choices[0].message.content or "", r.usage.completion_tokens if r.usage else None
            except Exception as e:  # network / rate limit: retry with backoff
                if attempt == 3:
                    return f"__ERROR__ {type(e).__name__}: {e}", None
                await asyncio.sleep(2 ** attempt)


async def run(args):
    items = load_bench(args.bench, args.limit)
    run_name = args.run_name or re.sub(r"[^\w.-]+", "_", args.model if not args.mock else f"mock_{args.mock}")
    out_dir = Path(args.out) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.mock:
        outputs = [(mock_output(it, args.mock), None) for it in items]
    else:
        client = async_client(args.base_url, args.api_key_env, args.timeout, max_retries=0)
        await preflight(client, args.base_url, args.model)
        sem = asyncio.Semaphore(args.concurrency)
        progress = {"done": 0, "total": len(items), "t0": time.time(), "label": "generating"}
        print(f"Sending {len(items)} requests to {args.base_url} (concurrency {args.concurrency})", flush=True)
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_think else {}
        tasks = [call(client, sem, args.model,
                      [{"role": "system", "content": SYSTEM_PROMPT},
                       {"role": "user", "content": format_user(it["question"], it["context"])}], args, extra, progress)
                 for it in items]
        outputs = await asyncio.gather(*tasks)
    gen_seconds = time.time() - t0

    rows = []
    for it, (raw, ntok) in zip(items, outputs):
        rows.append({"id": it["id"], "type": it["meta"]["type"], "gold_answerable": it["gold"]["answerable"],
                     "question": it["question"], "raw_output": raw, "completion_tokens": ntok,
                     "score": score_item(it, raw), "judge": None, "judge_reason": None})

    if args.judge_model:
        jclient = async_client(args.judge_base_url, args.judge_key_env, args.timeout, max_retries=0)
        jsem = asyncio.Semaphore(args.concurrency)
        jargs = argparse.Namespace(temperature=0.0, max_tokens=200)
        todo = []
        for it, row in zip(items, rows):
            parsed, valid = parse_output(row["raw_output"])
            if it["gold"]["answerable"] and valid and parsed["answerable"]:
                msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                        {"role": "user", "content": format_judge(it["question"], it["gold"]["reference_answer"], parsed["answer"])}]
                todo.append((row, call(jclient, jsem, args.judge_model, msgs, jargs, None)))
            elif it["gold"]["answerable"]:
                row["judge"] = "wrong"  # refused or invalid output on an answerable question
                row["judge_reason"] = "no answer given"
        results = await asyncio.gather(*(t for _, t in todo))
        for (row, _), (raw, _) in zip(todo, results):
            m = re.search(r'"verdict"\s*:\s*"(correct|partial|wrong)"', raw or "")
            row["judge"] = m.group(1) if m else None
            r = re.search(r'"reason"\s*:\s*"([^"]*)"', raw or "")
            row["judge_reason"] = r.group(1) if r else None

    details = {"overall": aggregate(rows)}
    for t in sorted({r["type"] for r in rows}):
        details[t] = aggregate([r for r in rows if r["type"] == t])
    metrics = {"headline": headline(details),
               "_run": {"model": args.model, "mock": args.mock, "n_items": len(items), "gen_seconds": round(gen_seconds, 1),
                        "no_think": args.no_think, "temperature": args.temperature, "judge_model": args.judge_model,
                        "errors": sum(r["raw_output"].startswith("__ERROR__") for r in rows)},
               "details": details}

    write_jsonl(out_dir / "predictions.jsonl", rows)
    json.dump(metrics, open(out_dir / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    (out_dir / "summary.md").write_text(summary_md(run_name, metrics), encoding="utf-8")
    print(summary_md(run_name, metrics))
    if metrics["_run"]["errors"]:
        first = next(r["raw_output"] for r in rows if r["raw_output"].startswith("__ERROR__"))
        print(f"WARNING: {metrics['_run']['errors']} requests failed. First error: {first[:300]}")
    print(f"-> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="data/eval/azlegal_bench.jsonl")
    ap.add_argument("--model", default="local")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--run-name")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--timeout", type=float, default=180, help="seconds per request")
    ap.add_argument("--no-think", action="store_true", help="disable thinking for Qwen3-style chat templates (vLLM)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--mock", choices=["oracle", "always_abstain", "garbage"])
    ap.add_argument("--judge-model")
    ap.add_argument("--judge-base-url", default="https://api.openai.com/v1")
    ap.add_argument("--judge-key-env", default="OPENAI_API_KEY")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
