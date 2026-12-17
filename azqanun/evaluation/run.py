"""Run AzLegal-Bench against any OpenAI-compatible endpoint (vLLM, llama.cpp, Ollama, OpenAI, OpenRouter...).

Example (model served locally with vLLM):
  python -m azqanun.evaluation.run --model Qwen/Qwen3-4B --base-url http://localhost:8000/v1 --no-think

Optional LLM judge for answer correctness:
  ... --judge-model gpt-5.4-mini --judge-base-url https://api.openai.com/v1 --judge-key-env OPENAI_API_KEY

Pipeline check without any model:  python -m azqanun.evaluation.run --mock oracle
Ceiling without distractors (diagnostic, answerable items only):  ... --context gold_only
Retrieval-augmented (the system finds its own chunks in the whole Code):
  ... --context open --system azqanun.rag.systems:build --system-arg retriever=rerank
Everyday wording of the questions:  ... --questions data/eval/questions_layperson.jsonl
All settings of a run in one file (see evaluation/config.py):  ... --config configs/eval/qwen3-4b_given.yaml
Outputs go to outputs/eval/<run-name>/: predictions.jsonl, metrics.json, summary.md
"""
import argparse
import asyncio
import importlib
import json
import re
import sys
import time
from pathlib import Path

import yaml

from azqanun.evaluation.metrics import aggregate, parse_output, score_item
from azqanun.evaluation.report import headline, summary_md
from azqanun.common.chat_system import ChatSystem
from azqanun.evaluation.config import CONTEXT_MODES, ConfigError, load_config, resolved_config
from azqanun.evaluation.mock_system import MockSystem
from azqanun.common.io import load_jsonl, write_jsonl
from azqanun.common.context_builder import hidden_chunks
from azqanun.common.llm_client import async_client, chat_request
from azqanun.evaluation.judge_prompt import JUDGE_SYSTEM, format_judge


DEFAULT_QUESTIONS = "data/eval/questions.jsonl"
GOLD_ONLY_NOTE = ("Diagnostic run, not a benchmark score: the model saw only the gold chunks (no distractors) "
                  "and unanswerable items were left out.")


def select_context(item, mode):
    """The chunks the system is shown for an item, or None if the item is left out in this mode.

    given: the item's 5 chunks (the benchmark). gold_only: only its gold chunks, in context order (the ceiling:
    reading and answering without distractors); unanswerable items have no gold and are left out.
    open: the system is shown nothing and retrieves itself; the item's chunks stay only as the scoring
    fallback for a system that reports no context of its own (the mocks).
    """
    if mode in ("given", "open"):
        return item["context"]
    if mode != "gold_only":
        raise ValueError(f"unknown context mode {mode!r}; choose from {CONTEXT_MODES}")
    if not item["gold"]["answerable"]:
        return None
    gold = set(item["meta"]["gold_chunks"])
    shown = [c for c in item["context"] if c["chunk_id"] in gold]
    if len(shown) != len(gold):   # a broken bench item: answering it from nothing would score as a model error
        raise ValueError(f"item {item.get('id')}: gold chunks {sorted(gold)} are not all in its context")
    return shown


def apply_questions(items, questions):
    """Swap in the question text of a question file with the same qids (e.g. the layperson rewrites);
    items without a question there are left out."""
    by_id = {q["qid"]: q["question"] for q in questions}
    return [{**it, "question": by_id[it["id"]]} for it in items if it["id"] in by_id]


def load_factory(spec):
    """'package.module:name' -> the object; lets the runner use systems from other packages without importing them."""
    module, _, name = spec.partition(":")
    if not name:
        raise ValueError(f"--system must look like package.module:factory, got {spec!r}")
    return getattr(importlib.import_module(module), name)


def parse_system_args(pairs):
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"--system-arg must be key=value, got {pair!r}")
        out[key] = value
    return out


def retrieval_fields(item, answer, hidden):
    """Per-row diagnostics of the chunks the system itself retrieved (None when it reported none)."""
    if answer.context is None:
        return {"context_ids": None, "gold_retrieved": None, "hidden_leak": None}
    ids = [c["chunk_id"] for c in answer.context]
    gold = set(item["meta"]["gold_chunks"])
    return {"context_ids": ids,
            "gold_retrieved": bool(gold & set(ids)) if item["gold"]["answerable"] else None,
            "hidden_leak": bool(hidden & set(ids))}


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


async def run(args):
    if (args.context == "open") != bool(args.system):
        sys.exit("--context open needs --system (e.g. azqanun.rag.systems:build), and --system needs --context open")
    system_args = parse_system_args(args.system_arg)
    # each item carries the context the system is shown, so scoring (fake citations) uses what it saw
    items = [{**it, "context": ctx} for it in load_jsonl(args.bench)
             if (ctx := select_context(it, args.context)) is not None]
    questions = load_jsonl(args.questions) if args.questions else None
    if questions:
        items = apply_questions(items, questions)
    if args.limit:   # after the filters above, so --limit N gives N items in every mode
        items = items[:args.limit]
    hidden = {}
    if args.context == "open":   # unanswerable items stay unanswerable: their gold is hidden from the search
        chunks = {c["chunk_id"]: c for c in load_jsonl(Path(args.clean) / "chunks.jsonl")}
        by_id = {q["qid"]: q for q in (questions or load_jsonl(DEFAULT_QUESTIONS))}
        hidden = {it["id"]: hidden_chunks(by_id[it["id"]], chunks) for it in items if not it["gold"]["answerable"]}

    run_name = args.run_name or re.sub(r"[^\w.-]+", "_", args.model if not args.mock else f"mock_{args.mock}")
    if not args.run_name:
        if args.context != "given":
            run_name += f"_{args.context}" + "".join(f"_{v}" for v in system_args.values())
        if args.questions and Path(args.questions).stem != "questions":
            run_name += "_" + Path(args.questions).stem.removeprefix("questions_")
    out_dir = Path(args.out) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:   # what this run used, to repeat it
        yaml.safe_dump(resolved_config(args), f, allow_unicode=True, sort_keys=False)

    t0 = time.time()
    if args.mock:
        system = MockSystem(args.mock, items)
    else:
        client = async_client(args.base_url, args.api_key_env, args.timeout, max_retries=0)
        await preflight(client, args.base_url, args.model)
        progress = {"done": 0, "total": len(items), "t0": time.time(), "label": "generating"}
        print(f"Sending {len(items)} requests to {args.base_url} (concurrency {args.concurrency})", flush=True)
        system = ChatSystem(client, args.model, args.temperature, args.max_tokens, args.concurrency,
                            args.no_think, progress)
    if args.system:
        print(f"Building {args.system} {system_args}", flush=True)
        system = load_factory(args.system)(system, **system_args)
    shown = (lambda it: None) if args.context == "open" else (lambda it: it["context"])
    answers = await asyncio.gather(*(system.answer(it["question"], shown(it), hidden.get(it["id"], frozenset()))
                                     for it in items))
    gen_seconds = time.time() - t0

    rows = []
    for it, ans in zip(items, answers):
        seen = it if ans.context is None else {**it, "context": ans.context}   # fake citations: vs what it saw
        ntok = ans.trace.get("completion_tokens")
        rows.append({"id": it["id"], "type": it["meta"]["type"], "gold_answerable": it["gold"]["answerable"],
                     "question": it["question"], "raw_output": ans.raw, "completion_tokens": ntok,
                     **retrieval_fields(it, ans, hidden.get(it["id"], frozenset())),
                     "score": score_item(seen, ans.raw), "judge": None, "judge_reason": None})

    if args.judge_model:
        jclient = async_client(args.judge_base_url, args.judge_key_env, args.timeout, max_retries=0)
        jsem = asyncio.Semaphore(args.concurrency)
        todo = []
        for it, row in zip(items, rows):
            parsed, valid = parse_output(row["raw_output"])
            if it["gold"]["answerable"] and valid and parsed["answerable"]:
                msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                        {"role": "user", "content": format_judge(it["question"], it["gold"]["reference_answer"], parsed["answer"])}]
                todo.append((row, chat_request(jclient, jsem, args.judge_model, msgs, temperature=0.0, max_tokens=200)))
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
    retrieved = [r["gold_retrieved"] for r in rows if r["gold_retrieved"] is not None]
    retrieval = {"gold_retrieved": round(sum(retrieved) / len(retrieved), 4), "n": len(retrieved),
                 "hidden_leaks": sum(bool(r["hidden_leak"]) for r in rows)} if retrieved else None
    metrics = {"headline": headline(details),
               "_run": {"model": args.model, "mock": args.mock, "n_items": len(items), "gen_seconds": round(gen_seconds, 1),
                        "context": args.context, "system": args.system, "system_args": system_args,
                        "questions": args.questions, "no_think": args.no_think, "temperature": args.temperature,
                        "judge_model": args.judge_model,
                        "errors": sum(r["raw_output"].startswith("__ERROR__") for r in rows)},
               "retrieval": retrieval,
               "details": details}

    write_jsonl(out_dir / "predictions.jsonl", rows)
    json.dump(metrics, open(out_dir / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    notes = [GOLD_ONLY_NOTE] if args.context == "gold_only" else []
    if args.questions:
        notes.append(f"Question text from {args.questions}.")
    if retrieval:
        notes.append(f"Open context: the system retrieved its own chunks ({args.system} {system_args}). "
                     f"A gold chunk was among them for {100 * retrieval['gold_retrieved']:.1f}% of the "
                     f"{retrieval['n']} answerable questions.")
    summary = summary_md(run_name, metrics, notes)
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    if retrieval and retrieval["hidden_leaks"]:
        print(f"WARNING: {retrieval['hidden_leaks']} unanswerable items got a hidden chunk back from the system")
    if metrics["_run"]["errors"]:
        first = next(r["raw_output"] for r in rows if r["raw_output"].startswith("__ERROR__"))
        print(f"WARNING: {metrics['_run']['errors']} requests failed. First error: {first[:300]}")
    print(f"-> {out_dir}")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file with the run's settings (evaluation/config.py); flags given here win")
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
    ap.add_argument("--context", choices=CONTEXT_MODES, default="given",
                    help="given: the benchmark's 5 chunks; gold_only: gold chunks only, answerable items only "
                         "(ceiling); open: the system retrieves its own chunks (needs --system)")
    ap.add_argument("--system", help="with --context open: factory package.module:name wrapping the chat model, "
                                     "e.g. azqanun.rag.systems:build")
    ap.add_argument("--system-arg", action="append", default=[], metavar="KEY=VALUE",
                    help="passed to the --system factory, repeatable, e.g. retriever=rerank")
    ap.add_argument("--questions", help="question file whose text replaces the bench questions by qid "
                                        "(e.g. data/eval/questions_layperson.jsonl); other items are left out")
    ap.add_argument("--clean", default="data/clean", help="chunks for hiding the gold of unanswerable items (open)")
    ap.add_argument("--mock", choices=["oracle", "always_abstain", "garbage"])
    ap.add_argument("--judge-model")
    ap.add_argument("--judge-base-url", default="https://api.openai.com/v1")
    ap.add_argument("--judge-key-env", default="OPENAI_API_KEY")
    return ap


def parse_args(argv=None):
    """Flags, with a --config file's values as their defaults: config over built-in defaults, flags over both."""
    ap = build_parser()
    config_path = ap.parse_known_args(argv)[0].config
    if config_path:
        try:
            ap.set_defaults(**load_config(config_path))
        except (ConfigError, OSError) as e:
            ap.error(f"--config {config_path}: {e}")
    return ap.parse_args(argv)


def main():
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
