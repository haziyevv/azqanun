"""Retriever evaluation: how well an index finds the gold chunks of a question file, over the whole Code.

This measures the index, not an answering model (that is azqanun.evaluation). For every question the retriever
searches all chunks; the ranks of the question's gold_chunks give
  hit@k     share of questions with at least one gold chunk in the top k
  recall@k  share of gold chunks found in the top k, averaged over questions
  MRR       mean of 1 / rank of the first gold chunk (0 if none in the top DEPTH)
All are percentages except MRR. Results go to outputs/rag/eval/<run>/: metrics.json, per_question.jsonl, summary.md.

Usage:
  python -m azqanun.rag.retriever_evaluation                                   # all retrievers, layperson questions
  python -m azqanun.rag.retriever_evaluation --retriever bm25 hybrid --questions data/eval/questions.jsonl
"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from azqanun.common.io import REPO_ROOT, load_jsonl, write_jsonl
from azqanun.rag.retrievers import RETRIEVERS, build_retrievers

HIT_KS = [1, 3, 5, 10, 20]
RECALL_KS = [5, 10]
DEPTH = max(HIT_KS)            # results fetched per question; a gold chunk below this counts as not found


def gold_ranks(retrieved: list[str], gold: list[str]) -> list[int | None]:
    """Rank (from 1) of each gold chunk id in the retrieved list, None if absent; in gold order."""
    pos = {cid: i for i, cid in enumerate(retrieved, 1)}
    return [pos.get(g) for g in gold]


def score(ranks: list[list[int | None]]) -> dict:
    """Metrics over questions, given each question's gold ranks (see gold_ranks)."""
    n = len(ranks)
    found = [[r for r in q if r is not None] for q in ranks]
    out = {"n": n}
    for k in HIT_KS:
        out[f"hit@{k}"] = round(100 * sum(any(r <= k for r in f) for f in found) / n, 1)
    for k in RECALL_KS:
        out[f"recall@{k}"] = round(100 * sum(sum(r <= k for r in f) / len(q) for f, q in zip(found, ranks)) / n, 1)
    out["mrr"] = round(sum(1 / min(f) if f else 0.0 for f in found) / n, 3)
    return out


def evaluate(retriever, questions: list[dict]) -> tuple[dict, list[dict]]:
    """Run every question through retriever.search; return (metrics, per-question rows)."""
    rows, start = [], time.perf_counter()
    for q in questions:
        retrieved = [c["chunk_id"] for c, _ in retriever.search(q["question"], DEPTH)]
        rows.append({"qid": q["qid"], "gold": q["gold_chunks"], "ranks": gold_ranks(retrieved, q["gold_chunks"]),
                     "top5": retrieved[:5]})
    metrics = score([r["ranks"] for r in rows])
    metrics["ms_per_question"] = round(1000 * (time.perf_counter() - start) / max(len(questions), 1))
    return metrics, rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def summary_table(results: dict) -> str:
    cols = [f"hit@{k}" for k in HIT_KS] + [f"recall@{k}" for k in RECALL_KS] + ["mrr", "ms_per_question"]
    lines = ["| retriever | n | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for name, m in results.items():
        lines.append(f"| {name} | {m['n']} | " + " | ".join(str(m[c]) for c in cols) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retriever", nargs="+", choices=RETRIEVERS, default=RETRIEVERS)
    ap.add_argument("--questions", default=str(REPO_ROOT / "data" / "eval" / "questions_layperson.jsonl"))
    ap.add_argument("--clean", default=str(REPO_ROOT / "data" / "clean"))
    ap.add_argument("--rerank-depth", type=int, default=20, help="first-stage candidates the reranker rescores")
    ap.add_argument("--run-name", help="default: <questions file stem>_<UTC time>")
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs" / "rag" / "eval"))
    a = ap.parse_args(argv)

    questions_path, clean_dir = Path(a.questions), Path(a.clean)
    questions = load_jsonl(questions_path)
    retrievers = build_retrievers(a.retriever, clean_dir, a.rerank_depth)

    results, per_question = {}, []
    for name, retriever in retrievers.items():
        metrics, rows = evaluate(retriever, questions)
        results[name] = metrics
        per_question += [{"retriever": name, **r} for r in rows]
        print(f"{name}: {metrics}")

    now = datetime.now(timezone.utc)
    run_dir = Path(a.out) / (a.run_name or f"{questions_path.stem}_{now:%Y%m%d-%H%M%S}")
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"questions": str(questions_path), "questions_sha256": sha256_file(questions_path),
            "chunks_sha256": sha256_file(clean_dir / "chunks.jsonl"), "rerank_depth": a.rerank_depth,
            "depth": DEPTH, "created": now.isoformat(timespec="seconds")}
    json.dump({"_meta": meta, "results": results}, open(run_dir / "metrics.json", "w", encoding="utf-8"), indent=2)
    write_jsonl(run_dir / "per_question.jsonl", per_question)
    table = summary_table(results)
    (run_dir / "summary.md").write_text(f"Questions: {questions_path} (n={len(questions)})\n\n{table}\n", encoding="utf-8")
    print(f"\n{table}\n\nwrote {run_dir}")


if __name__ == "__main__":
    main()
