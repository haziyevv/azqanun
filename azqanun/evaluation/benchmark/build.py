"""Build AzLegal-Bench: hand-checked eval questions (data/eval/questions.jsonl) -> azlegal_bench.jsonl.

Run azqanun.common.check_questions before building. See common/questions.py (question format) and
common/context_builder.py (contexts, unanswerable items).

Usage: python -m azqanun.evaluation.benchmark.build [data/clean] [data/eval]
"""
import random
import sys
from collections import Counter
from pathlib import Path

from azqanun.common.context_builder import make_items
from azqanun.common.io import load_jsonl, write_jsonl

SEED = 13


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    clean_dir = Path(argv[0] if len(argv) > 0 else "data/clean")
    eval_dir = Path(argv[1] if len(argv) > 1 else "data/eval")
    chunks = {c["chunk_id"]: c for c in load_jsonl(clean_dir / "chunks.jsonl")}
    windows = {w["window_id"]: w for w in load_jsonl(clean_dir / "windows.jsonl")}
    questions = load_jsonl(eval_dir / "questions.jsonl")
    wids = sorted({q["window_id"] for q in questions})
    for wid in wids:
        assert windows[wid]["split"] == "eval", f"{wid} is not an eval window"
    rng = random.Random(SEED)

    items, n_fallback, n_nocite = make_items(questions, windows, chunks, "eval", rng)

    out = eval_dir / "azlegal_bench.jsonl"
    write_jsonl(out, items)
    types = dict(Counter(it["meta"]["type"] for it in items))
    print(f"{len(items)} items from {len(wids)} windows -> {out}  {types}")
    print(f"answerable items without a citable clause id (article-level provision): {n_nocite}")
    if n_fallback:
        print(f"{n_fallback} unanswerable items needed chunks from other windows (window too small)")


if __name__ == "__main__":
    main()
