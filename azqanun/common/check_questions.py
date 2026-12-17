"""Validate a question file (common/questions.py format), eval or training, and print its mix per window.

Usage: python -m azqanun.common.check_questions [data/eval/questions.jsonl] [--clean data/clean]
       python -m azqanun.common.check_questions data/train/qa.jsonl
Exits with 1 if any question has a problem.
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from azqanun.common.questions import duplicate_qids, validate_question
from azqanun.common.io import load_jsonl


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("questions", nargs="?", default="data/eval/questions.jsonl")
    ap.add_argument("--clean", default="data/clean")
    args = ap.parse_args(argv)
    clean = Path(args.clean)
    chunks = {c["chunk_id"]: c for c in load_jsonl(clean / "chunks.jsonl")}
    windows = {w["window_id"]: w for w in load_jsonl(clean / "windows.jsonl")}

    questions = load_jsonl(args.questions)
    by_window = defaultdict(list)
    for q in questions:
        by_window[q["window_id"]].append(q)
    n_errors = 0
    for qid in duplicate_qids(questions):
        print(f"ERROR duplicate qid {qid}")
        n_errors += 1
    for wid, qs in sorted(by_window.items()):
        types = Counter(q["type"] for q in qs)
        yes_no = Counter(q["label"] for q in qs if q["type"] == "yes_no")
        mcq = Counter(q["label"] for q in qs if q["type"] == "multiple_choice")
        size = len(windows[wid]["chunk_ids"]) if wid in windows else "?"
        print(f"{wid}: {len(qs)} questions (window has {size} chunks)  {dict(types)}  "
              f"yes/no {dict(yes_no)}  MCQ {dict(sorted(mcq.items()))}")
        for q in qs:
            for e in validate_question(q, windows, chunks):
                print(f"  ERROR {q['qid']}: {e}")
                n_errors += 1
    print(f"{sum(map(len, by_window.values()))} questions, {n_errors} problems")
    sys.exit(1 if n_errors else 0)


if __name__ == "__main__":
    main()
