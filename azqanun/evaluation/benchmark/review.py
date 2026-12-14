"""Embed a bench JSONL into the human review page (review_template.html next to this file).

Usage: python -m azqanun.evaluation.benchmark.review [data/eval/azlegal_bench.jsonl] [outputs/review/review.html]
The page is a generated view, so it goes to outputs/ (not versioned), not data/.
"""
import sys
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent / "review_template.html"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    src = argv[0] if len(argv) > 0 else "data/eval/azlegal_bench.jsonl"
    dst = Path(argv[1] if len(argv) > 1 else "outputs/review/review.html")
    data = open(src, encoding="utf-8").read().replace("</", "<\\/")
    tpl = TEMPLATE.read_text(encoding="utf-8")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(tpl.replace("__DATA__", data), encoding="utf-8")
    print("->", dst)


if __name__ == "__main__":
    main()
