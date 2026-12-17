"""Put several eval runs side by side.

Usage: python -m azqanun.evaluation.compare outputs/eval/*/metrics.json > outputs/eval/comparison.md
"""
import json
import sys
from pathlib import Path

from azqanun.evaluation.report import HEADLINE, fmt, headline


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rows = []
    for p in argv:
        m = json.load(open(p, encoding="utf-8"))
        # old runs stored the per-split stats at the top level instead of under "details"
        details = m.get("details") or {k: v for k, v in m.items() if not k.startswith("_")}
        run = m.get("_run", {})
        rows.append((Path(p).parent.name, run.get("context") or "given", run.get("questions") or "",
                     details["overall"]["n"], m.get("headline") or headline(details)))

    cols = [(key, label) for key, label, *_ in HEADLINE if any(row[-1].get(key) is not None for row in rows)]
    print("All scores are percentages; higher is better. n differs by design between context modes (gold_only "
          "leaves out unanswerable items) and question files; with the same context and questions, a different n "
          "means a different benchmark version.\n")
    print("| Run | Context | Questions | n | " + " | ".join(label for _, label in cols) + " |")
    print("|---|---|---|---:|" + "---:|" * len(cols))
    for name, context, questions, n, h in rows:
        print(f"| {name} | {context} | {Path(questions).name if questions else 'default'} | {n} | "
              + " | ".join(fmt(h.get(key)) for key, _ in cols) + " |")


if __name__ == "__main__":
    main()
