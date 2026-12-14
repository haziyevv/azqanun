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
        rows.append((Path(p).parent.name, details["overall"]["n"], m.get("headline") or headline(details)))

    cols = [(key, label) for key, label, *_ in HEADLINE if any(h.get(key) is not None for _, _, h in rows)]
    print("All scores are percentages; higher is better. Runs with a different n used a different benchmark version.\n")
    print("| Run | n | " + " | ".join(label for _, label in cols) + " |")
    print("|---|---:|" + "---:|" * len(cols))
    for name, n, h in rows:
        print(f"| {name} | {n} | " + " | ".join(fmt(h.get(key)) for key, _ in cols) + " |")


if __name__ == "__main__":
    main()
