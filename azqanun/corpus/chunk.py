"""Split articles into clause-aligned chunks (<= MAX_CHARS) and group them into windows.

Usage: python -m azqanun.corpus.chunk [data/clean/vergi_articles.jsonl] [data/clean]
Writes chunks.jsonl and windows.jsonl to the output directory.
"""
import random
import re
import sys
from pathlib import Path

from azqanun.common.io import load_jsonl, write_jsonl
from azqanun.common.clause_operations import continuation_marker

MAX_CHARS = 2000
WINDOW_SIZE = 12
EVAL_FRACTION = 0.2
MIN_EVAL_WINDOW = 8
SEED = 42


def split_units(article):
    """Split article text into top-level clause units (e.g. 101.1, 101.1-1)."""
    aid = re.escape(article["article_id"])
    clause_re = re.compile(rf"^({aid}\.\d+(?:-\d+)?)\.?\s")
    units, cur = [], None
    for line in article["text"].split("\n"):
        m = clause_re.match(line)
        if m:
            cur = {"id": m.group(1), "lines": [line]}
            units.append(cur)
        elif cur is None:
            cur = {"id": article["article_id"], "lines": [line]}  # preamble / article without clauses
            units.append(cur)
        else:
            cur["lines"].append(line)
    for u in units:
        u["text"] = "\n".join(u.pop("lines")).strip()
    return [u for u in units if u["text"]]


def split_long(unit):
    """Split a unit longer than MAX_CHARS at subclause lines (101.1.1), then at line breaks."""
    if len(unit["text"]) <= MAX_CHARS:
        return [unit]
    sub_re = re.compile(rf"^({re.escape(unit['id'])}\.\d+(?:-\d+)?)\.?\s")
    parts, cur = [], {"id": unit["id"], "lines": []}
    for line in unit["text"].split("\n"):
        m = sub_re.match(line)
        if m:
            if cur["lines"]:
                parts.append(cur)
            cur = {"id": m.group(1), "lines": [line]}
        else:
            cur["lines"].append(line)
    parts.append(cur)
    out = []
    for p in parts:
        first = len(out)
        text = "\n".join(p["lines"]).strip()
        if len(text) <= MAX_CHARS:
            out.append({"id": p["id"], "text": text})
            continue
        # fallback: pack lines, hard-cut a single line only if it alone exceeds the limit
        buf = ""
        for line in text.split("\n"):
            while len(line) > MAX_CHARS:
                if buf:
                    out.append({"id": p["id"], "text": buf})
                    buf = ""
                out.append({"id": p["id"], "text": line[:MAX_CHARS]})
                line = line[MAX_CHARS:]
            if buf and len(buf) + 1 + len(line) > MAX_CHARS:
                out.append({"id": p["id"], "text": buf})
                buf = line
            else:
                buf = f"{buf}\n{line}" if buf else line
        if buf:
            out.append({"id": p["id"], "text": buf})
        for piece in out[first + 1:]:  # mark continuation pieces so the clause id stays visible
            piece["text"] = f"{continuation_marker(piece['id'])}\n{piece['text']}"
    return out


def build_chunks(articles):
    chunks = []
    for a in articles:
        header = f"Maddə {a['article_id']}. {a['title']}"
        units = [p for u in split_units(a) for p in split_long(u)]
        cur = None
        for u in units:
            if cur and len(cur["body"]) + 1 + len(u["text"]) <= MAX_CHARS:
                cur["body"] += "\n" + u["text"]
                if u["id"] not in cur["clause_ids"]:
                    cur["clause_ids"].append(u["id"])
            else:
                cur = {"article_id": a["article_id"], "part": a["part"], "chapter": a["chapter"],
                       "header": header, "body": u["text"], "clause_ids": [u["id"]]}
                chunks.append(cur)
    for i, c in enumerate(chunks):
        c["chunk_id"] = f"c{i:04d}"
        c["text"] = f"{c.pop('header')}\n{c.pop('body')}"
        c["n_chars"] = len(c["text"])
    return chunks


def build_windows(chunks):
    """Consecutive whole articles within the same chapter, about WINDOW_SIZE chunks per window.

    Windows never cut an article, so the window-level train/eval split is also an article-level
    split: no article has chunks in both splits.
    """
    by_chapter = {}
    for c in chunks:
        by_chapter.setdefault((c["part"], c["chapter"]), []).append(c)
    windows = []
    for (part, chapter), cs in by_chapter.items():
        articles = []
        for c in cs:
            if not articles or articles[-1][0]["article_id"] != c["article_id"]:
                articles.append([])
            articles[-1].append(c)
        groups, cur = [], []
        for a in articles:
            cur += a
            if len(cur) >= WINDOW_SIZE:
                groups.append(cur)
                cur = []
        if cur:
            groups.append(cur)
        if len(groups) > 1 and len(groups[-1]) < WINDOW_SIZE // 2:
            groups[-2].extend(groups.pop())  # avoid tiny trailing windows
        for g in groups:
            windows.append({"part": part, "chapter": chapter, "chunk_ids": [c["chunk_id"] for c in g],
                            "article_ids": list(dict.fromkeys(c["article_id"] for c in g))})
    # stratified eval split: ~EVAL_FRACTION of each part's chunks, picked as whole windows.
    # Only windows with >= MIN_EVAL_WINDOW chunks qualify, so every eval item can get
    # 5 same-window chunks even after its gold chunks are removed.
    rng = random.Random(SEED)
    for part in sorted({w["part"] for w in windows}):
        ws = [w for w in windows if w["part"] == part]
        target = EVAL_FRACTION * sum(len(w["chunk_ids"]) for w in ws)
        cands = [w for w in ws if len(w["chunk_ids"]) >= MIN_EVAL_WINDOW]
        rng.shuffle(cands)
        n = 0
        for w in ws:
            w["split"] = "train"
        for w in cands:
            if n >= target:
                break
            w["split"] = "eval"
            n += len(w["chunk_ids"])
    for i, w in enumerate(windows):
        w["window_id"] = f"w{i:03d}"
    return windows


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    src = argv[0] if len(argv) > 0 else "data/clean/vergi_articles.jsonl"
    out_dir = Path(argv[1] if len(argv) > 1 else "data/clean")
    chunks = build_chunks(load_jsonl(src))
    windows = build_windows(chunks)
    split_of = {cid: w["split"] for w in windows for cid in w["chunk_ids"]}
    for c in chunks:
        c["split"] = split_of[c["chunk_id"]]
    write_jsonl(out_dir / "chunks.jsonl", chunks)
    write_jsonl(out_dir / "windows.jsonl", windows)
    print(f"{len(chunks)} chunks, {len(windows)} windows -> {out_dir}")


if __name__ == "__main__":
    main()
