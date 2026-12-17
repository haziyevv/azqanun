"""BM25 index over all chunks of the Code (data/clean/chunks.jsonl), built with bm25s.

Text is lowercased with common.language.az_lower before tokenizing (correct İ/I handling), and no stopword
list is used (bm25s has none for Azerbaijani). The index builds in well under a second, so it is not saved.

Usage: python -m azqanun.rag.bm25 "sual mətni" [-k 5] [--clean data/clean]
"""
import argparse
import sys

import bm25s

from azqanun.common.io import REPO_ROOT, load_jsonl
from azqanun.common.language import az_lower


def tokenize(texts: list[str]) -> list[list[str]]:
    return bm25s.tokenize([az_lower(t) for t in texts], lower=False, stopwords=None,
                          return_ids=False, show_progress=False)


class Bm25Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.bm25 = bm25s.BM25()
        self.bm25.index(tokenize([c["text"] for c in chunks]), show_progress=False)

    @classmethod
    def from_dir(cls, clean_dir=REPO_ROOT / "data" / "clean") -> "Bm25Index":
        return cls(load_jsonl(clean_dir / "chunks.jsonl"))

    def search(self, query: str, k: int = 5, exclude=frozenset()) -> list[tuple[dict, float]]:
        """Top-k (chunk, score) for a question, best first, without the chunk ids in `exclude`.
        Chunks with score 0 (no shared word) are left out."""
        n = min(k + len(exclude), len(self.chunks))
        ids, scores = self.bm25.retrieve(tokenize([query]), k=n, show_progress=False)
        hits = [(self.chunks[int(i)], float(s)) for i, s in zip(ids[0], scores[0]) if s > 0]
        return [(c, s) for c, s in hits if c["chunk_id"] not in exclude][:k]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--clean", default=str(REPO_ROOT / "data" / "clean"))
    a = ap.parse_args(argv)
    from pathlib import Path
    index = Bm25Index.from_dir(Path(a.clean))
    for chunk, score in index.search(a.query, a.k):
        print(f"{score:6.2f}  {chunk['chunk_id']}  {chunk['clause_ids'][:4]}  {chunk['text'].splitlines()[0][:80]}")


if __name__ == "__main__":
    sys.exit(main())
