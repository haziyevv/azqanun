"""Hybrid retrieval: BM25 and dense rankings fused with Reciprocal Rank Fusion (RRF).

RRF score of a chunk = sum over retrievers of 1 / (k + rank), rank counted from 1, k = 60 by default
(Cormack et al., 2009). It uses only ranks, so the very different BM25 and cosine score scales need no tuning.

Usage: python -m azqanun.rag.hybrid "sual mətni" [-k 5]
"""
import argparse

from azqanun.rag.dense import DenseIndex
from azqanun.rag.bm25 import Bm25Index


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked id lists (best first) into one list of (id, RRF score), best first; ties keep first-seen order."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


class HybridIndex:
    def __init__(self, retrievers: list, k_rrf: int = 60, depth: int = 100):
        """retrievers: objects with .chunks and .search(query, k, exclude) -> [(chunk, score)];
        depth = ranks fused per retriever."""
        self.retrievers = retrievers
        self.k_rrf, self.depth = k_rrf, depth
        self.by_id = {c["chunk_id"]: c for r in retrievers for c in r.chunks}

    @classmethod
    def from_dir(cls, **kw) -> "HybridIndex":
        return cls([Bm25Index.from_dir(), DenseIndex.from_dir()], **kw)

    def search(self, query: str, k: int = 5, exclude=frozenset()) -> list[tuple[dict, float]]:
        rankings = [[c["chunk_id"] for c, _ in r.search(query, self.depth, exclude)] for r in self.retrievers]
        return [(self.by_id[i], s) for i, s in rrf(rankings, self.k_rrf)[:k]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args(argv)
    for chunk, score in HybridIndex.from_dir().search(a.query, a.k):
        print(f"{score:.4f}  {chunk['chunk_id']}  {chunk['clause_ids'][:4]}  {chunk['text'].splitlines()[0][:80]}")


if __name__ == "__main__":
    main()
