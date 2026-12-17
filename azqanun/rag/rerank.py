"""Reranking: a cross-encoder (default BAAI/bge-reranker-v2-m3) rescores the top candidates of a first-stage
retriever (usually the hybrid BM25 + dense index) by reading question and chunk together.

Slower than the first stage (one model pass per question-chunk pair), so only the top `depth` candidates are
rescored. Needs the optional dependency: pip install -e ".[rag]".

Usage: python -m azqanun.rag.rerank "sual mətni" [-k 5] [--depth 20]
"""
import argparse
from collections.abc import Callable

MODEL = "BAAI/bge-reranker-v2-m3"
Scorer = Callable[[str, list[str]], list[float]]     # (question, chunk texts) -> relevance scores, higher is better


def load_scorer(model_name: str = MODEL, max_length: int = 1024, batch_size: int = 16) -> Scorer:
    import torch
    from sentence_transformers import CrossEncoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(model_name, device=device, max_length=max_length,
                         model_kwargs={"torch_dtype": torch.float16} if device == "cuda" else {})

    def score(question: str, texts: list[str]) -> list[float]:
        return [float(s) for s in model.predict([(question, t) for t in texts], batch_size=batch_size,
                                                show_progress_bar=False)]
    return score


class RerankIndex:
    def __init__(self, first_stage, scorer: Scorer | None = None, depth: int = 20, model_name: str = MODEL):
        """first_stage: object with .search(query, k, exclude) -> [(chunk, score)]; depth: candidates rescored per question."""
        self.first_stage = first_stage
        self.score = scorer or load_scorer(model_name)
        self.depth = depth

    def search(self, query: str, k: int = 5, exclude=frozenset()) -> list[tuple[dict, float]]:
        candidates = [c for c, _ in self.first_stage.search(query, max(self.depth, k), exclude)]
        scores = self.score(query, [c["text"] for c in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda cs: -cs[1])
        return ranked[:k]


def main(argv=None):
    from azqanun.rag.hybrid import HybridIndex
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--depth", type=int, default=20)
    a = ap.parse_args(argv)
    for chunk, score in RerankIndex(HybridIndex.from_dir(), depth=a.depth).search(a.query, a.k):
        print(f"{score:7.3f}  {chunk['chunk_id']}  {chunk['clause_ids'][:4]}  {chunk['text'].splitlines()[0][:80]}")


if __name__ == "__main__":
    main()
