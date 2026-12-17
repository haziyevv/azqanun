"""Build retrievers by name: bm25, dense (bge-m3), hybrid (BM25 + dense, RRF), rerank (hybrid + bge-reranker).

Used by rag/systems.py (the answering system) and rag/retriever_evaluation.py (index quality).
Every retriever has .search(query, k, exclude=frozenset()) -> [(chunk, score)], best first.
"""
from pathlib import Path

from azqanun.common.io import REPO_ROOT, load_jsonl

RETRIEVERS = ["bm25", "dense", "hybrid", "rerank"]
CLEAN_DIR = REPO_ROOT / "data" / "clean"


def build_retrievers(names: list[str], clean_dir: Path, depth: int) -> dict:
    """Retrievers by name, sharing the underlying indexes; the models are loaded only when a name needs them."""
    from azqanun.rag.bm25 import Bm25Index
    chunks = load_jsonl(clean_dir / "chunks.jsonl")
    built: dict = {}
    if {"bm25", "hybrid", "rerank"} & set(names):
        built["bm25"] = Bm25Index(chunks)
    if {"dense", "hybrid", "rerank"} & set(names):
        from azqanun.rag.dense import DenseIndex
        built["dense"] = DenseIndex(chunks)
    if {"hybrid", "rerank"} & set(names):
        from azqanun.rag.hybrid import HybridIndex
        built["hybrid"] = HybridIndex([built["bm25"], built["dense"]])
    if "rerank" in names:
        from azqanun.rag.rerank import RerankIndex
        built["rerank"] = RerankIndex(built["hybrid"], depth=depth)
    return {n: built[n] for n in names}
