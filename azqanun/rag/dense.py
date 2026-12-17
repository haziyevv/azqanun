"""Dense retrieval over all chunks with an embedding model (default BAAI/bge-m3, multilingual, handles Azerbaijani).

Chunk embeddings are cached in outputs/rag/ (regenerable), keyed by model and chunk texts, so only the first
run encodes the Code. Vectors are L2-normalised; the score is cosine similarity.
Needs the optional dependency: pip install -e ".[rag]".

Usage: python -m azqanun.rag.dense "sual mətni" [-k 5]
"""
import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np

from azqanun.common.io import REPO_ROOT, load_jsonl

MODEL = "BAAI/bge-m3"
CACHE_DIR = REPO_ROOT / "outputs" / "rag"
Encoder = Callable[[list[str]], np.ndarray]     # texts -> (n, dim) L2-normalised vectors


def load_encoder(model_name: str = MODEL, max_seq_length: int = 1024, batch_size: int = 16) -> Encoder:
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device,
                                model_kwargs={"torch_dtype": torch.float16} if device == "cuda" else {})
    model.max_seq_length = max_seq_length       # chunks are <= 2000 characters, well under 1024 tokens

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=len(texts) > 50).astype(np.float32)
    return encode


class DenseIndex:
    def __init__(self, chunks: list[dict], encoder: Encoder | None = None, model_name: str = MODEL,
                 cache_dir: Path | None = CACHE_DIR):
        self.chunks = chunks
        self.encode = encoder or load_encoder(model_name)
        key = hashlib.sha256((model_name + "\0" + "\0".join(c["text"] for c in chunks)).encode()).hexdigest()[:16]
        path = cache_dir / f"{model_name.replace('/', '_')}_{key}.npy" if cache_dir else None
        if path and path.exists():
            self.vectors = np.load(path)
        else:
            self.vectors = self.encode([c["text"] for c in chunks])
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, self.vectors)

    @classmethod
    def from_dir(cls, clean_dir=REPO_ROOT / "data" / "clean", **kw) -> "DenseIndex":
        return cls(load_jsonl(Path(clean_dir) / "chunks.jsonl"), **kw)

    def search(self, query: str, k: int = 5, exclude=frozenset()) -> list[tuple[dict, float]]:
        """Top-k (chunk, cosine) for a question, best first, without the chunk ids in `exclude`."""
        scores = self.vectors @ self.encode([query])[0]
        ranked = (int(i) for i in np.argsort(-scores) if self.chunks[int(i)]["chunk_id"] not in exclude)
        return [(self.chunks[i], float(scores[i])) for _, i in zip(range(k), ranked)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args(argv)
    for chunk, score in DenseIndex.from_dir().search(a.query, a.k):
        print(f"{score:6.3f}  {chunk['chunk_id']}  {chunk['clause_ids'][:4]}  {chunk['text'].splitlines()[0][:80]}")


if __name__ == "__main__":
    main()
