"""rag/: Azerbaijani lowercasing and the BM25 index."""
from azqanun.common.language import az_lower
import numpy as np

from azqanun.rag.dense import DenseIndex
from azqanun.rag.hybrid import HybridIndex, rrf
from azqanun.rag.bm25 import Bm25Index, tokenize
from azqanun.rag.rerank import RerankIndex


def test_az_lower():
    assert az_lower("İSTİSNA") == "istisna"
    assert az_lower("VERGİ ÖDƏYİCİSİ") == "vergi ödəyicisi"
    assert az_lower("QIRMIZI") == "qırmızı"
    assert len(az_lower("İ")) == 1


def test_tokenize_keeps_function_words_and_az_letters():
    assert tokenize(["Vergi ödəyicisi və İnzibati CƏRİMƏ"]) == [["vergi", "ödəyicisi", "və", "inzibati", "cərimə"]]


def test_search_finds_the_matching_chunk():
    chunks = [{"chunk_id": "a", "text": "Əmlak vergisinin dərəcələri"},
              {"chunk_id": "b", "text": "İNZİBATİ cərimələr və faizlər"},
              {"chunk_id": "c", "text": "Torpaq vergisi"}]
    hits = Bm25Index(chunks).search("inzibati cərimə", k=3)
    assert [c["chunk_id"] for c, _ in hits] == ["b"]


def test_real_index_has_every_chunk(data):
    index = Bm25Index(list(data.chunks.values()))
    assert len(index.chunks) == 581


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "c", "a"]], k=60)
    assert [i for i, _ in fused] == ["b", "a", "c"]
    assert abs(dict(fused)["b"] - (1 / 62 + 1 / 61)) < 1e-12


def fake_encoder(texts):
    """Bag of three keywords -> normalised vector, so the test needs no model download."""
    words = ("məmur", "vergi", "torpaq")
    v = np.array([[t.lower().count(w) + 1e-6 for w in words] for t in texts], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


CHUNKS = [{"chunk_id": "a", "text": "Torpaq vergisi torpaq sahələrinə görə"},
          {"chunk_id": "b", "text": "Vəzifəli şəxs (məmur) tələb edə bilməz"},
          {"chunk_id": "c", "text": "Əmlak vergisi"}]


def test_dense_search_and_cache(tmp_path):
    index = DenseIndex(CHUNKS, encoder=fake_encoder, model_name="fake", cache_dir=tmp_path)
    assert index.search("məmur nə istəyə bilər", k=1)[0][0]["chunk_id"] == "b"
    assert len(list(tmp_path.glob("fake_*.npy"))) == 1
    cached = DenseIndex(CHUNKS, encoder=lambda t: fake_encoder(t) if len(t) == 1 else 1 / 0,
                        model_name="fake", cache_dir=tmp_path)     # chunks come from the cache, not the encoder
    assert np.allclose(cached.vectors, index.vectors)


def test_hybrid_fuses_both_retrievers():
    hybrid = HybridIndex([Bm25Index(CHUNKS), DenseIndex(CHUNKS, encoder=fake_encoder, cache_dir=None)])
    hits = [c["chunk_id"] for c, _ in hybrid.search("torpaq vergisi", k=3)]
    assert hits[0] == "a" and set(hits) == {"a", "b", "c"}


def test_rerank_reorders_first_stage_candidates():
    first = Bm25Index(CHUNKS)                      # "vergisi" matches a and c; the scorer prefers c
    scorer = lambda q, texts: [1.0 if "Əmlak" in t else 0.0 for t in texts]
    hits = RerankIndex(first, scorer=scorer, depth=3).search("vergisi", k=2)
    assert [c["chunk_id"] for c, _ in hits] == ["c", "a"]


def test_gold_ranks_and_score():
    from azqanun.rag.retriever_evaluation import gold_ranks, score
    assert gold_ranks(["x", "g1", "y", "g2"], ["g2", "g1", "g3"]) == [4, 2, None]
    m = score([[1], [4, None], [None]])     # first rank 1, first rank 4 (1 of 2 gold), not found
    assert m["n"] == 3
    assert m["hit@1"] == 33.3 and m["hit@3"] == 33.3 and m["hit@5"] == 66.7
    assert m["recall@5"] == 50.0           # (1 + 0.5 + 0) / 3
    assert m["mrr"] == round((1 + 1 / 4) / 3, 3)


def test_evaluate_with_fake_retriever():
    from azqanun.rag.retriever_evaluation import evaluate

    class Fake:
        def search(self, query, k):
            return [({"chunk_id": cid}, 1.0) for cid in query.split()][:k]

    qs = [{"qid": "q1", "question": "a b", "gold_chunks": ["b"]},
          {"qid": "q2", "question": "c d", "gold_chunks": ["z"]}]
    metrics, rows = evaluate(Fake(), qs)
    assert rows[0]["ranks"] == [2] and rows[1]["ranks"] == [None]
    assert metrics["hit@1"] == 0.0 and metrics["hit@3"] == 50.0 and metrics["mrr"] == 0.25


def test_every_retriever_honours_exclude():
    scorer = lambda q, texts: [float(len(t)) for t in texts]
    retrievers = {"bm25": Bm25Index(CHUNKS),
                  "dense": DenseIndex(CHUNKS, encoder=fake_encoder, cache_dir=None)}
    retrievers["hybrid"] = HybridIndex([retrievers["bm25"], retrievers["dense"]])
    retrievers["rerank"] = RerankIndex(retrievers["hybrid"], scorer=scorer, depth=3)
    for name, r in retrievers.items():
        ids = [c["chunk_id"] for c, _ in r.search("torpaq vergisi məmur", k=3, exclude=frozenset({"a"}))]
        assert "a" not in ids and ids, name


def test_retrieve_then_answer_passes_retrieved_chunks_to_chat():
    import asyncio
    from azqanun.common.chat_system import Answer
    from azqanun.rag.systems import RetrieveThenAnswer

    class Chat:
        async def answer(self, question, context, hidden=frozenset()):
            self.seen = context
            return Answer(raw="{}", trace={"completion_tokens": 3})

    chat = Chat()
    system = RetrieveThenAnswer(Bm25Index(CHUNKS), chat, k=2)
    ans = asyncio.run(system.answer("torpaq vergisi", None, frozenset({"a"})))
    assert [c["chunk_id"] for c in chat.seen] == [c["chunk_id"] for c in ans.context] == ans.trace["retrieved"]
    assert "a" not in ans.trace["retrieved"] and ans.trace["completion_tokens"] == 3
