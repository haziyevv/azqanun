"""common/context_builder.py: items with a 5-chunk context."""
import random

from azqanun.common.context_builder import hidden_chunks, make_items
from azqanun.common.task_prompt import CONTEXT_SIZE, NO_ANSWER

CHUNKS = {"c1": {"text": "1.1. Qayda."}, "c2": {"text": "Bax 1.1 bəndinə."},
          "c3": {"text": "Bu Məcəllənin 1.1-ci maddəsinə uyğun olaraq."},
          **{f"d{i}": {"text": f"{i + 2}.1. Başqa qayda."} for i in range(5)}}
WINDOWS = {"w1": {"window_id": "w1", "split": "train", "chapter": "I", "chunk_ids": ["c1", "c2"]},
           "w2": {"window_id": "w2", "split": "train", "chapter": "I", "chunk_ids": ["c3"] + [f"d{i}" for i in range(5)]}}
QUESTION = {"qid": "w1_q01", "window_id": "w1", "type": "open_ended", "question": "Qayda nədir?", "gold_chunks": ["c1"],
            "cited": ["1.1"], "label": None, "reference_answer": "Qayda.\n\nəsas", "key_facts": []}


def test_answerable_item_has_gold_and_five_chunks():
    items, n_fallback, _ = make_items([QUESTION], WINDOWS, CHUNKS, "train", random.Random(0), unanswerable_fraction=0)
    ids = [c["chunk_id"] for c in items[0]["context"]]
    assert len(ids) == CONTEXT_SIZE and "c1" in ids and n_fallback == 1   # window w1 is too small
    assert items[0]["gold"]["answerable"] and items[0]["meta"]["gold_chunks"] == ["c1"]


def test_unanswerable_fallback_skips_chunks_that_mention_a_cited_clause():
    for seed in range(20):
        items, n_fallback, _ = make_items([QUESTION], WINDOWS, CHUNKS, "train", random.Random(seed),
                                          unanswerable_fraction=1)
        ids = {c["chunk_id"] for c in items[0]["context"]}
        assert ids == {f"d{i}" for i in range(5)} and n_fallback == 1, seed     # never c1, c2 or c3
        assert items[0]["gold"]["reference_answer"] == NO_ANSWER


def test_hidden_chunks_are_gold_and_mentions():
    assert hidden_chunks(QUESTION, CHUNKS) == {"c1", "c2", "c3"}
