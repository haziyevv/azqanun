"""Context builder: questions -> items with a 5-chunk context.
Shared by the benchmark (evaluation/benchmark/build.py) and the training data (syndata/build.py).

Every item has exactly CONTEXT_SIZE chunks, shuffled.
Answerable: gold chunks + distractors from the same window.
About UNANSWERABLE_FRACTION of questions become unanswerable: gold chunks are dropped and the
context is filled with same-window chunks (on-topic hard negatives). Chunks that mention any cited
clause id (e.g. continuation pieces of a gold clause) are excluded so they cannot accidentally answer.
Unanswerable items still need a human check: a neighbouring clause may answer the question in other words.
"""
from azqanun.common.clause_operations import mentions_clause
from azqanun.common.task_prompt import CONTEXT_SIZE, NO_ANSWER

UNANSWERABLE_FRACTION = 0.15


def make_items(questions, windows, chunks, split, rng, unanswerable_fraction=UNANSWERABLE_FRACTION):
    """Question rows (common/questions.py) -> items.

    Fallback chunks for a too-small window come only from windows of the same `split`, so eval
    chunks never reach training items and vice versa.
    Returns (items, n_fallback, n_nocite).
    """
    n_unans = round(len(questions) * unanswerable_fraction)
    unans_idx = set(rng.sample(range(len(questions)), n_unans))
    split_chunk_ids = [c for w in windows.values() if w["split"] == split for c in w["chunk_ids"]]

    items, n_fallback, n_nocite = [], 0, 0
    for i, q in enumerate(questions):
        window = windows[q["window_id"]]
        if i in unans_idx:
            pool = [c for c in window["chunk_ids"] if c not in q["gold_chunks"] and not _mentions_any(q, chunks[c])]
            ctx_ids = rng.sample(pool, min(len(pool), CONTEXT_SIZE))
            if len(ctx_ids) < CONTEXT_SIZE:
                n_fallback += 1
                other = [c for c in split_chunk_ids if c not in window["chunk_ids"] and not _mentions_any(q, chunks[c])]
                ctx_ids += rng.sample(other, CONTEXT_SIZE - len(ctx_ids))
            gold = {"answerable": False, "cited": [], "reference_answer": NO_ANSWER, "key_facts": [], "label": None}
            qtype = "unanswerable"
        else:
            pool = [c for c in window["chunk_ids"] if c not in q["gold_chunks"]]
            n_dist = CONTEXT_SIZE - len(q["gold_chunks"])
            if len(pool) >= n_dist:
                ctx_ids = q["gold_chunks"] + rng.sample(pool, n_dist)
            else:  # window too small: top up from other windows of the same split
                n_fallback += 1
                other = [c for c in split_chunk_ids if c not in window["chunk_ids"]]
                ctx_ids = q["gold_chunks"] + pool + rng.sample(other, n_dist - len(pool))
            gold = {"answerable": True, "cited": q["cited"], "reference_answer": q["reference_answer"],
                    "key_facts": q["key_facts"], "label": q["label"]}
            qtype = q["type"]
            n_nocite += not q["cited"]
        rng.shuffle(ctx_ids)
        meta = {"type": qtype, "original_type": q["type"], "chapter": window["chapter"],
                "window_id": q["window_id"],
                "gold_chunks": q["gold_chunks"] if gold["answerable"] else [],
                "n_gold": len(q["gold_chunks"]) if gold["answerable"] else 0, "n_context": len(ctx_ids)}
        items.append({
            "id": q["qid"],  # the question id: stable across rebuilds
            "question": q["question"],
            "context": [{"chunk_id": c, "text": chunks[c]["text"]} for c in ctx_ids],
            "gold": gold,
            "meta": meta,
        })
    return items, n_fallback, n_nocite


def _mentions_any(question: dict, chunk: dict) -> bool:
    """The chunk mentions one of the question's cited clauses, so it could answer it."""
    return any(mentions_clause(b, chunk["text"]) for b in question["cited"])


def hidden_chunks(question: dict, chunks: dict) -> frozenset[str]:
    """Chunk ids a system searching the whole Code must not see for this question to stay unanswerable:
    its gold chunks and every chunk that mentions a cited clause (the same rule as the unanswerable contexts above)."""
    mentioning = {cid for cid, c in chunks.items() if _mentions_any(question, c)}
    return frozenset(question["gold_chunks"]) | mentioning
