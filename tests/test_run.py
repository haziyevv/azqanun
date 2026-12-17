"""evaluation/run.py and evaluation/mock_system.py: context selection, open-mode helpers, the mocks."""
import asyncio

import pytest

from azqanun.evaluation.metrics import score_item
from azqanun.evaluation.mock_system import MockSystem

CONTEXT = [{"chunk_id": "c0001", "text": "Maddə 1. Test\n1.1. Vergi ödəyicisi bəyannamə verir."}]
ITEM = {"id": "w001_q01", "question": "Bəyannaməni kim verir?", "context": CONTEXT,
        "gold": {"answerable": True, "cited": ["1.1"], "label": None, "key_facts": [],
                 "reference_answer": "Vergi ödəyicisi.\n\n1.1 bəndinə görə vergi ödəyicisi bəyannamə verir."},
        "meta": {"type": "open_ended"}}


def test_oracle_mock_scores_full_marks():
    ans = asyncio.run(MockSystem("oracle", [ITEM]).answer(ITEM["question"], CONTEXT))
    s = score_item(ITEM, ans.raw)
    assert s["json_valid"] and s["abstain_correct"] and s["cit_f1"] == 1.0 and s["halluc_cites"] == 0


def test_mock_refuses_duplicate_question_text_only_for_oracle():
    twice = [ITEM, {**ITEM, "id": "w001_q02"}]
    with pytest.raises(ValueError, match="twice"):
        MockSystem("oracle", twice)
    ans = asyncio.run(MockSystem("always_abstain", twice).answer(ITEM["question"], CONTEXT))
    assert score_item({**ITEM, "gold": {**ITEM["gold"], "answerable": False}}, ans.raw)["abstain_correct"]


def test_select_context_gold_only_keeps_gold_chunks_in_order():
    from azqanun.evaluation.run import select_context
    ctx = [{"chunk_id": c, "text": c} for c in ["c3", "c1", "c9", "c2", "c5"]]
    item = {"context": ctx, "gold": {"answerable": True}, "meta": {"gold_chunks": ["c2", "c3"]}}
    assert select_context(item, "given") is ctx
    assert [c["chunk_id"] for c in select_context(item, "gold_only")] == ["c3", "c2"]
    unanswerable = {"context": ctx, "gold": {"answerable": False}, "meta": {"gold_chunks": []}}
    assert select_context(unanswerable, "gold_only") is None
    with pytest.raises(ValueError):
        select_context(item, "closed")
    broken = {**item, "meta": {"gold_chunks": ["c2", "c7"]}}     # c7 is not in the context
    with pytest.raises(ValueError, match="not all in its context"):
        select_context(broken, "gold_only")


def test_open_mode_helpers():
    from azqanun.common.chat_system import Answer
    from azqanun.common.context_builder import hidden_chunks
    from azqanun.evaluation.run import apply_questions, load_factory, parse_system_args, retrieval_fields
    assert load_factory("azqanun.evaluation.mock_system:MockSystem") is MockSystem
    assert parse_system_args(["retriever=rerank", "depth=20"]) == {"retriever": "rerank", "depth": "20"}
    with pytest.raises(ValueError):
        parse_system_args(["rerank"])
    items = [{**ITEM, "id": "q1"}, {**ITEM, "id": "q2"}]
    assert [it["question"] for it in apply_questions(items, [{"qid": "q2", "question": "sadə"}])] == ["sadə"]

    item = {**ITEM, "meta": {"gold_chunks": ["c0001"]}}
    found = Answer(raw="{}", context=[{"chunk_id": "c0009", "text": ""}, {"chunk_id": "c0001", "text": ""}])
    assert retrieval_fields(item, found, frozenset({"c0009"})) == {
        "context_ids": ["c0009", "c0001"], "gold_retrieved": True, "hidden_leak": True}
    assert retrieval_fields(item, Answer(raw="{}"), frozenset())["gold_retrieved"] is None

    chunks = {"c1": {"text": "1.1. Qayda."}, "c2": {"text": "Bax 1.1 bəndinə."}, "c3": {"text": "2.1. Başqa."}}
    assert hidden_chunks({"gold_chunks": ["c1"], "cited": ["1.1"]}, chunks) == {"c1", "c2"}
