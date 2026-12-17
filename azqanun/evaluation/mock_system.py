"""Test-only system for the evaluation runner: MockSystem answers without a model, to check the pipeline:
oracle (gold answer, must score 100), always_abstain, garbage (invalid JSON).
Real systems (ChatSystem, RetrieveThenAnswer) are product code in common/chat_system.py and rag/systems.py.
"""
import json

from azqanun.common.chat_system import Answer
from azqanun.common.task_prompt import NO_ANSWER


class MockSystem:
    """Answers without a model. Only the oracle looks at gold, found by question text, to check the scoring."""

    MODES = ("oracle", "always_abstain", "garbage")

    def __init__(self, mode, items):
        if mode not in self.MODES:
            raise ValueError(f"unknown mock mode {mode!r}; choose from {self.MODES}")
        self.mode = mode
        self.gold = {}
        for it in items if mode == "oracle" else ():   # only the oracle needs gold
            if it["question"] in self.gold:
                raise ValueError(f"question text appears twice in the bench (item {it['id']}); oracle cannot tell them apart")
            self.gold[it["question"]] = it["gold"]

    async def answer(self, question, context, hidden=frozenset()):
        if self.mode == "oracle":
            g = self.gold[question]
            raw = json.dumps({"answerable": g["answerable"], "cited": g["cited"], "answer": g["reference_answer"]},
                             ensure_ascii=False)
        elif self.mode == "always_abstain":
            raw = json.dumps({"answerable": False, "cited": [], "answer": NO_ANSWER}, ensure_ascii=False)
        else:
            raw = "not json"
        return Answer(raw=raw, trace={"completion_tokens": None})
