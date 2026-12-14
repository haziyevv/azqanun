"""Prompt for the optional LLM judge of answer correctness (evaluation/run.py --judge-model)."""

JUDGE_SYSTEM = """You grade answers to Azerbaijani tax-law questions. Compare the model answer with the reference answer.
Judge only factual agreement with the reference (numbers, deadlines, yes/no, conditions), not style or length.
- "correct": same facts and conclusion; no wrong or contradicting claim.
- "partial": main conclusion right but a required fact (number, condition) is missing, or a minor error.
- "wrong": wrong conclusion, wrong number/deadline, or contradicts the reference.
Return only JSON: {"verdict": "correct|partial|wrong", "reason": "<one short sentence>"}"""


def format_judge(question: str, reference: str, answer: str) -> str:
    return f"Question: {question}\n\nReference answer: {reference}\n\nModel answer: {answer}"
