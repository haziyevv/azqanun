"""Question rows: the shared format of the benchmark questions (data/eval/questions.jsonl) and the
generated training questions (data/train/qa.jsonl). common/context_builder.py turns them into items.

One JSON object per line:
  qid               "<window>_qNN" (eval) or "<window>_<hash>" (train); becomes the item id
  window_id         window the question was written from
  type              yes_no | multiple_choice | open_ended
  question          question text; multiple-choice options appended as "A) ..." lines
  gold_chunks       chunk ids that answer the question (1..CONTEXT_SIZE)
  cited             clause ids the answer relies on; each clause is in the gold chunks
  label             "Yes"/"No" (yes_no), "A".."D" (multiple_choice), null (open_ended)
  reference_answer  conclusion, blank line, reasoning
  key_facts         amounts / rates / deadlines the conclusion states (open_ended only)
"""
import re
from collections import Counter

from azqanun.common.language import language_leak
from azqanun.common.clause_operations import PROVISION_IN_TEXT, contains_clause
from azqanun.common.task_prompt import CONTEXT_SIZE

QUESTION_TYPES = ("yes_no", "multiple_choice", "open_ended")
LABELS = {"yes_no": {"Yes", "No"}, "multiple_choice": set("ABCD"), "open_ended": {None}}
OPTION_LINE = re.compile(r"^([A-D])\) \S", re.M)


def question_stem(question: str) -> str:
    """Question text without the appended multiple-choice option lines."""
    m = OPTION_LINE.search(question)
    return question[:m.start()].rstrip() if m else question


def duplicate_qids(questions: list[dict]) -> list[str]:
    """qids that occur more than once. The qid becomes the item id, and runs join question files on it."""
    return sorted(qid for qid, n in Counter(q.get("qid") for q in questions).items() if n > 1)


def validate_question(q: dict, windows: dict, chunks: dict) -> list[str]:
    """Problems with one question row; empty if it is usable.

    An unknown window or type stops the check (the other checks need them); otherwise every check runs
    and each failing one adds one message, in the order below.
    """
    window = windows.get(q.get("window_id"))
    if window is None:
        return [f"unknown window {q.get('window_id')!r}"]
    if q.get("type") not in QUESTION_TYPES:
        return [f"unknown type {q.get('type')!r}"]
    checks = (
        _check_question_text(q),
        _check_gold_count(q),
        _check_gold_in_window(q, window),
        _check_options(q),
        _check_no_provision(q),
        _check_label(q),
        _check_reference_answer(q),
        _check_citations(q, chunks),
        _check_language(q),
    )
    return [error for error in checks if error]


# Each check returns an error message, or None if the row passes it. q has a known window and type.

def _gold(q: dict) -> list[str]:
    return q.get("gold_chunks") or []


def _check_question_text(q: dict) -> str | None:
    """There is a question to ask: the text without the multiple-choice options is not empty."""
    if not question_stem(q.get("question") or "").strip():
        return "empty question text"


def _check_gold_count(q: dict) -> str | None:
    gold = _gold(q)
    if not 1 <= len(gold) <= CONTEXT_SIZE or len(set(gold)) != len(gold):
        return f"gold_chunks must be 1-{CONTEXT_SIZE} distinct chunk ids, got {gold}"


def _check_gold_in_window(q: dict, window: dict) -> str | None:
    gold = _gold(q)
    if any(c not in window["chunk_ids"] for c in gold):
        return f"gold chunks {gold} not all in window {window['window_id']}"


def _check_options(q: dict) -> str | None:
    """Multiple-choice questions, and only they, end with exactly the options A) to D)."""
    options = OPTION_LINE.findall(q.get("question") or "")
    is_mcq = q["type"] == "multiple_choice"
    if is_mcq != bool(options) or (options and options != list("ABCD")):
        return f"options {options} do not fit type {q['type']}"


def _check_no_provision(q: dict) -> str | None:
    """The question must not give away where the answer is (the word for article or clause, or a clause id)."""
    if PROVISION_IN_TEXT.search(question_stem(q.get("question") or "")):
        return "question names a provision (the word for article or clause, or a clause id)"


def _check_label(q: dict) -> str | None:
    if q.get("label") not in LABELS[q["type"]]:
        return f"label {q.get('label')!r} does not fit type {q['type']}"


def _check_reference_answer(q: dict) -> str | None:
    if not (q.get("reference_answer") or "").strip():
        return "empty reference_answer"


def _check_citations(q: dict, chunks: dict) -> str | None:
    """Every cited clause is itself in the gold chunks (contains_clause); a mere reference to it is not enough."""
    gold_text = "\n".join(chunks[c]["text"] for c in _gold(q) if c in chunks)
    missing = [b for b in q.get("cited", []) if not contains_clause(b, gold_text)]
    if missing:
        return f"cited {missing} not clauses in the gold chunks"


def _check_language(q: dict) -> str | None:
    if language_leak(q.get("question") or ""):
        return "Turkish/English leakage in the question"
