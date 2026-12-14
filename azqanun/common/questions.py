"""Question rows: the shared format of the benchmark questions (data/eval/questions.jsonl) and the
generated training questions (data/train/qa.jsonl). common/items.py turns them into items.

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

from azqanun.common.language import language_leak
from azqanun.common.tax_code import CONTEXT_SIZE, PROVISION_IN_TEXT, mentions_clause

QUESTION_TYPES = ("yes_no", "multiple_choice", "open_ended")
LABELS = {"yes_no": {"Yes", "No"}, "multiple_choice": set("ABCD"), "open_ended": {None}}
OPTION_LINE = re.compile(r"^([A-D])\) \S", re.M)


def question_stem(question: str) -> str:
    """Question text without the appended multiple-choice option lines."""
    m = OPTION_LINE.search(question)
    return question[:m.start()].rstrip() if m else question


def validate_question(q: dict, windows: dict, chunks: dict) -> list[str]:
    """Problems with one question row; empty if it is usable."""
    errors = []
    window = windows.get(q.get("window_id"))
    if window is None:
        return [f"unknown window {q.get('window_id')!r}"]
    qtype = q.get("type")
    if qtype not in QUESTION_TYPES:
        return [f"unknown type {qtype!r}"]
    gold = q.get("gold_chunks") or []
    if not 1 <= len(gold) <= CONTEXT_SIZE or len(set(gold)) != len(gold):
        errors.append(f"gold_chunks must be 1-{CONTEXT_SIZE} distinct chunk ids, got {gold}")
    if any(c not in window["chunk_ids"] for c in gold):
        errors.append(f"gold chunks {gold} not all in window {window['window_id']}")
    question = q.get("question") or ""
    options = OPTION_LINE.findall(question)
    if (qtype == "multiple_choice") != bool(options) or (options and options != list("ABCD")):
        errors.append(f"options {options} do not fit type {qtype}")
    if PROVISION_IN_TEXT.search(question_stem(question)):
        errors.append("question names a provision (the word for article or clause, or a clause id)")
    if q.get("label") not in LABELS[qtype]:
        errors.append(f"label {q.get('label')!r} does not fit type {qtype}")
    if not (q.get("reference_answer") or "").strip():
        errors.append("empty reference_answer")
    gold_text = "\n".join(chunks[c]["text"] for c in gold if c in chunks)
    missing = [b for b in q.get("cited", []) if not mentions_clause(b, gold_text)]
    if missing:
        errors.append(f"cited {missing} not clauses in the gold chunks")
    if language_leak(question):
        errors.append("Turkish/English leakage in the question")
    return errors
