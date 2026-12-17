"""Optional step: rewrite questions the way an ordinary person would ask them (prompt prompts/gen_layperson.yaml).

Works on any question file in the common/questions.py format, e.g. the benchmark questions
(data/eval/questions.jsonl) or the generated training questions (data/train/qa.jsonl). Only the question
text changes; gold chunks, citations, label and reference answer stay, so each row must still pass
validate_question. The output goes next to the input (<name>_layperson.jsonl), never elsewhere, so
eval questions stay in data/eval and never enter training data.

Mechanical checks on a rewrite: JSON object with a question, different from the original, no options in it,
every number of the original kept, a yes/no question not
turned into "A, yoxsa B?", no provision named, no Turkish/English leakage.
"""
import re
from pathlib import Path

from azqanun.common.language import language_leak
from azqanun.common.questions import OPTION_LINE, question_stem, validate_question
from azqanun.common.clause_operations import PROVISION_IN_TEXT
from azqanun.syndata.prompts import template
from azqanun.syndata.runner import BadReply, Request, Runner, parse_json

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
ALTERNATIVE = re.compile(r"\byoxsa\b", re.I)          # "A, yoxsa B?" cannot be answered with Bəli/Xeyr


def output_path(input_path: Path, sample: bool = False) -> Path:
    return input_path.with_name(f"{input_path.stem}_layperson{'_sample' if sample else ''}.jsonl")


def options_of(question: str) -> list[str]:
    """The texts of the appended "A) ..." option lines."""
    return [line[3:] for line in question.splitlines() if OPTION_LINE.match(line)]


def check_rewrite(original_stem: str, rewrite, qtype: str = "open_ended") -> str | None:
    """Why a rewritten question stem is unusable, or None."""
    if not isinstance(rewrite, str) or len(rewrite.strip()) < 15:
        return "question missing or too short"
    text = rewrite.strip()
    if " ".join(text.split()) == " ".join(original_stem.split()):
        return "identical to the original"
    if OPTION_LINE.search(text):
        return "options repeated in the question"
    missing = set(NUMBER.findall(original_stem)) - set(NUMBER.findall(text))
    if missing:
        return f"numbers of the original missing: {sorted(missing)}"
    if qtype == "yes_no" and ALTERNATIVE.search(text) and not ALTERNATIVE.search(original_stem):
        return "yes/no question turned into a choice between alternatives (yoxsa)"
    if PROVISION_IN_TEXT.search(text):
        return "names a provision"
    if language_leak(text):
        return "Turkish/English leakage"
    return None


def make_check(q: dict, data):
    stem = question_stem(q["question"])
    tail = q["question"][len(stem):]          # "\nA) ...\nB) ..." for multiple choice, else ""

    def check(reply: str) -> dict:
        value = parse_json(reply)
        rewrite = value.get("question") if isinstance(value, dict) else None
        problem = check_rewrite(stem, rewrite, q["type"])
        if problem:
            raise BadReply(problem)
        row = {**q, "question": rewrite.strip() + tail, "original_question": q["question"], "style": "layperson"}
        errors = validate_question(row, data.windows, data.chunks)
        if errors:
            raise BadReply("; ".join(errors))
        return row
    return check


def run(data, runner: Runner, qs: list[dict]) -> list[dict]:
    tpl = template("gen_layperson")
    requests = []
    for q in qs:
        prompt = tpl.render(TYPE=q["type"], QUESTION=question_stem(q["question"]), OPTIONS=options_of(q["question"]))
        requests.append(Request(q["qid"], [{"role": "user", "content": prompt}], make_check(q, data)))
    results = runner.run(requests)
    return [results[q["qid"]] for q in qs if q["qid"] in results]
