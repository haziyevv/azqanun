"""Step 2: answer each question from its gold chunks only (prompt prompts/gen_answer.yaml).

The reply is one JSON object {answerable, reasoning, cited, answer}. A question the answerer finds
unanswerable is dropped. Accepted answers become complete question rows (common/questions.py format),
the same as the benchmark questions.
"""
import re

from azqanun.common.questions import validate_question
from azqanun.common.language import language_leak
from azqanun.syndata.runner import BadReply, Request, Runner, parse_json
from azqanun.common.clause_operations import CLAUSE_ID, contains_clause
from azqanun.common.task_prompt import YES_NO_AZ

# Amounts, rates and deadlines in a conclusion: the key facts of an open-ended answer. The unit may carry
# a suffix ("50 faizdən", "40.000 manatın", "5 illik"); the fact is kept without it ("50 faiz").
FACT_RE = re.compile(r"\d+(?:[.,]\d+)*\s*(?:manat|faiz|iş günü|gün|ay|il|misli|avro)")
from azqanun.syndata.prompts import template, with_header

YES_NO_LABEL = {"bəli": "Yes", "xeyr": "No"}
CLAUSE_ID_RE = re.compile(rf"{CLAUSE_ID}")


def make_check(question: dict, gold_text: str):
    qtype = question["type"]

    def check(reply: str) -> dict | None:
        a = parse_json(reply)
        if not isinstance(a, dict):
            raise BadReply("reply is not a JSON object")
        if a.get("answerable") is False:
            return None  # the passages do not answer it: drop the question
        reasoning, answer, cited = a.get("reasoning"), a.get("answer"), a.get("cited")
        if not (isinstance(reasoning, str) and reasoning.strip() and isinstance(answer, str) and answer.strip()):
            raise BadReply("reasoning or answer missing")
        if not (isinstance(cited, list) and cited and all(isinstance(c, str) for c in cited)):
            raise BadReply("cited must be a non-empty list of provision numbers")
        cited = list(dict.fromkeys(c.strip().rstrip(".") for c in cited))
        bad = [c for c in cited if not CLAUSE_ID_RE.fullmatch(c) or not contains_clause(c, gold_text)]
        if bad:
            raise BadReply(f"cited {bad} are not provision numbers in the passages")
        answer = answer.strip()
        label = None
        if qtype == "yes_no":
            label = YES_NO_LABEL.get(answer.strip(" .!\"'").lower())
            if label is None:
                raise BadReply(f"yes/no answer {answer!r}")
            conclusion = YES_NO_AZ[label] + "."
        elif qtype == "multiple_choice":
            label = answer.strip(" .)(\"'").upper()
            if label not in ("A", "B", "C", "D"):
                raise BadReply(f"multiple-choice answer {answer!r}")
            conclusion = f"Düzgün variant: {label}."
        else:
            conclusion = answer
        if language_leak(reasoning) or language_leak(conclusion):
            raise BadReply("Turkish/English leakage")
        return {**question, "cited": cited, "label": label,
                "reference_answer": f"{conclusion}\n\n{reasoning.strip()}",
                "key_facts": list(dict.fromkeys(FACT_RE.findall(conclusion))) if qtype == "open_ended" else []}
    return check


def run(data, runner: Runner, questions: list[dict]) -> list[dict]:
    tpl = template("gen_answer")
    requests = []
    for q in questions:
        gold = [data.chunks[c] for c in q["gold_chunks"]]
        passages = "\n\n".join(f"[Passage {i}]\n{with_header(c)}" for i, c in enumerate(gold, 1))
        prompt = tpl.render(PASSAGES=passages, QUESTION=q["question"], TYPE=q["type"])
        requests.append(Request(q["qid"], [{"role": "user", "content": prompt}],
                                make_check(q, "\n".join(c["text"] for c in gold))))
    results = runner.run(requests)
    rows, n_unanswerable, n_invalid = [], 0, 0
    for req in requests:
        if req.name not in results:
            continue
        row = results[req.name]
        if row is None:
            n_unanswerable += 1
        elif validate_question(row, data.windows, data.chunks):
            n_invalid += 1
        else:
            rows.append(row)
    print(f"[answers] {len(rows)} answered; dropped {n_unanswerable} the answerer found unanswerable, "
          f"{n_invalid} that failed the question checks")
    return rows
