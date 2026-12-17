"""Parsing and scoring for AzLegal-Bench. Pure functions, no I/O, so they can be reused as GRPO rewards."""
import json
import re

from azqanun.common.language import language_leak
from azqanun.common.llm_client import strip_thinking

REQUIRED_KEYS = {"answerable": bool, "cited": list, "answer": str}

CLAUSE_ID_RE = r"\d+(?:-\d+)?(?:\.\d+(?:-\d+)?)*"


def parse_output(text: str):
    """Return (parsed_dict | None, valid_schema: bool)."""
    text = strip_thinking(text)
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    candidates = [text]
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        valid = all(isinstance(obj.get(k), t) for k, t in REQUIRED_KEYS.items())
        if valid:
            obj["cited"] = [str(c).strip().rstrip(".") for c in obj["cited"]]
        return obj, valid
    return None, False


def _ancestors(clause_id: str):
    parts = clause_id.split(".")
    return {".".join(parts[:i]) for i in range(1, len(parts) + 1)}


def citation_scores(pred: list[str], gold: list[str], lenient: bool = False):
    """Exact-match P/R/F1 over clause ids. Lenient: a parent/child of a gold id also counts (150.3 ~ 150.3.1)."""
    pred, gold = set(pred), set(gold)
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    if lenient:
        match = lambda p, g: p == g or p in _ancestors(g) or g in _ancestors(p)
        tp_p = sum(any(match(p, g) for g in gold) for p in pred)
        tp_g = sum(any(match(p, g) for p in pred) for g in gold)
    else:
        tp_p = tp_g = len(pred & gold)
    prec = tp_p / len(pred) if pred else 0.0
    rec = tp_g / len(gold) if gold else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def hallucinated_citations(pred: list[str], context: list[dict]) -> int:
    """Count cited ids that do not appear anywhere in the given context."""
    text = "\n".join(c["text"] for c in context)
    present = set(re.findall(rf"(?<![\d.])({CLAUSE_ID_RE})", text))
    return sum(p not in present for p in pred)


def _norm(s: str) -> str:
    s = s.lower().replace(" ", " ")
    s = re.sub(r"(?<=\d)[.\s](?=\d{3}\b)", "", s)  # 500.000 / 500 000 -> 500000
    return re.sub(r"\s+", " ", s)


def key_fact_recall(answer: str, facts: list[str]):
    if not facts:
        return None
    a = _norm(answer)
    hit = 0
    for f in facts:
        nf = _norm(f)
        if re.fullmatch(r"[\d.,/%]+", nf):
            hit += re.search(rf"(?<![\d.,]){re.escape(nf)}(?![\d])", a) is not None
        else:
            hit += nf in a
    return hit / len(facts)


YN_RE = re.compile(r"\b(bəli|xeyr|yox)\b", re.I)
MCQ_RE = re.compile(r"(?<![^\W\d_])([ABCD])(?![^\W\d_])")


def label_correct(answer: str, label):
    """yes_no: first Bəli/Xeyr/Yox in the answer; multiple_choice: first standalone A-D letter. None if no label."""
    if not label:
        return None
    if label in ("Yes", "No"):
        m = YN_RE.search(answer or "")
        return bool(m) and ("Yes" if m.group(1).lower() == "bəli" else "No") == label
    m = MCQ_RE.search(answer or "")
    return bool(m) and m.group(1) == label


def score_item(item: dict, raw_output: str) -> dict:
    gold = item["gold"]
    parsed, valid = parse_output(raw_output)
    s = {"json_valid": valid}
    if not valid:
        s.update(pred_answerable=None, abstain_correct=False, cit_p=0.0, cit_r=0.0, cit_f1=0.0,
                 cit_f1_lenient=0.0, halluc_cites=0, key_fact_recall=0.0 if gold["key_facts"] else None,
                 label_correct=False if gold.get("label") else None, lang_leak=None)
        return s
    pa = parsed["answerable"]
    s["pred_answerable"] = pa
    s["abstain_correct"] = pa == gold["answerable"]
    p, r, f1 = citation_scores(parsed["cited"], gold["cited"])
    s.update(cit_p=p, cit_r=r, cit_f1=f1, cit_f1_lenient=citation_scores(parsed["cited"], gold["cited"], True)[2])
    s["halluc_cites"] = hallucinated_citations(parsed["cited"], item["context"])
    s["key_fact_recall"] = key_fact_recall(parsed["answer"], gold["key_facts"]) if gold["answerable"] else None
    s["label_correct"] = label_correct(parsed["answer"], gold.get("label")) if gold["answerable"] else None
    s["lang_leak"] = language_leak(parsed["answer"])
    return s


def aggregate(rows: list[dict]) -> dict:
    """rows: [{"type":..., "gold_answerable":..., "score": {...}, "judge": "correct|partial|wrong"|None}]"""
    n = len(rows)
    if not n:
        return {}
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    sc = [r["score"] for r in rows]
    ans = [r for r in rows if r["gold_answerable"]]
    unans = [r for r in rows if not r["gold_answerable"]]
    out = {
        "n": n,
        "json_validity": mean([s["json_valid"] for s in sc]),
        "abstention_acc": mean([s["abstain_correct"] for s in sc]),
        "false_refusal_rate": mean([r["score"]["pred_answerable"] is False for r in ans]),
        "hallucinated_answer_rate": mean([r["score"]["pred_answerable"] is True for r in unans]),
        "citation_p": mean([r["score"]["cit_p"] for r in ans]),
        "citation_r": mean([r["score"]["cit_r"] for r in ans]),
        "citation_f1": mean([r["score"]["cit_f1"] for r in ans]),
        "citation_f1_lenient": mean([r["score"]["cit_f1_lenient"] for r in ans]),
        "halluc_citation_rate": mean([s["halluc_cites"] > 0 for s in sc]),
        "key_fact_recall": mean([s["key_fact_recall"] for s in sc if s["key_fact_recall"] is not None]),
        "label_acc": mean([s["label_correct"] for s in sc if s.get("label_correct") is not None]),
        "lang_leak_rate": mean([s["lang_leak"] for s in sc if s["lang_leak"] is not None]),
    }
    judged = [r["judge"] for r in ans if r.get("judge")]
    if judged:
        out["answer_correct"] = mean([j == "correct" for j in judged])
        out["answer_correct_or_partial"] = mean([j in ("correct", "partial") for j in judged])
    return out
