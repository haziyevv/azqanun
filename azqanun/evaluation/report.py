"""Headline metrics and the markdown summary of an eval run (used by eval/run.py and eval/compare.py).

Metric names are written in full, never abbreviated.
"""


# Headline metrics: (key, column label, split in details, metric there, invert, what it measures).
# All are oriented so that higher is better; "invert" turns an error rate into 1 - rate.
HEADLINE = [
    ("answer_correct", "Answer correct (judge)", "overall", "answer_correct", False,
     "answerable questions judged correct by the LLM judge (only with --judge-model)"),
    ("yes_no_accuracy", "Yes/No accuracy", "yes_no", "label_acc", False,
     "yes/no questions whose answer gives the right Bəli/Xeyr"),
    ("multiple_choice_accuracy", "Multiple-choice accuracy", "multiple_choice", "label_acc", False,
     "multiple-choice questions with the right letter"),
    ("key_fact_recall", "Key fact recall", "open_ended", "key_fact_recall", False,
     "share of required facts present in open-ended answers"),
    ("citation_f1", "Citation F1", "overall", "citation_f1", False,
     "cited clause ids vs gold, on answerable questions"),
    ("refuses_unanswerable", "Refuses unanswerable", "unanswerable", "abstention_acc", False,
     "unanswerable questions where the model said answerable=false"),
    ("answers_answerable", "Answers answerable", "overall", "false_refusal_rate", True,
     "answerable questions the model did not refuse"),
    ("no_fake_citations", "No fake citations", "overall", "halluc_citation_rate", True,
     "answers that cite only clause ids present in the context"),
    ("json_validity", "JSON validity", "overall", "json_validity", False,
     "outputs that follow the JSON format"),
    ("pure_azerbaijani", "Pure Azerbaijani", "overall", "lang_leak_rate", True,
     "answers without Turkish/English leakage"),
]


ANSWERABLE_ONLY = {"answer_correct", "citation_f1", "false_refusal_rate"}  # computed on answerable items only


def headline(details: dict) -> dict:
    """Pick the important numbers out of the per-split details; None if the split/metric is missing."""
    out = {}
    for key, _, split, metric, invert, _ in HEADLINE:
        v = details.get(split, {}).get(metric)
        if v is not None and invert:
            v = 1 - v
        if v is not None or key != "answer_correct":  # drop the judge row when no judge was run
            out[key] = None if v is None else round(v, 4)
    return out


def fmt(v):
    return "—" if v is None else f"{100 * v:.1f}"


def summary_md(name, metrics, notes=()):
    """notes: lines shown under the title (e.g. that a run is diagnostic, or how the context was retrieved)."""
    h, d = metrics["headline"], metrics["details"]
    lines = [f"## {name}", ""] + [x for note in notes for x in (note, "")]
    lines += [f"{d['overall']['n']} items. All scores are percentages; higher is better.", "",
             "| Metric | Score | n | What it measures |", "|---|---:|---:|---|"]
    n_answerable = d["overall"]["n"] - d.get("unanswerable", {}).get("n", 0)
    for key, label, split, metric, _, desc in HEADLINE:
        if key in h:
            n = n_answerable if metric in ANSWERABLE_ONLY else d.get(split, {}).get("n", "—")
            lines.append(f"| {label} | {fmt(h[key])} | {n} | {desc} |")
    lines += ["", "Full breakdown (citation P/R, lenient F1, per question type): `details` in metrics.json."]
    return "\n".join(lines)
