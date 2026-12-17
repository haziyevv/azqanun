"""evaluation/metrics.py: the scoring functions (also meant as GRPO rewards)."""
import json

from azqanun.evaluation.metrics import (citation_scores, key_fact_recall, label_correct, language_leak, parse_output,
                                  score_item)


def test_parse_output():
    obj, valid = parse_output('<think>x</think>```json\n{"answerable": true, "cited": ["19.1."], "answer": "Bəli"}\n```')
    assert valid and obj["cited"] == ["19.1"]
    assert parse_output('{"answerable": "yes", "cited": [], "answer": ""}')[1] is False
    assert parse_output("no json") == (None, False)


def test_citation_scores():
    assert citation_scores(["19.1"], ["19.1", "19.4"]) == (1.0, 0.5, 2 / 3)
    assert citation_scores([], []) == (1.0, 1.0, 1.0)
    assert citation_scores(["150.3"], ["150.3.1"])[2] == 0.0
    assert citation_scores(["150.3"], ["150.3.1"], lenient=True)[2] == 1.0


def test_key_fact_recall():
    assert key_fact_recall("Vergi 20 faiz dərəcəsi ilə ödənilir.", ["20 faiz"]) == 1.0
    assert key_fact_recall("Məbləğ 500.000 manatdır.", ["500 000 manat"]) == 1.0
    assert key_fact_recall("Vergi 2 faizdir.", ["20 faiz"]) == 0.0
    assert key_fact_recall("anything", []) is None


def test_label_correct():
    assert label_correct("Bəli, tutulmalıdır.", "Yes") is True
    assert label_correct("Xeyr.", "Yes") is False
    assert label_correct("Düzgün variant: B.", "B") is True
    assert label_correct("cavab", None) is None


def test_language_leak():
    assert language_leak("Bu gəlir vergiyə cəlb edilir.") is False
    assert language_leak("Bu gelir için vergi gerekir.") is True
    assert language_leak("The answer is yes and the tax applies here.") is True
    assert language_leak("Bu məbləğ İÇİN ödənilir.") is True        # Turkish word in capitals
    assert language_leak("IS") is True                              # English in capitals still caught


def test_score_item_oracle_and_refusal():
    item = {"gold": {"answerable": True, "cited": ["19.1"], "reference_answer": "Bəli.", "key_facts": [], "label": "Yes"},
            "context": [{"text": "Maddə 19. Başlıq\n19.1. Mətn burada."}]}
    s = score_item(item, json.dumps({"answerable": True, "cited": ["19.1"], "answer": "Bəli."}, ensure_ascii=False))
    assert s["json_valid"] and s["abstain_correct"] and s["cit_f1"] == 1.0 and s["label_correct"] and s["halluc_cites"] == 0
    s = score_item(item, json.dumps({"answerable": True, "cited": ["99.9"], "answer": "Bəli."}))
    assert s["halluc_cites"] == 1
