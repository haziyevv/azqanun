"""common/questions.py: the shared question checks, run on the real benchmark questions."""
from azqanun.common.questions import duplicate_qids, validate_question


def test_eval_questions_pass_the_shared_checks(data, eval_questions):
    for q in eval_questions:
        assert validate_question(q, data.windows, data.chunks) == [], q["qid"]


def test_validate_question_catches_problems(data, eval_questions):
    q = eval_questions[0]
    assert validate_question({**q, "cited": ["999.9"]}, data.windows, data.chunks)
    assert validate_question({**q, "type": "essay"}, data.windows, data.chunks)
    assert validate_question({**q, "gold_chunks": []}, data.windows, data.chunks)
    assert validate_question({**q, "question": "Maddə 19-a görə bu necədir?"}, data.windows, data.chunks)


def test_citation_must_be_a_clause_in_gold_not_just_a_reference():
    text = ("Maddə 2. Vergi qanunvericiliyi\n2.1. Vergi qanunvericiliyi bu Məcəllədən ibarətdir.\n"
            "2.2. Bu hallarda 2.7 bəndinə uyğun olaraq hərəkət edilir.")
    chunks = {"c1": {"chunk_id": "c1", "text": text}}
    windows = {"w1": {"window_id": "w1", "chunk_ids": ["c1"]}}
    q = {"qid": "w1_q01", "window_id": "w1", "type": "open_ended", "question": "Vergi qanunvericiliyi nədən ibarətdir?",
         "gold_chunks": ["c1"], "cited": ["2.1"], "label": None, "reference_answer": "Bu Məcəllədən.\n\nəsas", "key_facts": []}
    assert validate_question(q, windows, chunks) == []
    errors = validate_question({**q, "cited": ["2.7"]}, windows, chunks)     # 2.7 is only referred to, not in the text
    assert errors == ["cited ['2.7'] not clauses in the gold chunks"]


def test_empty_question_text_and_duplicate_qids():
    chunks = {"c1": {"chunk_id": "c1", "text": "Maddə 2. Başlıq\n2.1. Mətn."}}
    windows = {"w1": {"window_id": "w1", "chunk_ids": ["c1"]}}
    q = {"qid": "w1_q01", "window_id": "w1", "type": "yes_no", "question": "  ", "gold_chunks": ["c1"],
         "cited": ["2.1"], "label": "Yes", "reference_answer": "Bəli.\n\nəsas", "key_facts": []}
    assert validate_question(q, windows, chunks) == ["empty question text"]
    mcq = {**q, "type": "multiple_choice", "label": "A", "question": "\nA) a\nB) b\nC) c\nD) d"}
    assert validate_question(mcq, windows, chunks) == ["empty question text"]   # options alone are not a question
    assert duplicate_qids([q, {**q, "qid": "w1_q02"}, q]) == ["w1_q01"]
