"""common/questions.py: the shared question checks, run on the real benchmark questions."""
from azqanun.common.questions import validate_question


def test_eval_questions_pass_the_shared_checks(data, eval_questions):
    for q in eval_questions:
        assert validate_question(q, data.windows, data.chunks) == [], q["qid"]


def test_validate_question_catches_problems(data, eval_questions):
    q = eval_questions[0]
    assert validate_question({**q, "cited": ["999.9"]}, data.windows, data.chunks)
    assert validate_question({**q, "type": "essay"}, data.windows, data.chunks)
    assert validate_question({**q, "gold_chunks": []}, data.windows, data.chunks)
    assert validate_question({**q, "question": "Maddə 19-a görə bu necədir?"}, data.windows, data.chunks)
