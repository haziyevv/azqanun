"""syndata/: synthetic training-data generation, without any API: model replies are canned."""
import json
from types import SimpleNamespace

import pytest

from azqanun.common.questions import validate_question
from azqanun.syndata import __main__ as cli
from azqanun.syndata import answers, build, questions, runner
from azqanun.common.io import load_jsonl
from azqanun.common.tax_code import CONTEXT_SIZE
from conftest import CLEAN



def first_clause(chunk):
    return chunk["clause_ids"][0]






def test_parse_json_tolerates_wrapping():
    assert runner.parse_json('Here:\n```json\n[{"a": 1}]\n```') == [{"a": 1}]
    with pytest.raises(runner.BadReply):
        runner.parse_json("no json here")


def test_batches():
    assert [len(b) for b in questions.batches(26, 6)] == [6, 5, 5, 5, 5]
    assert [len(b) for b in questions.batches(6, 6)] == [6]


# ---- question checks --------------------------------------------------------------------------
GOOD_Q = {"type": "yes_no", "question": "Şirkət bu halda ödəmə mənbəyində vergini tutmalıdırmı?", "options": None,
          "sources": [1]}


@pytest.mark.parametrize("change, problem", [
    ({}, None),
    ({"type": "essay"}, "type"),
    ({"question": "Maddə 19-a görə bu necədir, izah edin?"}, "provision"),
    ({"question": "Şirkət 19.1-ci tələbə görə vergini tutmalıdırmı?"}, "provision"),
    ({"question": "Şirkət için vergi ödəmesi gerekir mi bu halda?"}, "leakage"),
    ({"sources": [7]}, "sources"),
    ({"sources": [1, 2, 3, 4]}, "sources"),
    ({"type": "multiple_choice", "options": ["a", "b", "c"]}, "four"),
    ({"options": ["a", "b", "c", "d"]}, "options"),
])
def test_check_question(change, problem):
    result = questions.check_question({**GOOD_Q, **change}, n_chunks=6)
    assert (result is None) if problem is None else (problem in result)


def test_question_reply_keeps_good_drops_bad(data):
    ids = data.windows["w001"]["chunk_ids"][:3]
    check = questions.make_check("w001", ids)
    reply = json.dumps([GOOD_Q, {**GOOD_Q, "sources": [9]}], ensure_ascii=False)
    rows = check(reply)
    assert len(rows) == 1 and rows[0]["gold_chunks"] == [ids[0]] and rows[0]["qid"].startswith("w001_")
    with pytest.raises(runner.BadReply):
        check(json.dumps([{**GOOD_Q, "sources": [9]}]))


# ---- answer checks ----------------------------------------------------------------------------
def answer_check(data, qtype="yes_no"):
    chunk = data.chunks[data.windows["w001"]["chunk_ids"][0]]
    q = {"qid": "w001_test", "window_id": "w001", "type": qtype, "question": "Sual mətni burada yazılıb?",
         "gold_chunks": [chunk["chunk_id"]]}
    return answers.make_check(q, chunk["text"]), first_clause(chunk)


def test_answer_yes_no(data):
    check, bend = answer_check(data)
    row = check(json.dumps({"answerable": True, "reasoning": f"{bend}-ci bəndə əsasən belədir.", "cited": [bend],
                            "answer": "Bəli."}, ensure_ascii=False))
    assert row["label"] == "Yes" and row["reference_answer"].startswith("Bəli.\n\n") and row["cited"] == [bend]


def test_answer_rejections(data):
    check, bend = answer_check(data)
    base = {"answerable": True, "reasoning": "Əsaslandırma mətni.", "cited": [bend], "answer": "Xeyr"}
    for change in ({"cited": ["999.9"]}, {"cited": []}, {"answer": "Bəlkə"}, {"reasoning": ""},
                   {"reasoning": "Bu madde için geçerlidir."}):
        with pytest.raises(runner.BadReply):
            check(json.dumps({**base, **change}, ensure_ascii=False))
    assert check(json.dumps({"answerable": False})) is None


def test_answer_open_ended_key_facts(data):
    check, bend = answer_check(data, "open_ended")
    row = check(json.dumps({"answerable": True, "reasoning": f"{bend} bəndinə görə.", "cited": [bend],
                            "answer": "Vergi 20 faiz dərəcəsi ilə, 30 gün ərzində ödənilir."}, ensure_ascii=False))
    assert row["key_facts"] == ["20 faiz", "30 gün"] and row["label"] is None


# ---- whole pipeline with a fake model ---------------------------------------------------------
class FakeClient:
    """Answers question prompts with one yes/no question per batch, answer prompts with 'Bəli'."""

    def __init__(self, data):
        self.data = data
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, model, messages, temperature, max_tokens):
        prompt = messages[0]["content"]
        if "Write " in prompt and "questions about them" in prompt:
            reply = [GOOD_Q | {"question": f"Vergi ödəyicisi bu vəziyyətdə nə etməlidir, nömrə {hash(prompt) % 997}?",
                               "sources": [1]}]
        else:
            bend = next(c["clause_ids"][0] for c in self.data.chunks.values() if c["text"] in prompt)
            reply = {"answerable": True, "reasoning": f"{bend} bəndinə əsasən belədir.", "cited": [bend], "answer": "Bəli"}
        msg = SimpleNamespace(content=json.dumps(reply, ensure_ascii=False))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])


def test_pipeline_end_to_end(tmp_path, monkeypatch, data):
    monkeypatch.setattr(runner, "async_client", lambda *a, **k: FakeClient(data))
    cli.main(["all", "--model", "fake", "--base-url", "http://127.0.0.1:1/v1", "--windows", "w001",
              "--out", str(tmp_path), "--clean", str(CLEAN)])
    qa = load_jsonl(tmp_path / "qa.jsonl")
    items = load_jsonl(tmp_path / "items.jsonl")
    sft = load_jsonl(tmp_path / "sft.jsonl")
    n_batches = len(questions.batches(len(data.windows["w001"]["chunk_ids"]), 6))
    assert len(qa) == len(items) == len(sft) == n_batches
    assert all(validate_question(q, data.windows, data.chunks) == [] for q in qa)
    assert all(len(it["context"]) == CONTEXT_SIZE for it in items)
    assert all(data.chunks[c["chunk_id"]]["split"] == "train" for it in items for c in it["context"])
    assert json.loads(sft[0]["messages"][-1]["content"]).keys() == {"answerable", "cited", "answer"}

    # second run: everything comes from the cache, no client needed
    monkeypatch.setattr(runner, "async_client", lambda *a, **k: pytest.fail("API called despite cache"))
    cli.main(["all", "--model", "fake", "--base-url", "http://127.0.0.1:1/v1", "--windows", "w001",
              "--out", str(tmp_path), "--clean", str(CLEAN)])
    assert load_jsonl(tmp_path / "items.jsonl") == items


def test_eval_windows_refused(data):
    with pytest.raises(SystemExit):
        cli.Data(CLEAN, ["w003"], None)


def test_build_refuses_eval_questions(data, eval_questions):
    q = eval_questions[0]
    with pytest.raises(SystemExit, match="non-train windows"):
        build.run(cli.Data(CLEAN, None, None), [q], seed=7, unanswerable=0.0)

