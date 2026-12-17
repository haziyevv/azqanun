"""syndata/: synthetic training-data generation, without any API: model replies are canned."""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from azqanun.common.questions import question_stem, validate_question
from azqanun.syndata import __main__ as cli
from azqanun.syndata import answers, build, layperson, questions, runner
from azqanun.common.io import load_jsonl, write_jsonl
from azqanun.common.task_prompt import CONTEXT_SIZE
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



# ---- layperson-style rewriting ------------------------------------------------------------------
STEM = "Şirkət 2024-cü ildə 80 gün ərzində 15 000 manat gəlir əldə edibsə, daimi nümayəndəlik yaranırmı?"


@pytest.mark.parametrize("rewrite, problem", [
    ("Bizim şirkət 2024-cü ildə 80 gün işləyib, 15 000 manat qazanıb. Bu, daimi nümayəndəlik sayılırmı?", None),
    (STEM, "identical"),
    ("Bizim şirkət 80 gün işləyib, 15 000 manat qazanıb. Nümayəndəlik sayılırmı?", "numbers"),
    ("Bizim şirkət 2024-cü ildə 80 gün işləyib, 15 000 manat qazanıb. 19.1 bəndinə görə necədir?", "provision"),
    ("Bizim şirkət 2024-cü ildə 80 gün işləyib, 15 000 manat qazanıb, nümayəndəlik yok mu?", "leakage"),
    ("Bizim şirkət 2024-cü ildə 80 gün işləyib, 15 000 manat qazanıb?\nA) bəli", "options"),
    ("qısa", "too short"),
])
def test_check_rewrite(rewrite, problem):
    result = layperson.check_rewrite(STEM, rewrite)
    assert (result is None) if problem is None else (problem in result)


class LaypersonClient:
    """Rewrites every question as 'Mən soruşmaq istəyirəm: <original stem>'."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, model, messages, temperature, max_tokens):
        stem = messages[0]["content"].split("Question:\n", 1)[1].split("\n", 1)[0].strip()
        msg = SimpleNamespace(content=json.dumps({"question": f"Mən soruşmaq istəyirəm: {stem}"}, ensure_ascii=False))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])


def test_layperson_step_end_to_end(tmp_path, monkeypatch, data, eval_questions):
    one_line = [q for q in eval_questions if "\n" not in question_stem(q["question"])]
    qs = [next(q for q in one_line if q["type"] == t) for t in ("open_ended", "yes_no", "multiple_choice")]
    src = tmp_path / "questions.jsonl"
    write_jsonl(src, qs)
    monkeypatch.setattr(runner, "async_client", lambda *a, **k: LaypersonClient())
    cli.main(["layperson", "--input", str(src), "--model", "fake", "--base-url", "http://127.0.0.1:1/v1",
              "--clean", str(CLEAN)])
    rows = load_jsonl(tmp_path / "questions_layperson.jsonl")
    assert [r["qid"] for r in rows] == [q["qid"] for q in qs]
    for q, r in zip(qs, rows):
        assert r["question"].startswith("Mən soruşmaq istəyirəm: ") and r["original_question"] == q["question"]
        assert r["question"][len(question_stem(r["question"])):] == q["question"][len(question_stem(q["question"])):]
        assert {k: r[k] for k in q if k != "question"} == {k: q[k] for k in q if k != "question"}
        assert validate_question(r, data.windows, data.chunks) == []


def test_layperson_sample_leaves_full_output_alone(tmp_path, monkeypatch, data, eval_questions):
    src = tmp_path / "questions.jsonl"
    write_jsonl(src, [q for q in eval_questions if "\n" not in question_stem(q["question"])][:5])
    monkeypatch.setattr(runner, "async_client", lambda *a, **k: LaypersonClient())
    args = ["layperson", "--input", str(src), "--model", "fake", "--base-url", "http://127.0.0.1:1/v1", "--clean", str(CLEAN)]
    cli.main(args + ["--sample", "2"])
    assert len(load_jsonl(tmp_path / "questions_layperson_sample.jsonl")) == 2
    assert not (tmp_path / "questions_layperson.jsonl").exists()
    cli.main(args)
    assert len(load_jsonl(tmp_path / "questions_layperson.jsonl")) == 5


def test_check_rewrite_yes_no_alternatives():
    rewrite = "Bizim şirkət 2024-cü ildə 80 gün işləyib, 15 000 manat qazanıb. Vergi ödəyəcəyik, yoxsa yox?"
    assert "yoxsa" in layperson.check_rewrite(STEM, rewrite, "yes_no")
    assert layperson.check_rewrite(STEM, rewrite, "open_ended") is None


def test_runner_logs_every_dropped_request(tmp_path, monkeypatch):
    class CutOff:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        async def create(self, model, messages, temperature, max_tokens):
            msg = SimpleNamespace(content='{"question": "yarımçıq')
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="length")])

    monkeypatch.setattr(runner, "async_client", lambda *a, **k: CutOff())
    settings = runner.Settings("fake", "http://127.0.0.1:1/v1", "NONE", 0.0)
    r = runner.Runner(settings, tmp_path, "step")
    requests = [runner.Request(n, [{"role": "user", "content": n}], lambda reply: reply) for n in ("a", "b")]
    with pytest.raises(SystemExit):                     # every request failed
        r.run(requests)
    logged = load_jsonl(tmp_path / "step.rejected.jsonl")
    assert [x["name"] for x in logged] == ["a", "b"] and all("cut off" in x["reason"] for x in logged)


def test_runner_gives_up_after_timeout(tmp_path, monkeypatch):
    class Slow:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        async def create(self, model, messages, temperature, max_tokens):
            if messages[0]["content"] == "slow":
                await asyncio.sleep(30)
            msg = SimpleNamespace(content="ok")
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    monkeypatch.setattr(runner, "async_client", lambda *a, **k: Slow())
    settings = runner.Settings("fake", "http://127.0.0.1:1/v1", "NONE", 0.0, timeout=0.2)
    r = runner.Runner(settings, tmp_path, "step")
    started = time.time()
    done = r.run([runner.Request(n, [{"role": "user", "content": n}], lambda reply: reply) for n in ("slow", "fast")])
    assert done == {"fast": "ok"} and time.time() - started < 5
    assert "no reply within 0.2s" in load_jsonl(tmp_path / "step.rejected.jsonl")[0]["reason"]
