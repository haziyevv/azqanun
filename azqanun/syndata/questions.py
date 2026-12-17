"""Step 1: write questions for the train windows (prompt prompts/gen_questions.yaml).

Each window is sent in batches of at most `batch_size` chunks; a reply is a JSON array of questions.
Questions that break a rule are dropped one by one; a reply with no usable question is asked again.
Output rows: qid, window_id, type, question (options appended as "A) ..."), gold_chunks.
"""
from azqanun.common.language import language_leak
from azqanun.syndata.runner import BadReply, Request, Runner, clean_id, parse_json
from azqanun.common.clause_operations import PROVISION_IN_TEXT
from azqanun.common.task_prompt import CONTEXT_SIZE
from azqanun.syndata.prompts import template, with_header

TYPES = ("open_ended", "yes_no", "multiple_choice")
MAX_SOURCES = 3


def batches(n: int, size: int) -> list[range]:
    """Split positions 0..n-1 into the fewest consecutive batches of at most `size`, sizes as equal as possible."""
    k = -(-n // size)
    base, extra = divmod(n, k)
    out, start = [], 0
    for i in range(k):
        end = start + base + (i < extra)
        out.append(range(start, end))
        start = end
    return out


def with_options(question: str, options: list[str] | None) -> str:
    if not options:
        return question
    return question + "\n" + "\n".join(f"{label}) {text}" for label, text in zip("ABCD", options))


def check_question(q, n_chunks: int) -> str | None:
    """Why a generated question is unusable, or None."""
    if not isinstance(q, dict):
        return "not an object"
    qtype, text, options, sources = q.get("type"), q.get("question"), q.get("options"), q.get("sources")
    if qtype not in TYPES:
        return f"type {qtype!r}"
    if not isinstance(text, str) or len(text.strip()) < 15:
        return "question missing or too short"
    if qtype == "multiple_choice":
        if not (isinstance(options, list) and len(options) == 4
                and all(isinstance(o, str) and o.strip() for o in options) and len(set(options)) == 4):
            return "multiple choice needs four distinct options"
    elif options:
        return f"{qtype} question has options"
    if not (isinstance(sources, list) and 1 <= len(sources) <= min(MAX_SOURCES, CONTEXT_SIZE)
            and all(isinstance(s, int) and 1 <= s <= n_chunks for s in sources) and len(set(sources)) == len(sources)):
        return f"sources {sources!r}"
    if PROVISION_IN_TEXT.search(text):
        return "names a provision"
    if language_leak(with_options(text, options)):
        return "Turkish/English leakage"
    return None


def make_check(window_id: str, chunk_ids: list[str]):
    def check(reply: str) -> list[dict]:
        data = parse_json(reply)
        if not isinstance(data, list):
            raise BadReply("reply is not a JSON array")
        rows = []
        for q in data:
            if check_question(q, len(chunk_ids)) is None:
                question = with_options(q["question"].strip(), [o.strip() for o in q["options"] or []])
                rows.append({"qid": f"{window_id}_{clean_id(question)}", "window_id": window_id, "type": q["type"],
                             "question": question, "gold_chunks": [chunk_ids[s - 1] for s in sorted(q["sources"])]})
        if not rows:
            raise BadReply("no usable question in the reply")
        return rows
    return check


def run(data, runner: Runner, per_chunk: float, batch_size: int) -> list[dict]:
    tpl = template("gen_questions")
    requests = []
    for wid in data.window_ids:
        ids = data.windows[wid]["chunk_ids"]
        for b, positions in enumerate(batches(len(ids), batch_size), 1):
            part = [ids[i] for i in positions]
            prompt = tpl.render(N_QUESTIONS=max(1, round(len(part) * per_chunk)),
                                CHUNKS=[with_header(data.chunks[c]) for c in part])
            requests.append(Request(f"{wid}_b{b}", [{"role": "user", "content": prompt}], make_check(wid, part)))
    results = runner.run(requests)
    rows, seen = [], set()
    for req in requests:  # request order keeps the output stable
        for row in results.get(req.name, []):
            if row["qid"] not in seen:
                seen.add(row["qid"])
                rows.append(row)
    return rows
