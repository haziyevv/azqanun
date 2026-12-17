"""Generate training data from the train windows. Spec: docs/gen_spec.md.

  questions  -> data/train/questions.jsonl   (LLM, prompt gen_questions)
  answers    -> data/train/qa.jsonl          (LLM, prompt gen_answer; benchmark question format)
  build      -> data/train/items.jsonl, sft.jsonl   (no LLM)
  all        all three
  layperson  optional: rewrite the questions of --input as an ordinary person would ask them
             (LLM, prompt gen_layperson) -> <input>_layperson.jsonl next to the input; works on eval questions too

Examples (OPENROUTER_API_KEY from the environment or the repo's .env):
  python -m azqanun.syndata all --model <provider/model> --limit 1        # trial on one window
  python -m azqanun.syndata all --model <provider/model>                  # every train window
  python -m azqanun.syndata all --model Qwen/Qwen3-32B --base-url http://127.0.0.1:8000/v1   # local vLLM
  python -m azqanun.syndata layperson --input data/eval/questions.jsonl --model <provider/model> --sample 3   # try it
  python -m azqanun.syndata layperson --input data/eval/questions.jsonl --model <provider/model>
"""
import argparse
import sys
from pathlib import Path

from azqanun.syndata import answers, build, layperson, questions
from azqanun.syndata.runner import Runner, Settings
from azqanun.common.io import load_dotenv, load_jsonl, write_jsonl


class Data:
    def __init__(self, clean: Path, window_filter: list[str] | None, limit: int | None):
        self.chunks = {c["chunk_id"]: c for c in load_jsonl(clean / "chunks.jsonl")}
        self.windows = {w["window_id"]: w for w in load_jsonl(clean / "windows.jsonl")}
        train = sorted(w for w, v in self.windows.items() if v["split"] == "train")
        if window_filter:
            refused = [w for w in window_filter if w not in train]
            if refused:
                sys.exit(f"not train windows (eval data never goes into training): {refused}")
            train = [w for w in train if w in window_filter]
        self.window_ids = train[:limit] if limit else train


def main(argv=None):
    load_dotenv()
    ap = argparse.ArgumentParser(prog="python -m azqanun.syndata", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["questions", "answers", "build", "all", "layperson"])
    ap.add_argument("--clean", default="data/clean")
    ap.add_argument("--out", default="data/train")
    ap.add_argument("--windows", help="comma-separated train window ids (default: all train windows)")
    ap.add_argument("--limit", type=int, help="only the first N train windows")
    ap.add_argument("--per-chunk", type=float, default=1.0, help="questions per chunk")
    ap.add_argument("--batch-size", type=int, default=6, help="chunks per question-writing call")
    ap.add_argument("--unanswerable", type=float, default=0.15, help="share of items made unanswerable")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--input", help="layperson step: question file to rewrite (output: <input>_layperson.jsonl beside it)")
    ap.add_argument("--sample", type=int, help="layperson step: only the first N questions, printed next to the "
                    "originals and written to <input>_layperson_sample.jsonl (the full output is left alone)")
    g = ap.add_argument_group("model")
    g.add_argument("--model", help="model id at the endpoint (required for the LLM steps)")
    g.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    g.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    g.add_argument("--max-tokens", type=int, default=8192)
    g.add_argument("--concurrency", type=int, default=16)
    g.add_argument("--attempts", type=int, default=3, help="tries per request when a reply breaks the rules")
    g.add_argument("--timeout", type=float, default=600,
                   help="seconds to wait for one reply before giving up on that request (it is logged and can be rerun)")
    args = ap.parse_args(argv)

    if args.step == "layperson":
        if not (args.model and args.input):
            ap.error("the layperson step needs --model and --input")
        run_layperson(args)
        return

    out = Path(args.out)
    data = Data(Path(args.clean), args.windows.split(",") if args.windows else None, args.limit)
    steps = ["questions", "answers", "build"] if args.step == "all" else [args.step]
    if any(s != "build" for s in steps) and not args.model:
        ap.error("--model is required for the questions and answers steps")
    print(f"{len(data.window_ids)} train windows, {sum(len(data.windows[w]['chunk_ids']) for w in data.window_ids)} chunks")

    def runner(step: str, temperature: float) -> Runner:
        return Runner(Settings(args.model, args.base_url, args.api_key_env, temperature, args.max_tokens,
                               args.concurrency, args.attempts, args.timeout), out / "cache", step)

    selected = set(data.window_ids)
    for step in steps:
        if step == "questions":
            rows = questions.run(data, runner("questions", 0.8), args.per_chunk, args.batch_size)
            write_jsonl(out / "questions.jsonl", rows)
            print(f"[questions] {len(rows)} -> {out / 'questions.jsonl'}")
        elif step == "answers":
            qs = [q for q in load_jsonl(out / "questions.jsonl") if q["window_id"] in selected]
            rows = answers.run(data, runner("answers", 0.2), qs)
            write_jsonl(out / "qa.jsonl", rows)
            print(f"[answers] {len(rows)} -> {out / 'qa.jsonl'}")
        else:
            qa = [q for q in load_jsonl(out / "qa.jsonl") if q["window_id"] in selected]
            items, sft = build.run(data, qa, args.seed, args.unanswerable)
            write_jsonl(out / "items.jsonl", items)
            write_jsonl(out / "sft.jsonl", sft)
            print(f"[build] -> {out / 'items.jsonl'}, {out / 'sft.jsonl'}")


def run_layperson(args):
    src = Path(args.input)
    data = Data(Path(args.clean), None, None)          # all windows, for validate_question; nothing is generated from them
    qs = load_jsonl(src)[:args.sample] if args.sample else load_jsonl(src)
    settings = Settings(args.model, args.base_url, args.api_key_env, 0.7, args.max_tokens, args.concurrency,
                        args.attempts, args.timeout)
    # same cache for sample and full runs: the replies of a sample are reused by the full run
    rows = layperson.run(data, Runner(settings, src.parent / "cache", f"layperson_{src.stem}"), qs)
    dst = layperson.output_path(src, sample=bool(args.sample))
    write_jsonl(dst, rows)
    if args.sample:
        for r in rows:
            print(f"\n--- {r['qid']} ({r['type']})\n  before: {r['original_question']}\n  after:  {r['question']}")
    print(f"[layperson] {len(rows)}/{len(qs)} rewritten -> {dst}")


if __name__ == "__main__":
    main()
