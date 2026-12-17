# Training-data generation: specification

What `azqanun.syndata` must do, written from this project's requirements (`eval_spec.md`, the train/eval
split in `data/clean/`). The code follows this document.

## Goal
Question–answer pairs about the Tax Code for supervised fine-tuning (later also GRPO), in **exactly
the format of the benchmark**, so that training and evaluation see the same task:
- question rows in the format of `common/questions.py` (the same as `data/eval/questions.jsonl`);
- items built with `common.context_builder.make_items`: 5 context chunks, gold + same-window distractors, about
  15% unanswerable;
- SFT conversations using the evaluation system prompt and user message (`azqanun.common.task_prompt`), with the
  model output contract `{"answerable", "cited", "answer"}` as the target.

## Hard rules
1. **Train windows only.** A window whose `split` is `eval` is refused when it is selected, and the
   build aborts if any training context contains an eval chunk.
2. **Grounded.** Every question must be answerable from its source chunks alone. The answer step
   sees only those chunks; if it finds them insufficient, the question is dropped.
3. **Citations are real.** Every cited clause must be contained in the question's gold chunks: its id
   starts a line there, or a continuation marker names it (`clause_operations.contains_clause`). At least one citation per answer.
4. **No give-aways.** Question text names no article, clause or provision number
   (`clause_operations.PROVISION_IN_TEXT`), so the model has to find the provision itself.
5. **Pure Azerbaijani.** Questions, reasoning and answers pass `common.language.language_leak`.
6. **Formats.** Question types `yes_no`, `multiple_choice` (exactly four options A–D, one correct) and
   `open_ended`, aiming at roughly the benchmark mix (about 55% open-ended, 25% yes/no, 20% multiple
   choice). Answers: yes/no → `Bəli`/`Xeyr`; multiple choice → one letter; open-ended → a short
   conclusion that states the exact figures (amounts, rates, deadlines), which become key facts
   (`syndata/answers.py` `FACT_RE`). Reference answer = conclusion, blank line, reasoning, as in the benchmark.

## Steps
| Step | LLM | Input → output |
|---|---|---|
| questions | yes | each train window, in batches of at most 6 chunks → `data/train/questions.jsonl` (about one question per chunk) |
| answers | yes | each question with its gold chunks → `data/train/qa.jsonl` (complete question rows) |
| build | no | `qa.jsonl` → `data/train/items.jsonl`, `data/train/sft.jsonl` |
| layperson (optional) | yes | any question file → `<name>_layperson.jsonl` beside it: the question text rewritten as an ordinary person would ask it (everyday words, first person, no provision names); every number, the gold chunks, citations, label and reference answer kept. On `data/eval/questions.jsonl` it makes a harder, realistic eval set (output stays in `data/eval`, never in training data) |

Both LLM steps ask for **JSON only**: questions as a JSON array, an answer as one JSON object that
lists its own citations.

## Operation
- Any OpenAI-compatible endpoint; OpenRouter by default, key from `OPENROUTER_API_KEY` (environment
  or the repo's `.env`).
- Concurrent requests with a limit; network errors retried with backoff.
- A reply that breaks the rules is asked for again a few times, then dropped and written to
  `data/train/cache/<step>.rejected.jsonl` with the reason.
- Every accepted reply is cached (`data/train/cache/<step>.jsonl`, keyed by a hash of model and
  messages), so an interrupted run resumes and re-running costs nothing.
- `--windows` / `--limit` restrict the run for trials; ids are stable (`<window>_<hash of question>`).
