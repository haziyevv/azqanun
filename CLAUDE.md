# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

AzQanun-Reasoner + AzLegal-Bench: grounded legal QA in Azerbaijani over the Tax Code (Vergi Məcəlləsi, consolidated text from e-qanun.az), planned to be trained with SFT → DPO → GRPO on a small open model. Data pipeline, benchmark and eval runner are done; the synthetic training-data generator (`azqanun.syndata`) is built but its data is not generated yet; training is todo. See the status table in `README.md`.

Prompts, data text and reference answers are in Azerbaijani; keep them in pure Azerbaijani (no Turkish/English leakage — this is itself a metric).

## Commands

Python package `azqanun/` at the repo root (no src/ layout; `pyproject.toml`, hatchling), venv in `.venv/` (WSL2). Install: `pip install -e ".[dev]"` (python-docx, openai, pyyaml, jinja2; dev: pytest, pyflakes). Tests: `python -m pytest` (no API needed); lint: `python -m pyflakes azqanun tests`. Run modules from the repo root with `python -m`; paths default to the ones shown.

```bash
# Corpus: .docx -> articles -> chunks + windows
python -m azqanun.corpus.parse_vergi data/raw/vergi_mecellesi.docx data/clean/vergi_articles.jsonl
python -m azqanun.corpus.chunk data/clean/vergi_articles.jsonl data/clean

# Benchmark (AzLegal-Bench)
python -m azqanun.common.check_questions data/eval/questions.jsonl     # validate a question file (eval or train)
python -m azqanun.evaluation.benchmark.build data/clean data/eval      # -> data/eval/azlegal_bench.jsonl
python -m azqanun.evaluation.benchmark.review                          # -> outputs/review/review.html

# Evaluation — pipeline check without a model (oracle must score 100 everywhere)
python -m azqanun.evaluation.run --mock oracle
python -m azqanun.evaluation.run --mock always_abstain
# Real model on an OpenAI-compatible endpoint (vLLM default http://127.0.0.1:8000/v1); --limit 20 for a smoke test
python -m azqanun.evaluation.run --model Qwen/Qwen3-4B --no-think
python -m azqanun.evaluation.compare outputs/eval/*/metrics.json > outputs/eval/comparison.md

# Synthetic training data (train windows only; resumable, replies cached in data/train/cache/; spec docs/gen_spec.md)
python -m azqanun.syndata all --model <provider/model> --limit 1   # OpenRouter, OPENROUTER_API_KEY from env or .env
python -m azqanun.syndata all --model <provider/model>             # questions -> answers -> build
python -m azqanun.common.check_questions data/train/qa.jsonl
```

Full eval instructions (vLLM serving, Ollama, LLM judge flags) are in `docs/run_eval.md`; item schema and metrics in `docs/eval_spec.md`.

## Architecture

**Packages** (`evaluation` and `syndata` never import each other; both build only on `common`):
- `common/` — shared by everything: `io.py` (jsonl/.env helpers, `REPO_ROOT`), `llm.py` (`strip_thinking`, OpenAI-compatible async client with the WSL localhost proxy workaround), `tax_code.py` (all Tax Code knowledge: `CLAUSE_ID`, `contains_clause` = the clause itself is in the text, used for citations; `mentions_clause` = the id appears anywhere, used to keep unanswerable contexts clean; `NO_ANSWER`, `CONTEXT_SIZE`, `FACT_RE`, `PROVISION_IN_TEXT`; the place to generalise for other laws), `task_prompt.py` (system prompt + user message the answering model sees, in evaluation and in SFT data alike), `questions.py` (question format + `validate_question`), `check_questions.py` (CLI over it), `items.py` (`make_items`: question → 5-chunk item), `language.py` (Turkish/English leakage check).
- `corpus/` — `parse_vergi.py`, `chunk.py`.
- `evaluation/` — `benchmark/` (build, review page) builds AzLegal-Bench; `run.py` scores a model on it, `metrics.py` (pure functions, reusable as GRPO rewards), `report.py` (headline metrics, full names), `compare.py`, `judge_prompt.py`.
- `syndata/` — synthetic training data: `runner.py`, `questions.py`, `answers.py`, `build.py`, `__main__.py` (CLI), `prompts/` (`gen_questions.yaml`, `gen_answer.yaml`).
- Tests in `tests/`, one file per module area.

**Terminology and language rules:** the Code's units are part (hissə) > chapter (fəsil) > article (maddə) > clause (bənd, e.g. `19.1`) > subclause (yarımbənd, e.g. `150.1.4`). In code, identifiers, data keys, comments and docstrings are English only; Azerbaijani appears only in string values (prompts, patterns matching the legal text, data). Data file names (`vergi_mecellesi.docx`, `vergi_articles.jsonl`) stay as they are.

**Folder rule:** `data/` holds kept, versioned datasets only; anything regenerable (eval runs, the review page) goes to `outputs/` (gitignored).

**Data flow:** `.docx` → articles (`corpus/parse_vergi.py`, one record per article with part/chapter) → chunks + windows (`corpus/chunk.py`) → hand-checked questions (`data/eval/questions.jsonl`) → benchmark items (`evaluation/benchmark/build.py`) → model runs (`evaluation/run.py`) → `outputs/eval/<run>/` (`predictions.jsonl`, `metrics.json`, `summary.md`).

**Chunking (`azqanun/corpus/chunk.py`):** chunks are aligned to clause boundaries (e.g. `101.1`, `101.1-1`, subclause `101.1.1`); each chunk lists its `clause_ids`, ≤2000 chars, never crossing articles, and each starts with the `Maddə N. Title` header. Oversized clauses are split at subclauses, then lines; continuation pieces are prefixed `(<id> bəndinin davamı)` (`tax_code.continuation_marker`) so the clause id stays visible. Windows = consecutive whole articles within one chapter (~12 chunks, never cutting an article); whole windows are marked `split: eval` until ~20% of each part's chunks are eval (seed 42), so the split is effectively by article. Eval chunks must never appear in training data.

**IDs are positional:** `chunk_id` (`c0000`…) and `window_id` (`w000`…) are assigned sequentially. Any change to parsing/chunking parameters renumbers them and silently invalidates the questions in `data/eval/questions.jsonl`, which reference windows and gold chunks by id. Check the effect on these before changing the parser or chunker.

**IDs are positional:** `chunk_id` (`c0000`…) and `window_id` (`w000`…) are assigned sequentially. Any change to parsing/chunking parameters renumbers them and silently invalidates the questions in `data/eval/questions.jsonl`, which reference windows and gold chunks by id. Check the effect on these before changing the parser or chunker.

**Question format (`common/questions.py`):** one JSON row per question, shared by the benchmark (`data/eval/questions.jsonl`) and training data (`data/train/qa.jsonl`): `qid`, `window_id`, `type` ∈ yes_no/multiple_choice/open_ended, `question` (MCQ options appended as "A) ..." lines), `gold_chunks` (chunk ids), `cited` (clause ids of clauses in the gold chunks), `label` (Yes/No, A–D, null), `reference_answer` (conclusion, blank line, reasoning), `key_facts` (open_ended).

**Benchmark:** 115 hand-checked questions from 7 eval windows. `common/items.py` `make_items` gives every item exactly 5 context chunks (gold + same-window distractors) and turns ~15% into unanswerable items (gold removed, 5 other same-window chunks; seed 13). Item ids = `qid` (`<window>_qNN`). Item keys: `id`, `question`, `context`, `gold` (`answerable`, `cited`, `reference_answer`, `key_facts`, `label`), `meta`.

**Synthetic training data (`syndata/`):** `questions` (prompt `gen_questions`, one call per batch of ≤6 chunks of a *train* window, JSON array) → `answers` (prompt `gen_answer`, one call per question on its gold chunks, JSON with the model's own `cited` list) → `build` (no LLM: `common.items.make_items`, writes `items.jsonl` + `sft.jsonl` with `common.task_prompt`). `runner.py` sends requests concurrently, retries replies that break a rule, logs rejects, and caches accepted replies by hash of model + messages, so runs resume. Rules: train windows only (eval windows refused, build aborts on any eval chunk in a context), no provision numbers in question text, citations must be clauses contained in the gold chunks (`contains_clause`), no Turkish/English leakage. OpenRouter by default. DPO is parked.

**Metrics (`evaluation/metrics.py`):** pure functions, no I/O, deliberately so they can be reused as GRPO rewards. JSON validity, abstention, citation P/R/F1 (exact clause id; a lenient variant accepts parent/child ids; citing ids not in context counted as a fake citation), key-fact recall, multiple-choice / yes-no label accuracy, language purity (`common/language.py`). Answer correctness via LLM judge (`evaluation/run.py`, `judge_prompt.py`) is intentionally *not* a reward, to guard against reward hacking. `<think>` blocks are stripped before scoring. Headline metric names (`evaluation/report.py`) are written in full.
