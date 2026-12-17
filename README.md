# AzQanun-Reasoner + AzLegal-Bench

Grounded legal question answering in Azerbaijani on the Tax Code (Vergi Məcəlləsi),
trained with SFT → DPO → GRPO on a small open model. Work in progress.

## Source
- Vergi Məcəlləsi, consolidated text from e-qanun.az (framework/46948).
  Latest amendment in the file: Law No. 492-VIIQD of 16 October 2026.

## Layout
```
azqanun/                          the Python package
  common/      shared by everything: file helpers, model client, clause-id operations (clause_operations.py),
               task prompt, question format + checks, item builder, language check
  corpus/      .docx -> articles -> clause-aligned chunks + windows (train/eval split)
  evaluation/  AzLegal-Bench: benchmark/ builds it; run, metrics, report, compare score models on it
  syndata/     synthetic training data: LLM-written questions and answers -> SFT items
tests/         pytest, no API needed
data/          datasets (kept, versioned): raw/ -> clean/ -> eval/ (questions.jsonl, azlegal_bench.jsonl), train/
outputs/       regenerable results (gitignored): eval runs, review page
docs/          eval_spec.md (format, metrics, protocol), gen_spec.md (training data), run_eval.md, eval_concepts.md
```

## Pipeline status
| Step | Module | Output | Status |
|---|---|---|---|
| Parse .docx into articles | `azqanun.corpus.parse_law` | `data/clean/vergi_articles.jsonl` (247 articles) | done |
| Clause-aligned chunks + windows | `azqanun.corpus.chunk` | `data/clean/chunks.jsonl` (581), `windows.jsonl` (43: 34 train, 9 eval) | done |
| Benchmark (AzLegal-Bench) | `azqanun.evaluation.benchmark.build` | `data/eval/azlegal_bench.jsonl` (115 items from 7 windows) | done |
| Synthetic training data (questions → answers → SFT items; DPO parked) | `azqanun.syndata` | `data/train/` (`items.jsonl`, `sft.jsonl`) | pipeline done, data not generated yet |
| SFT / DPO / GRPO | `azqanun.training` | | todo |
| Evaluation runner | `azqanun.evaluation.run` | `outputs/eval/` | done, see `docs/run_eval.md` |

## Reproduce
Datasets are not in the repository. Download the Tax Code as .docx from e-qanun.az (framework/46948) and save it as
`data/raw/vergi_mecellesi.docx`. Chunk ids depend on the exact consolidated version, so the eval questions in
`data/eval/questions.jsonl` (kept privately) only match the version they were written against.
```bash
pip install -e ".[dev]"
python -m pytest                              # tests, no API
python -m azqanun.corpus.parse_law data/raw/vergi_mecellesi.docx data/clean/vergi_articles.jsonl
python -m azqanun.corpus.chunk data/clean/vergi_articles.jsonl data/clean
python -m azqanun.evaluation.benchmark.build data/clean data/eval
python -m azqanun.evaluation.run --mock oracle      # pipeline check: 100 everywhere
```

See `docs/eval_spec.md` for the eval format and metrics, `docs/run_eval.md` for evaluating a model.
