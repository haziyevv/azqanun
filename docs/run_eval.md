# Running AzLegal-Bench

The runner talks to any OpenAI-compatible endpoint. Every model gets the same system prompt
(`azqanun/common/task_prompt.py`), temperature 0, and the same items (115 in the current benchmark).

## 1. Check the pipeline (no GPU needed)
```bash
python -m azqanun.evaluation.run --mock oracle          # should be 100 everywhere
python -m azqanun.evaluation.run --mock always_abstain  # sanity floor
```

## 2. Serve a model with vLLM (WSL2)
```bash
cd /mnt/c/Users/ferid/WORK/azqanun
python -m venv .venv && source .venv/bin/activate
pip install -e . vllm          # RTX 5090 needs a vLLM build with CUDA 12.8+
vllm serve Qwen/Qwen3-4B --max-model-len 8192 --gpu-memory-utilization 0.85
```
Longest eval prompt is ~7.4k characters (~3k tokens), so 8192 is enough.

## 3. Run the benchmark (second terminal)
```bash
python -m azqanun.evaluation.run --model Qwen/Qwen3-4B --no-think
```
- `--no-think` turns off Qwen3-style thinking through the chat template. For a model that always thinks,
  drop it and raise `--max-tokens` (e.g. 4096); the runner strips `<think>` blocks before scoring.
- Ollama works too: `--base-url http://localhost:11434/v1 --model qwen3:4b`
- Quick smoke test: add `--limit 20`.
- Other context levels (`docs/eval_spec.md`): `--context gold_only` (ceiling) or
  `--context open --system azqanun.rag.systems:build --system-arg retriever=rerank` (the system retrieves from the
  whole Code; needs `pip install -e ".[rag]"`, and the embedding and reranker models share the GPU with vLLM, so
  serve with `--gpu-memory-utilization 0.70`).
- Or put all settings in a file: `python -m azqanun.evaluation.run --config configs/eval/qwen3-4b_rag_rerank.yaml`.

## 4. Optional: answer correctness with an LLM judge
```bash
export OPENAI_API_KEY=...
python -m azqanun.evaluation.run --model Qwen/Qwen3-4B --no-think \
  --judge-model <judge-model> --judge-base-url <openai-compatible-url> --judge-key-env OPENAI_API_KEY
```
Answerable items where the model refused or produced invalid JSON are counted as "wrong" without calling the judge.

## 5. Compare runs
```bash
python -m azqanun.evaluation.compare outputs/eval/*/metrics.json > outputs/eval/comparison.md
```

## Outputs (`outputs/eval/<run>/`)
- `predictions.jsonl`: raw output, parsed scores and judge verdict per item
- `summary.md`: the headline table, the important metrics only (all oriented so that higher is better)
- `metrics.json`: `headline` (same numbers as summary.md), `_run` (settings), `retrieval` (open context only) and `details` (every metric, overall and per question type)
- `config.yaml`: the settings the run used, in `--config` form, to repeat it

## Metric notes
- Citation F1 is exact match on clause ids. Lenient citation F1 (`citation_f1_lenient` in `details`) also accepts a parent or child id (150.3 vs 150.3.1).
- No fake citations = share of answers that cite only ids present in the given context.
- Pure Azerbaijani = share of answers without Turkish/English words from a small lexicon and without a long answer lacking "ə". Heuristic: check flagged answers by hand.
