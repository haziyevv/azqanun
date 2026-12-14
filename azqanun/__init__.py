"""AzQanun-Reasoner + AzLegal-Bench: grounded legal QA in Azerbaijani over the Tax Code (Vergi Məcəlləsi).

Packages (evaluation and syndata never import each other; both build on common and corpus):
  common      shared by everything: file helpers, model client, Tax Code knowledge, the task prompt,
              the question format and its checks, the item builder, the language check
  corpus      .docx -> articles -> clause-aligned chunks + windows (train/eval split)
  evaluation  AzLegal-Bench: build the benchmark (benchmark/), score models on it (metrics, run, report)
  syndata     synthetic training data: LLM-written questions and answers -> SFT items
"""
