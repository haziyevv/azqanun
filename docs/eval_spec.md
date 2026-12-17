# AzLegal-Bench: format and metrics

## Task
Input: a question and exactly 5 candidate chunks (1–2 gold + same-window distractors, order shuffled).
About 15% of items are unanswerable: gold chunks removed, the 5 chunks come from the same window
(on-topic hard negatives; chunks mentioning a cited clause id are excluded).

Output (model):
```json
{"answerable": true, "cited": ["101.1"], "answer": "..."}
```

## Item schema
```json
{
  "id": "w003_q01",
  "question": "...  (multiple-choice options appended as \"A) ...\" lines)",
  "context": [{"chunk_id": "c0118", "text": "..."}],
  "gold": {
    "answerable": true,
    "cited": ["101.1-1.1"],
    "reference_answer": "<conclusion>\n\n<reasoning>",
    "key_facts": ["3 faiz", "2500 manat"],
    "label": "Yes | No | A-D | null"
  },
  "meta": {"type": "yes_no|multiple_choice|open_ended|unanswerable", "original_type": "...",
           "chapter": "XI", "window_id": "w003", "gold_chunks": ["c0118"], "n_gold": 1, "n_context": 5}
}
```
`label` is set for yes_no and multiple_choice items; `key_facts` only for open_ended items. Items are
built from `data/eval/questions.jsonl` (question format: `azqanun/common/questions.py`); ids are the
question ids `<window>_qNN`. The questions were generated in-session with an earlier prompt version and
checked by hand.

## Splits
The split is by article (maddə): no article has chunks in both splits. Windows are groups of
consecutive whole articles inside one chapter (about 12 chunks, never cutting an article), and
whole windows are assigned to eval until ~20% of each part's chunks are eval (seed 42; only
windows with >= 8 chunks qualify, so every eval item can get 5 same-window chunks). Eval chunks
never appear in training data.

Current split: 43 windows, 9 eval (134 chunks), 34 train (447 chunks). Questions exist for 7 of
the 9 eval windows (115 items); w034 and w040 stay eval-only without questions.

## Metrics
| # | Metric | Method |
|---|---|---|
| 1 | JSON validity | schema check |
| 2 | Abstention | accuracy; false-refusal rate and hallucinated-answer rate reported separately |
| 3 | Citation precision / recall / F1 | exact match on clause ids; citing an ID not in context counted separately |
| 4 | Key-fact recall | normalized string / number match |
| 5 | Answer correctness | LLM judge vs reference (correct / partial / wrong), validated on ~30 human labels |
| 6 | Language purity | share of outputs with Turkish/English leakage (lexicon-based) |

Metrics 1, 2, 3, 6 are also GRPO rewards; 5 is not, so it guards against reward hacking.
Results are broken down by question type. With 115 items the 95% CI on a proportion is about ±9 points (wider per question type).

## Context levels
The same items can be run with different contexts (`run.py --context`); the gaps between levels say where errors come from.

| Level | The system sees | Measures | Gap to the level above |
|---|---|---|---|
| `gold_only` | only the gold chunks, answerable items only (98) | reading and answering ceiling | — |
| `given` (default, the benchmark) | gold + same-window distractors, 5 chunks ("oracle retrieval") | finding the answer among on-topic noise | cost of distractors |
| `open` | the question only; the system retrieves from the whole Code (`--system`, e.g. `azqanun.rag.systems:build`) | the real system | cost of retrieval, roughly |

`gold_only` is a diagnostic, not a benchmark score: it breaks the 5-chunk rule on purpose, and citation F1 is
nearly free there (the model can only cite what it sees). Its meaningful numbers are answer correctness
(judge, key facts, labels). `given` is not a strict upper bound for `open`: retrieved distractors can be harder,
or several retrieved chunks can be relevant.

### Open context
- **System.** `--context open` needs `--system package.module:factory`. The factory receives the chat model
  (`ChatSystem`) and the `--system-arg key=value` pairs, and returns an object with
  `async answer(question, context=None, hidden) -> Answer` (`common/chat_system.py`). `run.py` loads it with
  importlib, so `evaluation` never imports `rag`. `azqanun.rag.systems:build` takes `retriever`
  (bm25 | dense | hybrid | rerank, default rerank) and `depth` (reranker candidates, default 20).
- **Unanswerable items stay unanswerable.** The system can search the whole Code, so for each of the 17 unanswerable
  items its gold chunks and every chunk that mentions a cited clause (`clause_operations.mentions_clause`, also
  `16.1.8-ci` forms) are passed as `hidden`; a system must never return them. `metrics.json` counts violations
  in `retrieval.hidden_leaks` (expected 0).
- **Scoring.** The gold answer, citations and key facts are unchanged. Fake citations are checked against the
  chunks the system reports in `Answer.context`, not the benchmark's 5 chunks.
- **Retrieval diagnostics.** Each prediction row has `context_ids`, `gold_retrieved` (answerable items) and
  `hidden_leak`; `metrics.json` has `retrieval.gold_retrieved` (share of answerable items with a gold chunk among the
  retrieved ones). A low score with high `gold_retrieved` points at the model, not the retriever.
- **Other question wordings.** `--questions data/eval/questions_layperson.jsonl` swaps in the question text by qid.

### Run config
`--config configs/eval/<name>.yaml` holds every setting of a run (keys in `evaluation/config.py`). Values from
the file become the defaults of the flags, so a flag on the command line still wins. Bad keys and inconsistent
combinations (open without a system) are rejected. Every run writes the settings it used to
`outputs/eval/<run>/config.yaml`.

## Evaluation protocol

The Tax Code itself is public, so nobody can be stopped from training on it. Only the eval
questions and answers are protected. The held-out split exists for our own claim (the training
generalizes to unseen provisions), not as protection against other systems. Comparisons are made
under equal conditions.

**Tracks.** Every reported result states which track it belongs to and what it was trained on.

| Track | Training data allowed | Our model for this track |
|---|---|---|
| Strict | No eval-split provisions, no eval questions | Model trained on the train split only |
| Open | Any data except eval questions (the full Tax Code is allowed) | Final model retrained on the full Tax Code |

A system trained on the full Tax Code is compared with our open-track model, never with our
strict-track model.

**Private subset.** About half of the eval questions are published; the rest stay private and
are run by us on submitted models. A large gap between the two halves signals training on the
published questions.

**Contamination-resistant tests.** A model that memorized the Tax Code scores well on ordinary
questions but fails these, so they are always reported next to accuracy, never folded into one
number:

| Test | How it is built | What memorization does |
|---|---|---|
| Unanswerable | Gold chunks removed, 5 same-window chunks remain | Answers from memory instead of abstaining |
| Counterfactual | A figure in a gold chunk is changed (e.g. `20 faiz` → `17 faiz`); key facts follow the context | Gives the memorized figure instead of the one in the context |
| Amendments | Questions on provisions changed in a new annual redaction of the Tax Code, after the model's training data was collected | Gives the old rule |
| Out-of-domain law | Questions on a second Azerbaijani law (e.g. Əmək Məcəlləsi), eval only | No domain advantage; measures reading skill alone |

Status: unanswerable is implemented; counterfactual, amendments, out-of-domain law and the
private subset are planned.
