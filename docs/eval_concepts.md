# Evaluation concepts: a short guide

This document explains the metrics and task types that come up most often in LLM evaluation. Examples are taken from AzLegal-Bench wherever possible. Each section ends with self-check questions; answers are in collapsible boxes. (Turkish version: `eval_kavramlari.md`.)

```
BASIC TOOLS                    TASKS / METRICS THAT USE THEM
─────────────────              ─────────────────────────────────────────────
Accuracy ───────────────────►  NLI, FEVER, minimal pairs, sentiment, passage selection
Precision / Recall / F1 ────►  SQuAD token F1, macro F1, citation P/R/F1, key-fact recall
Correlation (Spearman) ─────►  STS
"No answer" option ─────────►  SQuAD 2.0 abstention, FEVER "NOT ENOUGH INFO"
Another model grades ───────►  LLM-as-a-judge
```

---

## 1. Basic tools

### Accuracy
Correct predictions divided by total predictions. Used when each item has exactly one correct answer (classification, multiple choice).

**The trap:** It is misleading when classes are imbalanced. About 15% of our items are unanswerable. A model that always says "answerable" gets **85% abstention accuracy** without reading anything.

### Precision, Recall, F1
Used when the model returns a **set** (cited bənds, words in an answer, etc.).

| | Question | What it penalizes |
|---|---|---|
| **Precision** | How much of what the model said is correct? | Saying too much |
| **Recall** | How much of the correct set did it find? | Saying too little |
| **F1** | `2·P·R / (P+R)`, the harmonic mean | Whichever of the two is worse |

Example: gold `["101.1", "101.2"]`, model `["101.1", "105.3", "107.1"]` → P = 1/3, R = 1/2, F1 = 0.40.

**Why the harmonic mean?** Imagine a model that cites all 100 bənds in the context: P = 0.02, R = 1.0. The arithmetic mean gives 0.51; F1 gives **0.04**. The harmonic mean stays close to the smaller value, so the "say everything" trick does not pay off.

### Micro F1 vs macro F1
In classification, F1 can be computed separately for each class:
- **Macro F1:** the plain average of per-class F1 scores. Every class weighs the same, so rare classes count too.
- **Micro F1:** all predictions are counted in one pool. In single-label multi-class tasks it equals accuracy.

When a rare class matters (for us: "unanswerable"), look at macro F1 or per-class metrics.

<details><summary>Self-check</summary>

**Q:** What is the easiest way to get precision = 1.0?
**A:** Say very little, only what you are sure of. Cite a single correct bənd and P = 1.0, but R stays low. It is the mirror image of the trick against recall.
</details>

---

## 2. Extractive QA: SQuAD, EM, token F1

**SQuAD** (Stanford, 2016): a paragraph and a question are given; the answer is a piece (span) of the paragraph.

- **EM (Exact Match):** 1 if the normalized prediction equals the gold exactly, else 0. Normalizing means lowercasing, removing punctuation and fixing whitespace.
- **Token F1:** prediction and gold are split into words; P, R and F1 are computed over the shared words, which gives partial credit.

### The problem in Azerbaijani

```
Gold:        "20 faiz"
Prediction:  "mənfəət vergisinin dərəcəsi 20 faizdir"
EM = 0,  token F1 = 2/7 ≈ 0.29   (only "20" matches)
```

Two separate causes:
1. **Morphology:** `faiz` and `faizdir` count as different tokens. In agglutinative languages, word matching takes points away unfairly. Possible fixes: lemmatization (few tools for Azerbaijani), substring matching, or character n-gram metrics (chrF).
2. **Length:** SQuAD models *selected* a span. LLMs *write* sentences. Repeating the question lowers precision, so a correct but long answer is penalized.

That is why LLM benchmarks have mostly moved to **recall-based** metrics: "Does the gold information appear in the answer?" yoxla's `span_recall` and our `key_fact_recall` are of this kind (see section 6).

---

## 3. Abstention: SQuAD 2.0

**SQuAD 2.0** (2018) added questions whose answer is **not** in the paragraph. The model has to know when to say "no answer". This ability is critical for RAG and for law: inventing a wrong tax rate is far worse than saying "I don't know".

Abstention is a binary decision that can go wrong in two directions:

```
                       Model: "answerable"         Model: "not answerable"
Gold: answerable       ✓ correct                   ✗ FALSE REFUSAL (overly cautious)
Gold: not answerable   ✗ HALLUCINATED ANSWER       ✓ correct
                         (made up)
```

Our three metrics come from this table:

| Metric (ours) | What it measures | Error type |
|---|---|---|
| `abstention_acc` | Share of correct decisions over all four cells | — |
| `false_refusal_rate` | Among answerable items: share answered "not answerable" | Overly cautious |
| `hallucinated_answer_rate` | Among unanswerable items: share answered anyway | Fabrication |

Why separately? Because of the trap from section 1. With an 85/15 split, accuracy almost hides fabrication. A model that always says "answerable" scores **0.849 / 0.0 / 1.0** on our set (213 answerable, 38 unanswerable). Qwen3-4B's 0.972 should be read against that 0.849. `--mock always_abstain` checks that these metrics also work in the opposite direction.

**Important:** How hard are the "unanswerable" items? Our distractors come from unrelated topics, so a simple word-overlap threshold already gets 91% abstention accuracy. A good abstention test uses context that is **on topic but does not contain the answer**.

---

## 4. Classification-based tasks

They all share one structure: the model picks one of a fixed set of labels, and the metric is accuracy. What differs is *what* they test.

### NLI (Natural Language Inference)
Two sentences are given: a **premise** and a **hypothesis**. The model picks their relation:
- **entailment:** if the premise is true, the hypothesis is true.
- **contradiction:** if the premise is true, the hypothesis is false.
- **neutral:** the premise says nothing either way about the hypothesis.

Well-known datasets: **MNLI** (English, many genres), **XNLI** (MNLI translated into 15 languages; Turkish is included, Azerbaijani is not).

Why it matters: NLI is the general form of "does this text support this claim?". Citation metrics such as ALCE use an NLI model under the hood (section 6).

### FEVER (Fact Extraction and VERification)
The RAG version of NLI. A claim and an evidence text are given. Labels: **SUPPORTS / REFUTES / NOT ENOUGH INFO**. yoxla's `rag_verification_v1` has this structure (`TƏSDİQ / ZİDD / YOXDUR`).

The third label is crucial. With only true/false, the model has nowhere to say "the text is silent on this". yoxla goes one step further and adds **counterfactual** claims: the text deliberately states something false ("Nizami died in 1195") and the claim states the real fact. A model that answers "supports" has read its own memory instead of the text.

**For us:** the Tax Code changes often. An old rate the model saw in pre-training may differ from the current rate in the context. Same danger.

### Minimal pairs (BLiMP)

A **minimal pair** is two sentences that differ in **one word only**. One is correct, the other is wrong:

```
A) Biz kitabları oxuduq.     ✓
B) Biz kitabləri oxuduq.     ✗  (vowel harmony broken: kitab + -lar is correct)
```

The model picks the correct one. Because everything else in the two sentences is identical, a correct pick tells us the model knows **exactly that one rule**. There is no other clue to use.

**BLiMP** (Warstadt et al., 2020) is an English benchmark built on this idea: 67 grammar rules (subject–verb agreement, pronoun use, etc.), 1000 pairs per rule. Instead of "does the model know grammar?", it answers "*which* rules does the model know?".

**How does the model "pick"?** Two ways:
- **Classic (no prompt):** each sentence is fed to the model separately and we compute "how probable is this sentence?". If the model gives the correct sentence higher probability, it counts as correct. The model never writes an answer.
- **With a prompt (what yoxla does):** the model is asked "Which one is correct Azerbaijani, A or B?" and writes the letter.

### Recognition vs production: yoxla vs us

yoxla's `az_tr_interference_v1` uses the same minimal-pair idea, but the differing word is not a grammar error, it is a **Turkish word**:

```
A) Uşaqlar məktəbdə danışmaq öyrənirlər.    ✓ Azerbaijani
B) Uşaqlar məktəbdə konuşmak öyrənirlər.    ✗ Turkish word
```

Two different abilities need to be kept apart here:

| | **Recognition** | **Production** |
|---|---|---|
| What the model does | Picks the correct one of two options put in front of it | Writes text freely on its own |
| Analogy | A multiple-choice spelling test | Writing an essay |
| Measured by | yoxla `az_tr_interference_v1` | Our `lang_leak_rate` |

They are not the same thing. A student who can mark "konuşmak" as wrong on a spelling test may still write "konuşmak" when writing fast. yoxla has a real case: `qwen3.6-27b` scored **96** on the recognition test, yet on another task it wrote the Turkish `YOKDUR` in 30 of the 40 places where it should have written `YOXDUR`.

Our `lang_leak_rate` looks at the answers the model **writes itself**, so it measures production. That is the side that matters for our use case, because users will read what the model writes.

### Sentiment, intent
Classic text classification (positive/negative; what the user wants). Easy tasks that no longer separate strong models.

### Two things to watch in classification
- **Chance level:** random guessing scores 33% on a 3-label task, 50% on a 2-label task. Always read the score against it.
- **`modal_answer_share`:** the share of the model's most frequent answer. If the model gives the same answer whenever it doesn't know, this is high, and accuracy hides it.

---

## 5. STS and Spearman correlation

**STS (Semantic Textual Similarity)**, e.g. **STS-B**: humans rate how similar two sentences are in meaning on a 0–5 scale. The model outputs a score too.

Why not accuracy? If gold is 3.8 and the model says 3.6, that is not "wrong", just slightly off. What matters is **ordering**: does the model give higher scores to pairs that humans find more similar?

- **Pearson correlation:** measures the *linear* relationship between the scores.
- **Spearman correlation:** scores are first converted to ranks, then correlated. Only the ordering matters. Even if the model systematically adds 1 point to everything, Spearman is unaffected.

Range −1 to +1. 1 means perfect agreement, 0 means no relationship.

**Where does this show up for us?** When comparing the LLM judge against human labels (section 7). If the judge gives scores, use correlation; if it gives labels, use agreement rate or Cohen's kappa.

---

## 6. RAG-specific metrics (our benchmark)

### Passage selection
A question and several passages are given. The model picks which passage contains the answer (or "none"). Metric: accuracy.

**Known trap:** if the question was written from the passage, the passage sharing the most words with the question is almost always the right one. In yoxla that was 187/200; for us it is 200/213. The task can then be solved *without reading*. That is why good benchmarks run **dumb baselines** at build time (word overlap, pick the longest passage, always give the same answer) and fail the build if any baseline beats chance by too much.

### Citation precision / recall / F1
The model says which sources its answer relies on, and we check it.

- **ALCE** (Gao et al., 2023) is the reference work. There, citation recall asks "is every statement supported by its citations?" and citation precision asks "is every citation actually needed?". The support decision is made by an **NLI model**.
- **Ours** is simpler and deterministic: exact match on bənd ids (the same as the example in section 1).
  - `citation_p`, `citation_r`, `citation_f1`: exact id match.
  - `citation_f1_lenient`: parent/child bənds also count (`150.3` ≈ `150.3.1`).
  - `halluc_citation_rate`: share of items citing an id that appears nowhere in the context, i.e. a **fabricated source**. In law this is the most dangerous error.

### Key-fact recall (nugget recall)
For each question, short critical pieces of information the answer must contain (**key facts**) are written by hand, e.g. `["20 faiz", "500 manat"]`. Metric: how many of them appear in the answer text?

```
key_facts = ["bir il", "500"]
answer    = "... istifadə müddəti bir ildən çox olan və dəyəri 500 manatdan çox olan ..."
→ "bir il" ✓ (substring), "500" ✓  → recall = 2/2 = 1.0
```

In the literature this idea is called **nugget evaluation** (it comes from TREC QA). It does not penalize long answers and is robust to morphology (substring, so `faiz` ⊂ `faizdir`). Numbers get special normalization: `500.000 = 500 000 = 500000`.

**Weakness:** it is recall only. There is no precision side.

<details><summary>Self-check: how do you game key-fact recall?</summary>

**Q:** What could a model that doesn't know the key facts write in `answer` to get recall = 1.0 guaranteed? Which of our metrics catches it?

**A:** Copy every chunk of the context verbatim into `answer`. Every key fact then appears as a substring, so recall is 1.0. What catches it:
- **LLM judge** (`answer_correct`): it won't count that as a correct answer.
- Partly, a **length limit**. We currently have no length check. If key-fact recall is used as a GRPO reward, a length penalty is mandatory.
</details>

### Language purity
`lang_leak_rate`: share of items whose answer contains Turkish or English leakage. Currently measured with a small lexicon (~35 Turkish words); answers longer than 40 characters with no `ə` at all also count as leakage. Because the lexicon is small, it probably **under-reports** the true rate. Real example from yoxla: a large model wrote `YOKDUR` instead of `YOXDUR`.

---

## 7. LLM-as-a-judge

Checking whether a free-text answer is correct in meaning is hard to do with rules. The solution: give another (usually stronger) LLM the question, the reference answer and the model's answer, and have it decide something like **correct / partial / wrong**. Our `answer_correct` and `answer_correct_or_partial` come from this.

### Known biases
- **Position bias:** preferring the answer shown first in a comparison.
- **Verbosity bias:** preferring longer answers.
- **Self-preference:** favouring answers from its own model family.
- **Needs a reference:** without one, the judge decides from its own (possibly outdated) knowledge. We always give the judge the reference answer.

### Validation
Don't trust the judge blindly. Label ~30–50 items by hand and measure agreement with the judge: agreement rate or **Cohen's kappa** (agreement corrected for chance; above 0.6 is usually considered good).

### Why we don't use it as a reward
**Goodhart's law:** "When a measure becomes a target, it ceases to be a good measure." GRPO tries every way to maximize the reward. The judge is a model too, so it has weak spots (length, confident tone, certain patterns), and the trained model will find and exploit them (**reward hacking**). Keeping the judge *outside* training keeps it an independent check: if rewards go up while `answer_correct` goes down, the model is learning to cheat.

---

## 8. General principles

1. **Read every score against a baseline.** Chance level, "always the same answer", word overlap. Qwen3-4B's 97% abstention is much less impressive next to word overlap's 91%.
2. **Don't trust one number; break it down.** By question type (single / multi / numeric / unanswerable) and by error direction (false refusal and hallucinated answer separately). In yoxla's words: "one number hides which."
3. **Confidence intervals.** With n items, the 95% confidence interval of a proportion is about `±1.96·√(p(1−p)/n)`. For n = 250 and p = 0.5 that is **±6 points**. For n = 12 (our `multi`) it is ±28 points, i.e. it tells you nothing.
4. **A benchmark near the ceiling doesn't measure.** If the baseline is already 0.9, the effect of training gets lost in the noise. In yoxla, `rag_selection_v1` spans only 2.3 points across nine models, so it doesn't rank them.
5. **Optimizing what you measure breaks the measure** (Goodhart). Keep reward metrics separate from independent check metrics.

---

## Summary: our metrics and the concepts behind them

| Metric (`metrics.json`) | Concept | Section |
|---|---|---|
| `json_validity` | Format check | — |
| `abstention_acc`, `false_refusal_rate`, `hallucinated_answer_rate` | SQuAD 2.0 abstention, accuracy | 1, 3 |
| `citation_p`, `citation_r`, `citation_f1`, `citation_f1_lenient` | Precision / recall / F1, ALCE | 1, 6 |
| `halluc_citation_rate` | Fabricated source | 6 |
| `key_fact_recall` | Nugget recall | 6 |
| `lang_leak_rate` | Language purity | 6 |
| `answer_correct`, `answer_correct_or_partial` | LLM-as-a-judge | 7 |

## References
- SQuAD: Rajpurkar et al., 2016. SQuAD 2.0: Rajpurkar et al., 2018, *Know What You Don't Know*.
- MNLI: Williams et al., 2018. XNLI: Conneau et al., 2018.
- FEVER: Thorne et al., 2018.
- BLiMP: Warstadt et al., 2020.
- STS-B: Cer et al., 2017 (SemEval).
- ALCE: Gao et al., 2023, *Enabling Large Language Models to Generate Text with Citations*.
- LLM-as-a-judge: Zheng et al., 2023, *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*.
- yoxla: https://github.com/LocalDoc-Azerbaijan/yoxla (the design notes in its README are worth reading).
