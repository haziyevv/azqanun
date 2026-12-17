"""The task as the answering model sees it: system prompt and user message.

Shared by evaluation (every benchmark item is asked this way) and synthetic training data (SFT
conversations use the same format), so training and evaluation see exactly the same task.
Instructions are in English; the legal text, the question and the model's answer are Azerbaijani.
The task's constants (passages per question, refusal answer, yes/no words) live here too.
Model output contract: {"answerable": bool, "cited": [clause ids], "answer": str}.
"""
CONTEXT_SIZE = 5                                       # chunks per item: gold + same-window distractors
NO_ANSWER = "Verilən maddələrdə bu suala cavab üçün əsas yoxdur."   # the fixed refusal answer
YES_NO_AZ = {"Yes": "Bəli", "No": "Xeyr"}             # label -> answer word

SYSTEM_PROMPT = f"""You are an assistant for the Tax Code of the Republic of Azerbaijan (Vergi Məcəlləsi).
You are given a question and a few passages from the Tax Code. Answer using only these passages.

Rules:
- Take the answer only from the given passages. Do not add anything from your own knowledge.
- List the numbers of the clauses you used in the "cited" field (for example "101.1" or "150.1.4"). Do not cite a number that is not in the passages.
- If the passages give no basis to answer the question, set "answerable" to false, leave "cited" empty and give exactly this answer: "{NO_ANSWER}"
- Write the answer in Azerbaijani (Latin script). Do not use Turkish or English words.
- Return only one JSON object and nothing else:
{{"answerable": true, "cited": ["..."], "answer": "..."}}"""


def format_user(question: str, context: list[dict]) -> str:
    parts = [f"[Passage {i}]\n{c['text']}" for i, c in enumerate(context, 1)]
    return "Passages:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}"
