"""Step 3 (no LLM): answered questions -> training items (benchmark format) and SFT conversations."""
import json
import random
import sys
from collections import Counter

from azqanun.common.context_builder import make_items
from azqanun.common.task_prompt import SYSTEM_PROMPT, format_user


def target(gold: dict) -> str:
    """The assistant turn: the model output contract of the benchmark."""
    return json.dumps({"answerable": gold["answerable"], "cited": gold["cited"], "answer": gold["reference_answer"]},
                      ensure_ascii=False)


def sft_row(item: dict) -> dict:
    return {"id": item["id"], "type": item["meta"]["type"], "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user(item["question"], item["context"])},
        {"role": "assistant", "content": target(item["gold"])}]}


def run(data, qa: list[dict], seed: int, unanswerable: float) -> tuple[list[dict], list[dict]]:
    not_train = sorted({q["window_id"] for q in qa if data.windows[q["window_id"]]["split"] != "train"})
    if not_train:
        sys.exit(f"[build] questions from non-train windows {not_train}; nothing written")
    items, _, n_nocite = make_items(qa, data.windows, data.chunks, "train", random.Random(seed),
                                    unanswerable_fraction=unanswerable)
    leaked = sorted({c["chunk_id"] for it in items for c in it["context"] if data.chunks[c["chunk_id"]]["split"] != "train"})
    if leaked:
        sys.exit(f"[build] eval chunks in training contexts {leaked[:10]}; nothing written")
    print(f"[build] {len(items)} items {dict(Counter(it['meta']['type'] for it in items))}")
    return items, [sft_row(it) for it in items]
