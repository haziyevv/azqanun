"""Prompt templates for synthetic training data: gen_questions.yaml (question writer) and
gen_answer.yaml (reference-answer writer), next to this file."""
from pathlib import Path

import jinja2
import yaml

DOC = "Azərbaycan Respublikasının Vergi Məcəlləsi"   # document name shown above each chunk in the prompts

PROMPT_DIR = Path(__file__).resolve().parent


def template(name: str) -> jinja2.Template:
    """Generation template <name>.yaml (key <name>) as a jinja2 template."""
    return jinja2.Template(yaml.safe_load(open(PROMPT_DIR / f"{name}.yaml", encoding="utf-8"))[name])


def with_header(chunk: dict) -> str:
    """Chunk text with the bracketed document/part/chapter header the generation prompts expect."""
    return f"[{DOC} — {chunk['part']}, Fəsil {chunk['chapter']}]\n{chunk['text']}"
