"""Domain knowledge about the Tax Code, shared by the benchmark, the training data and the metrics.

Structure of the Code: part > chapter > article > clause > subclause. A clause id is the article
number plus the clause number, e.g. 19.1 (clause 1 of article 19); a subclause id adds one more
level, e.g. 150.1.4. Clause ids also have hyphenated forms for inserted clauses, e.g. 101.1-1.
"""
import re

DOC = "Azərbaycan Respublikasının Vergi Məcəlləsi"   # document name shown in generation prompts
CONTEXT_SIZE = 5                                       # chunks per item: gold + same-window distractors
NO_ANSWER = "Verilən maddələrdə bu suala cavab üçün əsas yoxdur."   # the fixed refusal answer
YES_NO_AZ = {"Yes": "Bəli", "No": "Xeyr"}             # label -> answer word

# A clause or subclause id: 19.1, 101.1-1, 150.1.4 ...
CLAUSE_ID = r"\d+(?:-\d+)?\.\d+(?:-\d+)?(?:\.\d+(?:-\d+)?)*"

# Amounts, rates and deadlines in a conclusion: the key facts of an open-ended answer.
FACT_RE = re.compile(r"\d+(?:[.,]\d+)*\s*(?:manat|faiz|iş günü|gün|ay|il|misli|avro)\b")

# A question must not give away the provision: the words for "article" or "clause", or a clause id
# followed by an ordinal suffix.
PROVISION_IN_TEXT = re.compile(r"\bmaddə|\bbənd|\b\d{1,3}(?:-\d+)?\.\d{1,2}(?:\.\d+)*(?:-\d+)?-(?:c|n)", re.I)


def continuation_marker(clause_id: str) -> str:
    """The line chunk.py puts at the top of a continuation piece of a long clause."""
    return f"({clause_id} bəndinin davamı)"


def contains_clause(clause_id: str, text: str) -> bool:
    """True if the clause itself is in the text: its id starts a line (or a continuation marker names it).
    A citation is valid only if a gold chunk contains the clause."""
    return re.search(rf"(?m)^{re.escape(clause_id)}\.?\s", text) is not None or continuation_marker(clause_id) in text


def mentions_clause(clause_id: str, text: str) -> bool:
    """True if the clause id appears anywhere in the text, also as a cross-reference ("see 19.1").
    Used to keep every chunk that refers to a cited clause out of an unanswerable item."""
    return re.search(rf"(?<![\d.]){re.escape(clause_id)}\.?\s", text) is not None or continuation_marker(clause_id) in text
