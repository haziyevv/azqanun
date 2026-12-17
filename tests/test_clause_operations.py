"""common/clause_operations.py: clause-id checks."""
from azqanun.common.clause_operations import contains_clause, mentions_clause
from azqanun.syndata.answers import FACT_RE


def test_clause_checks():
    text = "Maddə 19. Daimi nümayəndəlik\n19.1. Qeyri-rezidentin ...\n19.10. Başqa"
    assert mentions_clause("19.1", text)
    assert not mentions_clause("19.2", text)
    assert not mentions_clause("9.1", text)          # no match inside 19.1
    assert mentions_clause("19.4", "(19.4 bəndinin davamı)\n...")
    assert mentions_clause("19.1", "bax 19.1 bəndə") and not contains_clause("19.1", "bax 19.1 bəndə")
    assert contains_clause("19.1", text) and not contains_clause("19", text)


def test_mentions_clause_catches_every_reference_form():
    text = "Həmçinin 16.1.8-ci maddəsinə, 19.3, (20.1) və 19.2. bəndinə"
    assert all(mentions_clause(b, text) for b in ("16.1.8", "19.3", "20.1", "19.2"))
    longer = "119.1 bəndi, 19.1.2-ci, 19.10 və 19.1-1 bəndləri"
    assert not mentions_clause("19.1", longer)
    assert mentions_clause("19.1", "sonda 19.1")            # end of text


def test_fact_re_keeps_facts_without_suffix():
    text = "50 faizdən çox, 40.000 manatın, 5 illik, 10 iş günündən, 80 günlük, 1,5 misli"
    assert FACT_RE.findall(text) == ["50 faiz", "40.000 manat", "5 il", "10 iş günü", "80 gün", "1,5 misli"]

