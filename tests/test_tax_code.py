"""common/tax_code.py: clause-id checks."""
from azqanun.common.tax_code import contains_clause, mentions_clause


def test_clause_checks():
    text = "Maddə 19. Daimi nümayəndəlik\n19.1. Qeyri-rezidentin ...\n19.10. Başqa"
    assert mentions_clause("19.1", text)
    assert not mentions_clause("19.2", text)
    assert not mentions_clause("9.1", text)          # no match inside 19.1
    assert mentions_clause("19.4", "(19.4 bəndinin davamı)\n...")
    assert mentions_clause("19.1", "bax 19.1 bəndə") and not contains_clause("19.1", "bax 19.1 bəndə")
    assert contains_clause("19.1", text) and not contains_clause("19", text)
