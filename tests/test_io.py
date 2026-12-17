"""common/io.py: file helpers."""
from azqanun.common.io import load_jsonl


def test_load_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n\n', encoding="utf-8")
    assert load_jsonl(path) == [{"a": 1}, {"a": 2}]
