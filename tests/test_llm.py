"""common/llm.py: model-client helpers."""
from azqanun.common.llm import strip_thinking


def test_strip_thinking():
    assert strip_thinking("<think>a</think> {\"x\": 1} ") == '{"x": 1}'
    assert strip_thinking("half</think>ok") == "ok"
