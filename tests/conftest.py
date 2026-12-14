"""Shared fixtures over the local datasets (read only).

The datasets are not in git (*.jsonl is ignored), so tests that need them are skipped on a fresh clone.
Rebuild data/clean with the two corpus commands; data/eval/questions.jsonl comes from the private backup.
"""
import pytest

from azqanun.common.io import REPO_ROOT, load_jsonl
from azqanun.syndata.__main__ import Data

CLEAN = REPO_ROOT / "data" / "clean"
EVAL_QUESTIONS = REPO_ROOT / "data" / "eval" / "questions.jsonl"


def _require(path):
    if not path.exists():
        pytest.skip(f"{path.relative_to(REPO_ROOT)} not found (datasets are kept out of git)")


@pytest.fixture(scope="session")
def data():
    """Train window w001 selected; chunks and windows of the whole Code loaded."""
    for name in ("chunks.jsonl", "windows.jsonl"):
        _require(CLEAN / name)
    return Data(CLEAN, ["w001"], None)


@pytest.fixture(scope="session")
def eval_questions():
    """The hand-checked benchmark questions."""
    _require(EVAL_QUESTIONS)
    return load_jsonl(EVAL_QUESTIONS)
