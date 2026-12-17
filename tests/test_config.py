"""evaluation/config.py and run.py --config: YAML settings for an eval run."""
import pytest
import yaml

from azqanun.evaluation.config import ConfigError, config_to_defaults, resolved_config
from azqanun.evaluation.run import parse_args

RAG = {"name": "rag", "context": "open", "system": "azqanun.rag.systems:build",
       "system_args": {"retriever": "rerank", "depth": 20},
       "model": {"name": "Qwen/Qwen3-4B", "no_think": True, "max_tokens": 512}}


def test_config_maps_to_run_flags():
    d = config_to_defaults(RAG)
    assert d == {"run_name": "rag", "context": "open", "system": "azqanun.rag.systems:build",
                 "system_arg": ["retriever=rerank", "depth=20"], "model": "Qwen/Qwen3-4B", "no_think": True,
                 "max_tokens": 512}


@pytest.mark.parametrize("bad, message", [
    ({"modle": {}}, "unknown key"),
    ({"model": {"nmae": "x"}}, "unknown key"),
    ({"context": "closed"}, "not one of"),
    ({"context": "open"}, "needs a system"),
    ({"system": "a.b:c"}, "needs a system"),
    ({"system_args": {"k": 1}}, "without a system"),
    ({"mock": "perfect"}, "not one of"),
    (["not", "a", "mapping"], "mapping"),
])
def test_bad_configs_are_rejected(bad, message):
    with pytest.raises(ConfigError, match=message):
        config_to_defaults(bad)


def test_command_line_wins_over_config(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(RAG), encoding="utf-8")
    args = parse_args(["--config", str(path), "--model", "other", "--limit", "5", "--system-arg", "depth=40"])
    assert args.model == "other" and args.limit == 5 and args.no_think and args.max_tokens == 512
    assert args.context == "open" and args.run_name == "rag"
    resolved = resolved_config(args)
    assert resolved["model"]["name"] == "other" and resolved["limit"] == 5
    assert resolved["system_args"] == {"retriever": "rerank", "depth": "40"}    # the later value wins
    assert config_to_defaults({k: v for k, v in resolved.items() if k != "limit"})   # round-trips


def test_example_configs_are_valid():
    from azqanun.common.io import REPO_ROOT
    from azqanun.evaluation.config import load_config
    paths = sorted((REPO_ROOT / "configs" / "eval").glob("*.yaml"))
    assert paths
    for p in paths:
        load_config(p)
