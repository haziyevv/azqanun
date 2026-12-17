"""YAML config for an eval run: every setting of one run in one file (configs/eval/*.yaml).

    python -m azqanun.evaluation.run --config configs/eval/qwen3-4b_given.yaml [--limit 20] [--model ...]

A config sets the defaults of run.py's flags; a flag given on the command line still wins. Keys:

    name: <run folder name>            -> --run-name
    bench, questions, clean, out       -> the same flags
    context: gold_only | given | open  -> --context
    mock: oracle | always_abstain | garbage
    model: {name, base_url, api_key_env, temperature, max_tokens, no_think, concurrency, timeout}
    system: package.module:factory     -> --system (only with context: open)
    system_args: {key: value}          -> --system-arg key=value
    judge: {model, base_url, api_key_env} or null

The system is named by a string and loaded by run.py, so evaluation never imports rag.
"""
import yaml

CONTEXT_MODES = ("given", "gold_only", "open")
MOCK_MODES = ("oracle", "always_abstain", "garbage")

TOP = {"name": "run_name", "bench": "bench", "questions": "questions", "clean": "clean", "out": "out",
       "context": "context", "mock": "mock", "system": "system"}
MODEL = {"name": "model", "base_url": "base_url", "api_key_env": "api_key_env", "temperature": "temperature",
         "max_tokens": "max_tokens", "no_think": "no_think", "concurrency": "concurrency", "timeout": "timeout"}
JUDGE = {"model": "judge_model", "base_url": "judge_base_url", "api_key_env": "judge_key_env"}
SECTIONS = {"model": MODEL, "judge": JUDGE}


class ConfigError(ValueError):
    pass


def _check_keys(section: dict, allowed: dict, where: str):
    unknown = sorted(set(section) - set(allowed))
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(allowed)}")


def config_to_defaults(cfg: dict) -> dict:
    """A parsed YAML config -> run.py argparse defaults (dest -> value). Raises ConfigError on a bad config."""
    if not isinstance(cfg, dict):
        raise ConfigError("the config must be a YAML mapping")
    _check_keys(cfg, {**TOP, **SECTIONS, "system_args": None}, "config")
    out = {TOP[k]: v for k, v in cfg.items() if k in TOP}
    for name, keys in SECTIONS.items():
        section = cfg.get(name) or {}
        if not isinstance(section, dict):
            raise ConfigError(f"{name}: must be a mapping or null")
        _check_keys(section, keys, name)
        out.update({keys[k]: v for k, v in section.items()})
    system_args = cfg.get("system_args") or {}
    if not isinstance(system_args, dict):
        raise ConfigError("system_args: must be a mapping")
    if system_args:
        out["system_arg"] = [f"{k}={v}" for k, v in system_args.items()]

    context = out.get("context", "given")
    if context not in CONTEXT_MODES:
        raise ConfigError(f"context: {context!r} is not one of {CONTEXT_MODES}")
    if out.get("mock") is not None and out["mock"] not in MOCK_MODES:
        raise ConfigError(f"mock: {out['mock']!r} is not one of {MOCK_MODES}")
    if (context == "open") != bool(out.get("system")):
        raise ConfigError("context: open needs a system, and a system needs context: open")
    if system_args and not out.get("system"):
        raise ConfigError("system_args given without a system")
    return out


def load_config(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return config_to_defaults(yaml.safe_load(f))


def resolved_config(args) -> dict:
    """The settings a run actually used (config + command line), in config form, for the run folder."""
    def pick(keys):
        return {k: getattr(args, dest) for k, dest in keys.items() if getattr(args, dest, None) is not None}
    cfg = pick(TOP)
    cfg["model"] = pick(MODEL)
    cfg["system_args"] = dict(a.split("=", 1) for a in args.system_arg) if args.system_arg else None
    cfg["judge"] = pick(JUDGE) if args.judge_model else None
    if args.limit:
        cfg["limit"] = args.limit          # informational: --limit is a command-line flag only
    return cfg
