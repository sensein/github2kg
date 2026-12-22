"""Configuration: built-in defaults, overridden by a TOML file, overridden by the CLI.

Look-up order for the file: --config PATH, $GITHUB2KG_CONFIG, ./github2kg.toml. Every key is
optional; see github2kg.example.toml for the full list with comments.
"""
from __future__ import annotations

import copy
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
SCHEMA_DIR = PACKAGE_DIR / "schema"

# Topic and keyword queries that find neuroscience code on GitHub. Each is a GitHub
# repository-search query; the qualifiers from [github] (stars, forks, pushed) are added.
DEFAULT_QUERIES = [
    "topic:neuroscience", "topic:computational-neuroscience", "topic:neuroimaging",
    "topic:neuroinformatics", "topic:electrophysiology", "topic:spike-sorting",
    "topic:calcium-imaging", "topic:connectomics", "topic:eeg", "topic:meg", "topic:fmri",
    "topic:mri", "topic:diffusion-mri", "topic:brain-computer-interface", "topic:nwb",
    "topic:neurodata-without-borders", "topic:bids", "topic:brain-atlas", "topic:neuron",
    "topic:spiking-neural-networks", "topic:pose-estimation topic:neuroscience",
    "neuroscience in:description", "neuroimaging in:description",
    "electrophysiology in:description",
]

DEFAULTS: dict[str, Any] = {
    "store": {"dir": "kg_store", "keep_snapshots": False},   # snapshots are temporary unless kept
    "kg": {
        "instance_base": "https://brainkb.org/kb/",
        # repo: one resource node per repository (github.com/owner/name, never collides).
        # name: key on the normalised name, like structsense (joins with paper KGs, but
        #       two repos called "toolbox" become one node).
        "resource_key": "repo",
    },
    "github": {
        "token_env": ["GITHUB_TOKEN", "GH_TOKEN", "GITHUB_READ_TOKEN"],
        "queries": DEFAULT_QUERIES,
        "min_stars": 5,
        "include_forks": False,
        "pushed_after": "",            # e.g. 2020-01-01: only repos pushed since
        "max_results_per_query": 100,  # GitHub search returns at most 1000
        "timeout": 30,
    },
    "llm": {
        # ollama | openai (any OpenAI-compatible server: vLLM, LM Studio, llama.cpp,
        # OpenRouter, Groq, ...) | anthropic | host (the calling agent reads; see SKILL.md)
        # | none (no LLM: keyword heuristics only)
        "provider": "ollama",
        "model": "",                   # default per provider (see llm/__init__.py)
        "base_url": "",
        "api_key_env": "",
        "temperature": 0.0,
        "num_ctx": 32768,              # ollama context window; its own default is far smaller
        "max_output_tokens": 6000,     # cap on the reading (a looping small model fails fast)
        "effort": "medium",            # anthropic output_config.effort
        "max_source_chars": 60000,     # longer snapshot text is cut, and the cut is recorded
        "timeout": 600,
        "retries": 1,                  # re-asks when the JSON does not validate
    },
    "classify": {
        "keep_non_neuroscience": False,  # keep repos the LLM says are not neuroscience
        "prefilter_min_score": 1,        # keyword hits needed before the LLM is asked
                                         # (explicitly added repos skip the prefilter)
    },
    "code_scan": {
        "enabled": True,
        "max_files": 400,
        "max_file_bytes": 300_000,
        "max_locations_per_dataset": 10,
    },
    "dependencies": {"enabled": True, "max": 300},
    "mapping": {"ols": True, "timeout": 20},
    "activity": {
        "enabled": True,
        "stale_after_days": 365,
        "inactive_after_days": 1095,
        "follow_repository": True,
    },
    "watch": {"interval": "24h", "reextract_on_change": True, "scan_on_watch": False},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path: str | os.PathLike | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    candidates = [path, os.environ.get("GITHUB2KG_CONFIG"), "github2kg.toml"]
    for c in candidates:
        if c and Path(c).is_file():
            with open(c, "rb") as fh:
                cfg = _merge(cfg, tomllib.load(fh))
            cfg["_config_file"] = str(Path(c).resolve())
            break
        if c and c == path:
            raise FileNotFoundError(f"config file not found: {c}")
    if "_config_file" not in cfg:       # names from before the rename to github2kg
        if os.environ.get("GIT2KG_CONFIG"):
            print("warning: GIT2KG_CONFIG is ignored; it is now GITHUB2KG_CONFIG", file=sys.stderr)
        if Path("git2kg.toml").is_file():
            print("warning: ./git2kg.toml is ignored; rename it to github2kg.toml", file=sys.stderr)
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg


def github_token(cfg: dict) -> str | None:
    names = cfg["github"].get("token_env") or []
    for n in [names] if isinstance(names, str) else names:
        if os.environ.get(n):
            return os.environ[n]
    return None


def parse_interval(text: str) -> int:
    """'90m', '6h', '1d', '3600' -> seconds."""
    text = str(text).strip().lower()
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
    if text and text[-1] in units:
        return int(float(text[:-1]) * units[text[-1]])
    return int(text)
