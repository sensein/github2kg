"""The example config must not drop settings the defaults rely on."""
import os
from pathlib import Path

import pytest

from github2kg import config

EXAMPLE = Path(__file__).resolve().parents[1] / "github2kg.example.toml"


def test_example_config_reads_every_default_token_variable():
    cfg = config.load(EXAMPLE)
    assert set(config.DEFAULTS["github"]["token_env"]) <= set(cfg["github"]["token_env"])


def test_example_config_picks_up_github_read_token(monkeypatch):
    for name in ("GITHUB_TOKEN", "GH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_READ_TOKEN", "test-token")
    assert config.github_token(config.load(EXAMPLE)) == "test-token"


@pytest.mark.parametrize("preset", [None, ""])
def test_pipeline_hands_the_token_to_the_activity_checker(preset, monkeypatch, tmp_path):
    """The vendored activity checker reads only GITHUB_TOKEN / GH_TOKEN: a token found
    under another name must reach it, also when GITHUB_TOKEN is set but empty."""
    from github2kg.pipeline import Pipeline
    monkeypatch.delenv("GH_TOKEN", raising=False)
    if preset is None:
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    else:
        monkeypatch.setenv("GITHUB_TOKEN", preset)
    monkeypatch.setenv("GITHUB_READ_TOKEN", "read-token")
    cfg = config.load(EXAMPLE, {"store": {"dir": str(tmp_path / "kg")}, "llm": {"provider": "none"}})
    p = Pipeline(cfg)
    assert p.gh.token == "read-token"
    assert os.environ["GITHUB_TOKEN"] == "read-token"


def test_pipeline_keeps_a_set_github_token(monkeypatch, tmp_path):
    from github2kg.pipeline import Pipeline
    monkeypatch.setenv("GITHUB_TOKEN", "main-token")
    monkeypatch.setenv("GITHUB_READ_TOKEN", "read-token")
    cfg = config.load(EXAMPLE, {"store": {"dir": str(tmp_path / "kg")}, "llm": {"provider": "none"}})
    Pipeline(cfg)
    assert os.environ["GITHUB_TOKEN"] == "main-token"


def test_old_config_names_are_reported_not_silently_ignored(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB2KG_CONFIG", raising=False)
    monkeypatch.setenv("GIT2KG_CONFIG", "old.toml")
    (tmp_path / "git2kg.toml").write_text("")
    config.load()
    err = capsys.readouterr().err
    assert "GITHUB2KG_CONFIG" in err and "rename it to github2kg.toml" in err
    (tmp_path / "github2kg.toml").write_text("")
    config.load()
    assert capsys.readouterr().err == ""
