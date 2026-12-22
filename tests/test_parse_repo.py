"""parse_repo: any GitHub link or owner/repo -> owner/repo (stdlib only, offline)."""
import pytest

from github2kg.github import parse_repo

OK = [
    "MouseLand/suite2p",
    " MouseLand/suite2p/ ",
    "MouseLand/suite2p.git",
    "https://github.com/MouseLand/suite2p",
    "https://github.com/MouseLand/suite2p/",
    "https://github.com/MouseLand/suite2p.git",
    "http://github.com/MouseLand/suite2p",
    "https://www.github.com/MouseLand/suite2p",
    "HTTPS://GitHub.com/MouseLand/suite2p",
    "github.com/MouseLand/suite2p",
    "www.github.com/MouseLand/suite2p",
    "https://github.com/MouseLand/suite2p/tree/main/suite2p/detection",
    "https://github.com/MouseLand/suite2p/blob/main/README.md#installation",
    "https://github.com/MouseLand/suite2p/issues/42",
    "https://github.com/MouseLand/suite2p/pull/7/files",
    "https://github.com/MouseLand/suite2p/releases/tag/v0.14.0",
    "https://github.com/MouseLand/suite2p?tab=readme-ov-file",
    "git@github.com:MouseLand/suite2p.git",
    "ssh://git@github.com/MouseLand/suite2p.git",
    "org-1@github.com:MouseLand/suite2p.git",
    "org-1@github.com:MouseLand/suite2p/extra",
    "MouseLand/suite2p.git.git",
    "https://github.com/MouseLand/suite2p.wiki.git",
    "https://github.com/MouseLand/suite2p/wiki/Home",
    "https://raw.githubusercontent.com/wiki/MouseLand/suite2p/Home.md",
    "ssh://git@github.com:22/MouseLand/suite2p.git",
    "git://github.com/MouseLand/suite2p.git",
    "git+https://github.com/MouseLand/suite2p.git",
    "git+https://github.com/MouseLand/suite2p.git@v0.14.0#egg=suite2p",
    "git+https://github.com/MouseLand/suite2p@main",
    "git+ssh://git@github.com/MouseLand/suite2p.git@3f2a9c1",
    "https://api.github.com/repos/MouseLand/suite2p",
    "https://api.github.com/repos/MouseLand/suite2p/commits",
    "https://raw.githubusercontent.com/MouseLand/suite2p/main/README.md",
]


@pytest.mark.parametrize("text", OK)
def test_parses(text):
    assert parse_repo(text) == "MouseLand/suite2p"


def test_keeps_dots_dashes_underscores():
    assert parse_repo("https://github.com/int-brain-lab/ibl.js_v2.git") == "int-brain-lab/ibl.js_v2"
    assert parse_repo("https://github.com/MouseLand/.github") == "MouseLand/.github"


@pytest.mark.parametrize("text", [
    "", "suite2p", "MouseLand", "https://github.com/MouseLand",
    "https://github.com/orgs/MouseLand/repositories", "https://github.com/topics/neuroscience",
    "https://github.com/user-attachments/assets/0b1c2d3e", "https://github.com/stars/someone/lists",
    "https://github.com/advisories/GHSA-xxxx-yyyy", "https://github.com/security/advisories",
    "https://github.com/site/terms", "https://github.com/customer-stories/x",
    "https://github.com/readme/featured", "https://github.com/enterprises/acme",
    "https://github.com/solutions/industry/healthcare", "https://github.com/resources/articles/ai",
    "https://github.com/copilot/c/abc", "https://github.com/education/x",
    "orgs/MouseLand", "user-attachments/assets", "git+https://github.com/MouseLand@v1",
    "https://gitlab.com/MouseLand/suite2p", "https://example.org/MouseLand/suite2p",
    "https://gist.github.com/someone/abc123", "https://api.github.com/users/MouseLand",
    "bad owner/repo", "-owner/repo", "owner/..",
])
def test_rejects(text):
    with pytest.raises(ValueError):
        parse_repo(text)


def test_cli_rejects_bad_link_before_any_work(capsys):
    from github2kg.cli import main
    with pytest.raises(SystemExit) as e:
        main(["add", "MouseLand/suite2p", "https://gitlab.com/MouseLand/suite2p"])
    assert e.value.code == 2
    assert "not a GitHub repository" in capsys.readouterr().err


@pytest.mark.parametrize("cmd", [["reread"], ["prepare"], ["ingest"], ["check-reading"]])
def test_cli_normalizes_every_repo_argument(cmd, capsys):
    from github2kg.cli import main
    with pytest.raises(SystemExit) as e:
        main(cmd + ["https://github.com/user-attachments/assets/x"])
    assert e.value.code == 2
    assert "not a repository link" in capsys.readouterr().err


@pytest.mark.parametrize("cmd", ["add", "prepare"])
def test_cli_passes_normalized_names_to_the_pipeline(cmd, monkeypatch, tmp_path):
    import github2kg.pipeline
    from github2kg.cli import main

    seen = []

    class FakeStore:
        def known(self, name):
            return None

        def rebuild_kg(self):
            pass

    class FakePipeline:
        def __init__(self, cfg):
            self.report, self.store = {}, FakeStore()

        def process(self, full_name, **kw):
            seen.append(full_name)

        def check_activity(self, repos=None):
            return {}

        def finalize(self, name):
            return {"report_file": "", "github_calls": 0, "repos": []}

    monkeypatch.chdir(tmp_path)  # no local github2kg.toml
    monkeypatch.delenv("GITHUB2KG_CONFIG", raising=False)
    monkeypatch.setattr(github2kg.pipeline, "Pipeline", FakePipeline)
    assert main([cmd, "https://github.com/MouseLand/suite2p/tree/main",
                 "git@github.com:flatironinstitute/CaImAn.git"]) == 0
    assert seen == ["MouseLand/suite2p", "flatironinstitute/CaImAn"]
