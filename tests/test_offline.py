"""Offline tests: no network, no LLM. A fixture snapshot + a hand-written reading go
through grounding, the BKR record (validated against the copied schema), the graph
(vendored structsense converter), the time series and the SHACL gate."""
import copy
import json

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF

from github2kg import code_scan, config, deps, kg, record
from github2kg.domains import heuristic_classification
from github2kg.snapshot import RepoSnapshot, compose_source_text

BKR = "https://brainkb.org/resource/"
NER = "https://brainkb.org/ner/"
G2K = "https://brainkb.org/github2kg/"

README = """# spikekit

spikekit performs spike sorting of Neuropixels recordings from the mouse visual cortex.
It reads NWB files and writes sorted units. Install with:

    pip install spikekit

Tested on recordings from Mus musculus. It does not support tetrode data.
Example data: https://dandiarchive.org/dandiset/000409
"""
CODE = 'from dandi.dandiapi import DandiAPIClient\nclient.get_dandiset("000409")\nurl = "https://osf.io/abcde"\n'


def snapshot():
    cfg = config.load(None, {"store": {"dir": "/tmp/unused"}})
    s = RepoSnapshot(full_name="lab/spikekit", html_url="https://github.com/lab/spikekit",
                     api_url="https://api.github.com/repos/lab/spikekit", default_branch="main",
                     head_sha="a" * 40, head_commit_date="2026-11-01T10:00:00Z",
                     harvest_started_at="2026-12-07T00:00:00.000000Z", harvest_ended_at="2026-12-07T00:00:05.000000Z",
                     repo={"description": "Spike sorting for Neuropixels", "topics": ["neuroscience", "spike-sorting"],
                           "license": {"spdx_id": "MIT", "name": "MIT License"},
                           "owner": {"login": "lab", "type": "Organization", "html_url": "https://github.com/lab"},
                           "stargazers_count": 42, "forks_count": 3, "pushed_at": "2026-11-01T10:00:00Z",
                           "created_at": "2022-01-01T00:00:00Z"},
                     readme={"path": "README.md", "sha": "b" * 40, "text": README},
                     releases=[{"tag": "v1.0.0", "published_at": "2025-05-01T00:00:00Z"},
                               {"tag": "v0.9.0", "published_at": "2024-05-01T00:00:00Z"}],
                     languages={"Python": 1000})
    hits = code_scan.scan_text("spikekit/io.py", CODE, f"{s.html_url}/blob/{s.head_sha}")
    hits += code_scan.scan_text("README.md", README, f"{s.html_url}/blob/{s.head_sha}")
    from dataclasses import asdict
    s.dataset_hits = [asdict(h) for h in code_scan.merge_hits(hits, 10)]
    s.dependencies = [asdict(d) for d in deps.parse_manifest("requirements.txt", "numpy>=1.24\npynwb\n")]
    s.source_text, _ = compose_source_text(s, 60000)
    s.source_sha256 = "0" * 64
    return cfg, s


READING = {
    "is_research_code": True, "extracted_type": "tool",
    "description": "Spike sorting of Neuropixels recordings.",
    "is_neuroscience": True, "primary_domain": "neuroscience", "secondary_domains": [],
    "neuroscience_subdomains": ["spike_sorting", "electrophysiology"], "domain_confidence": 0.95,
    "domain_rationale": "It sorts spikes from Neuropixels recordings.",
    "domain_evidence": ["performs spike sorting of Neuropixels recordings", "a quote that is invented"],
    "entities": [
        {"text": "Mus musculus", "label": "Species", "role": "studied_subject", "confidence": 0.9, "quote": "Tested on recordings from Mus musculus"},
        {"text": "visual cortex", "label": "BrainRegion", "role": "studied_subject", "confidence": 0.8, "quote": "the mouse visual cortex"},
        {"text": "NWB", "label": "DataFormat", "role": "input_data", "confidence": 0.9, "quote": "It reads NWB files"},
        {"text": "Kilosort", "label": "Software", "role": "related", "confidence": 0.5, "quote": "Kilosort is great"},
    ],
    "scope_statement": "Neuropixels recordings from mouse visual cortex",
    "scope_quote": "spike sorting of Neuropixels recordings from the mouse visual cortex",
    "tasks": [{"label": "spike sorting", "quote": "performs spike sorting"}],
    "inputs": [{"name": "NWB files", "format": "NWB", "description": "", "quote": "It reads NWB files"}],
    "outputs": [{"name": "sorted units", "format": "", "description": "", "quote": "writes sorted units"}],
    "limitations": [{"statement": "No tetrode support", "quote": "It does not support tetrode data"}],
    "not_stated": [],
}
META = {"provider": "ollama", "model_requested": "m", "model_served": "m", "model_digest": "sha256:x",
        "requested_at": "2026-12-07T00:00:06.000000Z", "completed_at": "2026-12-07T00:00:09.000000Z",
        "prompt_sha256": "1" * 64, "prompt_version": "test", "temperature": 0.0, "usage": {"input_tokens": 10, "output_tokens": 5}}


def build():
    cfg, s = snapshot()
    reading = record.coerce_reading(copy.deepcopy(READING))
    domain = {k: reading[k] for k in ("is_neuroscience", "primary_domain", "secondary_domains",
                                       "neuroscience_subdomains", "domain_confidence", "domain_rationale")}
    gr = record.Grounder(s.source_text)
    domain.update(domain_evidence=[q for q in reading["domain_evidence"] if gr.has(q)], method="llm", keyword_score=5)
    rec, grounding = record.build_record(s, reading, META, domain)
    g = kg.build(cfg, s, rec, reading, META, domain, grounding, {})
    return cfg, s, rec, grounding, g, domain


def test_detectors_find_code_datasets():
    _, s = snapshot()
    keys = {h["key"] for h in s.dataset_hits}
    assert "dandi:dandi:000409" in keys and "osf:abcde" in keys
    dandi = next(h for h in s.dataset_hits if h["key"] == "dandi:dandi:000409")
    assert {l["path"] for l in dandi["locations"]} == {"spikekit/io.py", "README.md"}
    assert dandi["locations"][0]["permalink"].startswith("https://github.com/lab/spikekit/blob/" + "a" * 40)


def test_record_is_valid_bkr_and_grounded():
    _, _, rec, grounding, _, domain = build()
    assert record.validate_record(rec) == []
    assert domain["domain_evidence"] == ["performs spike sorting of Neuropixels recordings"]
    # entity whose quote is invented keeps its surface form only if the text has it
    assert "Kilosort" not in [e["text"] for e in grounding["entities"]]
    scope = rec["applicability"]["declared"][0]
    assert [c["label"] for c in scope["species"]] == ["Mus musculus"]
    assert rec["license"] == "https://spdx.org/licenses/MIT.html"
    assert [v["version"] for v in rec["versions"]] == ["v0.9.0", "v1.0.0"]


def test_graph_links_and_provenance():
    cfg, s, rec, _, g, _ = build()
    res = kg.resource_iri(cfg, s.full_name, s.name)
    assert (res, RDF.type, URIRef(BKR + "Resource")) in g
    # dataset used in code -> Requires, with a code-line mention
    rels = list(g.objects(res, URIRef(BKR + "hasRelation")))
    types = {str(g.value(r, URIRef(BKR + "relationType"))).rsplit("/", 1)[1] for r in rels}
    assert "Requires" in types
    assert any(g.objects(r, URIRef(BKR + "evidencedByMention")) for r in rels)
    assert list(g.objects(res, URIRef(G2K + "usesDataset")))
    # classified entities
    assert any(g.subjects(URIRef(NER + "classifiedAsClass"), URIRef(NER + "Species")))
    # domain with provenance
    dc = g.value(res, URIRef(G2K + "hasDomainClassification"))
    assert g.value(dc, URIRef(G2K + "primaryDomain")) == URIRef(kg.DOMAIN_NS + "neuroscience")
    assert g.value(dc, URIRef("http://www.w3.org/ns/prov#wasGeneratedBy")) is not None
    # dependencies
    assert len(list(g.objects(res, URIRef(BKR + "hasDependency")))) == 2


def test_time_series_is_idempotent_per_week():
    cfg, s, *_ = build()
    weekly = [{"week": 1730000000, "total": 4}, {"week": 1730604800, "total": 1}]
    head = {"sha": "a" * 40, "commit": {"committer": {"date": "2026-11-01T10:00:00Z"}}}
    g1 = kg.observation_graph(cfg, s.full_name, s.name, s.repo, head, 2, weekly, "2026-12-07T00:00:00.000000Z")
    g2 = kg.observation_graph(cfg, s.full_name, s.name, s.repo, head, 2, weekly, "2026-12-14T00:00:00.000000Z")
    week_obs = lambda g: {o for o in g.subjects(URIRef("http://www.w3.org/ns/sosa/observedProperty"),
                                                 URIRef(G2K + "property/commits_per_week"))}
    assert week_obs(g1) == week_obs(g2) and len(week_obs(g1)) == 2
    stars = lambda g: {o for o in g.subjects(URIRef("http://www.w3.org/ns/sosa/observedProperty"), URIRef(G2K + "property/stars"))}
    assert len(stars(g1 + g2)) == 2   # one per refresh: a series


def test_reobserved_weeks_stay_valid(tmp_path):
    """Two refreshes that both see the same completed weeks: each week stays one
    observation with one result time (the latest run's value), and the merged series
    passes the SHACL gate."""
    pytest.importorskip("pyshacl")
    from github2kg import validate
    from github2kg.store import Store
    SOSA = "http://www.w3.org/ns/sosa/"
    cfg, s, *_ = build()
    head = {"sha": "a" * 40, "commit": {"committer": {"date": "2026-11-01T10:00:00Z"}}}
    store = Store(tmp_path / "kg")
    store.append_observations(s.full_name, kg.observation_graph(
        cfg, s.full_name, s.name, s.repo, head, 2, [{"week": 1730000000, "total": 4}, {"week": 1730604800, "total": 1}],
        "2026-12-07T00:00:00.000000Z"))
    store.append_observations(s.full_name, kg.observation_graph(
        cfg, s.full_name, s.name, s.repo, head, 2, [{"week": 1730000000, "total": 4}, {"week": 1730604800, "total": 3}],
        "2026-12-14T00:00:00.000000Z"))
    p = store.repo_dir(s.full_name) / "observations.ttl"
    g = Graph().parse(p, format="turtle")
    weeks = set(g.subjects(URIRef(SOSA + "observedProperty"), URIRef(G2K + "property/commits_per_week")))
    assert len(weeks) == 2
    for o in weeks:
        times = [t.toPython().isoformat() for t in g.objects(o, URIRef(SOSA + "resultTime"))]
        assert times == ["2026-12-14T00:00:00+00:00"]
        assert len(set(g.objects(o, URIRef(BKR + "observationValue")))) == 1
    assert {int(v) for o in weeks for v in g.objects(o, URIRef(BKR + "observationValue"))} == {4, 3}
    stars = set(g.subjects(URIRef(SOSA + "observedProperty"), URIRef(G2K + "property/stars")))
    assert len(stars) == 2   # per-run observations still accumulate into a series
    rep = validate.validate(p)
    assert rep["ok"], rep["violations"][:5]


def test_run_without_weekly_stats_keeps_stored_weeks(tmp_path):
    """GitHub often answers the weekly stats endpoint with nothing: such a run adds its
    per-run observations and leaves the weeks already stored untouched."""
    pytest.importorskip("pyshacl")
    from github2kg import validate
    from github2kg.store import Store
    SOSA = "http://www.w3.org/ns/sosa/"
    cfg, s, *_ = build()
    head = {"sha": "a" * 40, "commit": {"committer": {"date": "2026-11-01T10:00:00Z"}}}
    store = Store(tmp_path / "kg")
    store.append_observations(s.full_name, kg.observation_graph(
        cfg, s.full_name, s.name, s.repo, head, 2, [{"week": 1730000000, "total": 4}, {"week": 1730604800, "total": 1}],
        "2026-12-07T00:00:00.000000Z"))
    store.append_observations(s.full_name, kg.observation_graph(
        cfg, s.full_name, s.name, s.repo, head, 2, [], "2026-12-14T00:00:00.000000Z"))
    p = store.repo_dir(s.full_name) / "observations.ttl"
    g = Graph().parse(p, format="turtle")
    weeks = set(g.subjects(URIRef(SOSA + "observedProperty"), URIRef(G2K + "property/commits_per_week")))
    assert len(weeks) == 2
    for o in weeks:
        times = [t.toPython().isoformat() for t in g.objects(o, URIRef(SOSA + "resultTime"))]
        assert times == ["2026-12-07T00:00:00+00:00"]
    assert {int(v) for o in weeks for v in g.objects(o, URIRef(BKR + "observationValue"))} == {4, 1}
    assert len(set(g.subjects(URIRef(SOSA + "observedProperty"), URIRef(G2K + "property/stars")))) == 2
    rep = validate.validate(p)
    assert rep["ok"], rep["violations"][:5]


def test_shacl_gate(tmp_path):
    pytest.importorskip("pyshacl")
    from github2kg import validate
    _, _, _, _, g, _ = build()
    g += kg.domain_scheme()
    p = tmp_path / "kg.ttl"
    p.write_text(g.serialize(format="turtle"))
    rep = validate.validate(p)
    assert rep["ok"], rep["violations"][:5]


def test_heuristic():
    assert heuristic_classification("spike sorting of Neuropixels electrophysiology")["is_neuroscience"]
    assert not heuristic_classification("a web framework for building REST APIs")["is_neuroscience"]


def test_no_llm_path_is_valid(tmp_path):
    cfg, s = snapshot()
    heur = heuristic_classification(s.source_text)
    domain = {**heur, "secondary_domains": [], "domain_evidence": [], "method": "keyword_heuristic"}
    rec, grounding = record.build_record(s, None, None, domain)
    assert record.validate_record(rec) == []
    assert "applicability" in rec["not_found_fields"]
    g = kg.build(cfg, s, rec, None, None, domain, grounding, {})
    assert heur["is_neuroscience"] and "spike_sorting" in heur["neuroscience_subdomains"]
    pytest.importorskip("pyshacl")
    from github2kg import validate
    g += kg.domain_scheme()
    p = tmp_path / "kg.ttl"
    p.write_text(g.serialize(format="turtle"))
    rep = validate.validate(p)
    assert rep["ok"], rep["violations"][:5]
    assert any(f["shape"] == "ScopedResourceShape" for f in rep["findings"])   # declared absence = finding


def _reread_cfg(tmp_path, keep):
    return config.load(None, {"store": {"dir": str(tmp_path / "kg"), "keep_snapshots": keep},
                              "llm": {"provider": "none"}, "mapping": {"ols": False}})


def test_reread_uses_a_kept_snapshot_without_harvesting(tmp_path, monkeypatch):
    """With keep_snapshots, a stored snapshot is read again offline (no GitHub call)
    and the repository lands in the graph; the snapshot is kept for the next reread."""
    from github2kg.github import GitHub
    from github2kg.pipeline import Pipeline

    def no_network(*a, **k):
        raise AssertionError("reread must not call GitHub")
    monkeypatch.setattr(GitHub, "_request", no_network)
    cfg = _reread_cfg(tmp_path, True)
    _, s = snapshot()
    p = Pipeline(cfg)
    p.store.save_snapshot(s)
    out = p.reread("lab/spikekit")
    assert out["status"] == "in_kg" and out["reread"] is True
    assert p.store.known("lab/spikekit")["head_sha"] == s.head_sha
    assert (p.store.snapshot_dir(s.full_name, s.head_sha) / "snapshot.json").exists()
    assert not p.gh.log     # nothing was fetched from GitHub


@pytest.mark.parametrize("keep_flag", [False, True])
def test_reread_keeps_the_snapshot_for_the_next_reread(tmp_path, keep_flag):
    """A snapshot that exists was kept on purpose: rereading it without --keep-snapshots
    must not delete it, and the graph must record it as stored, not as discarded."""
    from github2kg.pipeline import Pipeline
    _, s = snapshot()
    Pipeline(_reread_cfg(tmp_path, True)).store.save_snapshot(s)
    p = Pipeline(_reread_cfg(tmp_path, keep_flag))
    assert p.reread("lab/spikekit")["status"] == "in_kg"
    assert p.reread("lab/spikekit")["status"] == "in_kg"     # a second reread still finds it
    assert (p.store.snapshot_dir(s.full_name, s.head_sha) / "snapshot.json").exists()
    g = p.store.extraction_graph(s.full_name)
    assert list(g.objects(None, URIRef(G2K + "storedAt")))
    assert not any("not retained" in str(o) for o in g.objects())
    assert p.cfg["store"]["keep_snapshots"] is keep_flag      # the setting is restored afterward


def test_reread_without_a_kept_snapshot_says_how_to_get_one(tmp_path):
    from github2kg.pipeline import Pipeline
    p = Pipeline(_reread_cfg(tmp_path, False))
    with pytest.raises(SystemExit) as e:
        p.reread("lab/spikekit")
    assert "--keep-snapshots" in str(e.value)


def test_keep_snapshots_flag_sets_the_store_option():
    import argparse
    from github2kg.cli import _overrides
    assert _overrides(argparse.Namespace(keep_snapshots=True))["store"]["keep_snapshots"] is True
    assert "store" not in _overrides(argparse.Namespace(keep_snapshots=False))


def _host_pipeline(tmp_path, monkeypatch, keep):
    """A host-mode pipeline whose GitHub client and harvest return the fixture snapshot."""
    import github2kg.pipeline as pl
    cfg = config.load(None, {"store": {"dir": str(tmp_path / "kg"), "keep_snapshots": keep},
                             "llm": {"provider": "host"}, "mapping": {"ols": False}})
    p = pl.Pipeline(cfg)
    current = {}

    def at(sha):
        _, s = snapshot()
        s.head_sha = sha
        s.repo = {**s.repo, "full_name": s.full_name, "name": "spikekit", "default_branch": "main"}
        current["s"] = s
        return s

    from github2kg.github import GitHub

    def no_network(*a, **k):
        raise AssertionError("host-mode tests must not call GitHub")
    monkeypatch.setattr(GitHub, "_request", no_network)
    p.gh.repo = lambda name: current["s"].repo
    p.gh.commit = lambda name, ref: {"sha": current["s"].head_sha, "commit": {}}
    p.gh.commit_activity = lambda name: []
    monkeypatch.setattr(pl, "harvest", lambda gh, name, cfg, ref=None: current["s"])
    return p, at


def _write_reading(p, model):
    d = p.store.host_dir("lab/spikekit")
    (d / "reading.json").write_text(json.dumps(READING))
    (d / "reading.meta.json").write_text(json.dumps({"reader_model": model}))
    return d


def test_host_mode_keeps_the_snapshot_through_ingest_for_a_later_reread(tmp_path, monkeypatch):
    """scan/prepare with --keep-snapshots, then `ingest` without it: the snapshot stays (so
    reread works), the host bundle is removed, and the graph records where the text is."""
    p, at = _host_pipeline(tmp_path, monkeypatch, keep=True)
    s = at("a" * 40)
    assert p.process("lab/spikekit", explicit=True, force=True)["status"] == "pending_host"
    _write_reading(p, "model-A")

    p2 = Pipeline_without_keep(tmp_path)                      # a later `github2kg ingest`, no flag
    out = p2.ingest_host("lab/spikekit", str(p2.store.host_dir("lab/spikekit") / "reading.json"), "x", explicit=None)
    assert out["status"] == "in_kg"
    assert (p2.store.snapshot_dir(s.full_name, s.head_sha) / "snapshot.json").exists()
    assert not p2.store.host_dir("lab/spikekit").exists()
    stored = [str(o) for o in p2.store.extraction_graph(s.full_name).objects(None, URIRef(G2K + "storedAt"))]
    assert stored and (p2.store.root / stored[0]).exists()
    assert p2.reread("lab/spikekit")["status"] == "in_kg"


def Pipeline_without_keep(tmp_path):
    from github2kg.pipeline import Pipeline
    return Pipeline(config.load(None, {"store": {"dir": str(tmp_path / "kg"), "keep_snapshots": False},
                                       "llm": {"provider": "none"}, "mapping": {"ols": False}}))


@pytest.mark.parametrize("keep", [False, True])
def test_a_reading_is_never_ingested_for_a_later_commit(tmp_path, monkeypatch, keep):
    """Prepare and ingest at commit A, then the head moves and the repository is prepared
    again at commit B: the bundle must not still hold A's reading (with or without kept
    snapshots), so `pending` lists it and `ingest --all` does not pick it up."""
    p, at = _host_pipeline(tmp_path, monkeypatch, keep=keep)
    at("a" * 40)
    p.process("lab/spikekit", explicit=True, force=True)
    d = _write_reading(p, "model-A")
    assert p.ingest_host("lab/spikekit", str(d / "reading.json"), "x")["status"] == "in_kg"

    at("b" * 40)
    assert p.process("lab/spikekit", explicit=True, force=True)["status"] == "pending_host"
    d = p.store.host_dir("lab/spikekit")
    assert json.loads((d / "snapshot.ref.json").read_text())["sha"] == "b" * 40
    for name in ("reading.json", "reading.meta.json", "reading.checks.jsonl"):
        assert not (d / name).exists(), name
    assert [f for f, b in p.pending_bundles() if not (b / "reading.json").exists()] == ["lab/spikekit"]


def test_preparing_the_same_commit_again_keeps_its_reading(tmp_path, monkeypatch):
    p, at = _host_pipeline(tmp_path, monkeypatch, keep=False)
    at("a" * 40)
    p.process("lab/spikekit", explicit=True, force=True)
    d = _write_reading(p, "model-A")
    p.process("lab/spikekit", explicit=True, force=True)     # e.g. `prepare` run twice
    assert (d / "reading.json").exists()


def test_reread_of_a_pending_repository_removes_its_bundle(tmp_path, monkeypatch):
    p, at = _host_pipeline(tmp_path, monkeypatch, keep=False)
    at("a" * 40)
    p.process("lab/spikekit", explicit=True, force=True)
    _write_reading(p, "half-written")
    p2 = Pipeline_without_keep(tmp_path)
    assert p2.reread("lab/spikekit")["status"] == "in_kg"
    assert not p2.store.host_dir("lab/spikekit").exists()
    assert p2.pending_bundles() == []


def test_stored_at_matches_the_lowercased_snapshot_directory():
    cfg, s, rec, grounding, _, domain = build()
    s.full_name = "Lab/SpikeKit"
    cfg = {**cfg, "store": {**cfg["store"], "keep_snapshots": True}}
    g = kg.build(cfg, s, rec, record.coerce_reading(copy.deepcopy(READING)), META, domain, grounding, {})
    stored = [str(o) for o in g.objects(None, URIRef(G2K + "storedAt"))]
    assert stored == [f"snapshots/lab__spikekit/{s.head_sha}/source.txt"]


def test_reread_refuses_while_a_newer_commit_waits_for_a_host_reading(tmp_path, monkeypatch):
    """In the graph at A, B prepared and its reading half written: a reread must not read A
    and discard B's bundle and pending state."""
    p, at = _host_pipeline(tmp_path, monkeypatch, keep=True)
    at("a" * 40)
    p.process("lab/spikekit", explicit=True, force=True)
    d = _write_reading(p, "model-A")
    assert p.ingest_host("lab/spikekit", str(d / "reading.json"), "x")["status"] == "in_kg"
    at("b" * 40)
    p.process("lab/spikekit", explicit=True, force=True)
    d = _write_reading(p, "model-B")

    p2 = Pipeline_without_keep(tmp_path)
    with pytest.raises(SystemExit) as e:
        p2.reread("lab/spikekit")
    msg = str(e.value)
    assert "waiting for a host reading" in msg
    assert "github2kg ingest lab/spikekit" in msg and "github2kg add lab/spikekit --force" in msg
    assert "delete" not in msg
    assert (d / "reading.json").exists()
    st = p2.store.known("lab/spikekit")
    assert st["status"] == "pending_host" and st["pending_sha"] == "b" * 40
    assert [f for f, _ in p2.pending_bundles()] == ["lab/spikekit"]


@pytest.mark.parametrize("damage", ["", "{not json", "[]"])
def test_prepare_recovers_from_a_damaged_bundle_ref(tmp_path, monkeypatch, damage):
    p, at = _host_pipeline(tmp_path, monkeypatch, keep=False)
    at("a" * 40)
    p.process("lab/spikekit", explicit=True, force=True)
    d = _write_reading(p, "model-A")
    (d / "snapshot.ref.json").write_text(damage)
    assert p.process("lab/spikekit", explicit=True, force=True)["status"] == "pending_host"
    assert json.loads((d / "snapshot.ref.json").read_text())["sha"] == "a" * 40
    assert not (d / "reading.json").exists()     # cannot tell which commit it was for


def test_preparing_the_same_commit_without_the_option_keeps_the_snapshot(tmp_path, monkeypatch):
    """full_scan.sh harvests with --keep-snapshots; the agent then runs `prepare` again
    without it (as the host-mode steps show): ingest must still keep the snapshot."""
    p, at = _host_pipeline(tmp_path, monkeypatch, keep=True)
    s = at("a" * 40)
    p.process("lab/spikekit", explicit=True, force=True)
    p_no, at_no = _host_pipeline(tmp_path, monkeypatch, keep=False)
    at_no("a" * 40)
    p_no.process("lab/spikekit", explicit=True, force=True)
    d = _write_reading(p_no, "model-A")
    assert p_no.ingest_host("lab/spikekit", str(d / "reading.json"), "x")["status"] == "in_kg"
    assert (p_no.store.snapshot_dir(s.full_name, s.head_sha) / "snapshot.json").exists()
    at_no("c" * 40)                                                  # a new commit without the option
    p_no.process("lab/spikekit", explicit=True, force=True)
    assert p_no.store.known("lab/spikekit")["keep_snapshot"] is False


def test_reread_refuses_in_host_mode_and_changes_nothing(tmp_path, monkeypatch):
    """With provider host, reread has no reader: it must not rebuild the record from keyword
    heuristics over the agent's reading, nor touch a pending bundle."""
    p, at = _host_pipeline(tmp_path, monkeypatch, keep=True)
    at("a" * 40)
    p.process("lab/spikekit", explicit=True, force=True)
    d = _write_reading(p, "model-A")
    assert p.ingest_host("lab/spikekit", str(d / "reading.json"), "x")["status"] == "in_kg"
    graph_before = (p.store.repo_dir("lab/spikekit") / "extraction.ttl").read_text()
    state_before = json.dumps(p.store.known("lab/spikekit"), sort_keys=True)
    with pytest.raises(SystemExit) as e:
        p.reread("lab/spikekit")                       # p is a host-mode pipeline
    assert "--provider" in str(e.value)
    assert (p.store.repo_dir("lab/spikekit") / "extraction.ttl").read_text() == graph_before
    assert json.dumps(p.store.known("lab/spikekit"), sort_keys=True) == state_before
    assert p.store.known("lab/spikekit")["domain_method"] == "host_llm"
