"""On-disk store: one directory, plain files, safe to commit to git.

    <store>/
      state.json                         per-repository state (head SHA, domain, status, times)
      kg.ttl                             the combined knowledge graph: current snapshots + all
                                         observations and activity checks (rebuilt after each run)
      kg.trig                            the same plus every superseded snapshot, one named graph
                                         each, annotated with its commit and time (temporal analysis)
      activity_runs.ttl                  every activity-check run (append-only)
      repos/<owner>__<name>/
        extraction.ttl                   the BKR graph of the latest snapshot
        activity.ttl                     every activity check of this repository (append-only)
        observations.ttl                 dated observations at every refresh (time series; per-run values
                                         accumulate, a week's commit total is replaced when re-observed)
        record.json  reading.json  llm_meta.json  grounding.json
        history/<sha>.ttl                graphs of earlier snapshots (kept, never deleted)
      snapshots/<owner>__<name>/<sha>/source.txt, snapshot.json
      host/<owner>__<name>/              bundles for provider=host (prepare / ingest)
      runs/<time>.json                   one report per command run
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from github2kg.github import now_iso

SOSA_OBSERVATION = URIRef("http://www.w3.org/ns/sosa/Observation")


def slug(full_name: str) -> str:
    return full_name.replace("/", "__")


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


class Store:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"repos": {}}

    # ----------------------------------------------------------------- state
    def save_state(self):
        self.state["updated_at"] = now_iso()
        atomic_write(self.state_path, json.dumps(self.state, indent=2, sort_keys=True))

    def repo_state(self, full_name: str) -> dict:
        key = full_name.lower()
        return self.state["repos"].setdefault(key, {"full_name": full_name})

    def known(self, full_name: str) -> Optional[dict]:
        return self.state["repos"].get(full_name.lower())

    def tracked(self) -> list[str]:
        """Repositories in the graph (status 'in_kg')."""
        return sorted(v["full_name"] for v in self.state["repos"].values() if v.get("status") == "in_kg")

    # ----------------------------------------------------------------- paths
    def repo_dir(self, full_name: str) -> Path:
        return self.root / "repos" / slug(full_name.lower())

    def snapshot_dir(self, full_name: str, sha: str) -> Path:
        return self.root / "snapshots" / slug(full_name.lower()) / sha

    def drop_snapshot(self, full_name: str, sha: str):
        """Delete the stored snapshot text (when it is not kept). The graph keeps the text's
        sha256 and the commit, which pin exactly what was read."""
        d = self.snapshot_dir(full_name, sha)
        shutil.rmtree(d, ignore_errors=True)
        try:
            d.parent.rmdir()
        except OSError:
            pass

    def drop_host_bundle(self, full_name: str):
        """Delete the host-mode bundle (prompts, reading.json and its checks). Done whenever a
        repository is finished, kept snapshots or not: a reading belongs to one snapshot and
        must never be picked up again for a later commit."""
        shutil.rmtree(self.host_dir(full_name), ignore_errors=True)

    def host_dir(self, full_name: str) -> Path:
        return self.root / "host" / slug(full_name.lower())

    # ------------------------------------------------------------- snapshots
    def save_snapshot(self, s) -> Path:
        d = self.snapshot_dir(s.full_name, s.head_sha)
        atomic_write(d / "source.txt", s.source_text)
        atomic_write(d / "snapshot.json", json.dumps(s.to_json(), indent=1))
        return d

    def load_snapshot(self, full_name: str, sha: str):
        from github2kg.snapshot import RepoSnapshot
        return RepoSnapshot.from_json(json.loads((self.snapshot_dir(full_name, sha) / "snapshot.json").read_text()))

    # ---------------------------------------------------------------- graphs
    def save_extraction(self, full_name: str, g: Graph, sha: str, files: dict) -> Optional[str]:
        """Write the new extraction graph; move the previous one to history. Returns the
        SHA of the superseded snapshot, if any."""
        d = self.repo_dir(full_name)
        d.mkdir(parents=True, exist_ok=True)
        prev_sha = self.known(full_name) and self.known(full_name).get("head_sha")
        cur = d / "extraction.ttl"
        superseded = None
        if cur.exists() and prev_sha and prev_sha != sha:
            (d / "history").mkdir(exist_ok=True)
            shutil.copy2(cur, d / "history" / f"{prev_sha}.ttl")
            prev_state = self.known(full_name) or {}
            atomic_write(d / "history" / f"{prev_sha}.json", json.dumps({
                "head_sha": prev_sha, "extracted_at": prev_state.get("extracted_at"),
                "superseded_at": now_iso(), "domain": prev_state.get("domain")}, indent=2))
            superseded = prev_sha
        atomic_write(cur, g.serialize(format="turtle"))
        for name, obj in files.items():
            atomic_write(d / name, json.dumps(obj, indent=2, ensure_ascii=False))
        return superseded

    def activity_graph(self, full_name: str) -> Graph:
        p = self.repo_dir(full_name) / "activity.ttl"
        g = Graph()
        if p.exists():
            g.parse(p, format="turtle")
        return g

    def save_activity(self, full_name: str, g: Graph):
        atomic_write(self.repo_dir(full_name) / "activity.ttl", g.serialize(format="turtle"))

    def append_observations(self, full_name: str, g: Graph):
        """Add one run's observations to the repository's series.

        Most observations are new nodes at every run (their IRI includes the run time).
        A weekly commit total keeps one IRI per week, so re-observing that week replaces
        the stored node (value, result time, generating run) instead of piling a second
        result time onto it: the latest observation of a week wins."""
        p = self.repo_dir(full_name) / "observations.ttl"
        if p.exists():
            old = Graph().parse(p, format="turtle")
            for o in set(g.subjects(RDF.type, SOSA_OBSERVATION)):
                old.remove((o, None, None))
            old += g
            g = old
        atomic_write(p, g.serialize(format="turtle"))

    def append_runs(self, g: Graph):
        p = self.root / "activity_runs.ttl"
        if p.exists():
            g.parse(p, format="turtle")
        atomic_write(p, g.serialize(format="turtle"))

    def extraction_graph(self, full_name: str) -> Graph:
        g = Graph()
        p = self.repo_dir(full_name) / "extraction.ttl"
        if p.exists():
            g.parse(p, format="turtle")
        return g

    PER_REPO = ("extraction.ttl", "activity.ttl", "observations.ttl")

    def rebuild_kg(self, extra: Optional[Graph] = None) -> Path:
        """kg.ttl (current state + full time series) and kg.trig (named graphs, history too)."""
        from rdflib import Dataset, Literal, Namespace, URIRef
        from rdflib.namespace import RDF, XSD
        from github2kg.kg import bind, domain_scheme
        PROV = Namespace("http://www.w3.org/ns/prov#")
        G2K = Namespace("https://brainkb.org/github2kg/")
        GR = "https://brainkb.org/github2kg/graph/"
        g = domain_scheme()
        bind(g)
        ds = Dataset()
        bind(ds)
        meta = ds.default_context

        def named(iri: str, path: Path, kind: str, repo: Optional[str] = None, sha: Optional[str] = None,
                  at: Optional[str] = None):
            ng = ds.graph(URIRef(iri))
            ng.parse(path, format="turtle")
            n = URIRef(iri)
            meta.add((n, RDF.type, PROV.Entity))
            meta.add((n, G2K.graphKind, Literal(kind)))
            if repo:
                meta.add((n, G2K.repositoryFullName, Literal(repo)))
            if sha:
                meta.add((n, G2K.commitSha, Literal(sha)))
            if at:
                meta.add((n, PROV.generatedAtTime, Literal(at, datatype=XSD.dateTime)))

        sch = ds.graph(URIRef(GR + "domain-scheme"))
        sch += domain_scheme()
        for full in self.tracked():
            st = self.known(full) or {}
            d = self.repo_dir(full)
            s = slug(full.lower())
            for name in self.PER_REPO:
                if (d / name).exists():
                    g.parse(d / name, format="turtle")
                    kind = name.split(".")[0]
                    named(f"{GR}{s}/{'snapshot/' + st.get('head_sha', '') if kind == 'extraction' else kind}",
                          d / name, "current_snapshot" if kind == "extraction" else kind, full,
                          st.get("head_sha") if kind == "extraction" else None,
                          st.get("extracted_at") if kind == "extraction" else None)
            for h in sorted((d / "history").glob("*.ttl")) if (d / "history").exists() else []:
                hm = h.with_suffix(".json")
                when = json.loads(hm.read_text()).get("extracted_at") if hm.exists() else None
                named(f"{GR}{s}/snapshot/{h.stem}", h, "superseded_snapshot", full, h.stem, when)
        runs = self.root / "activity_runs.ttl"
        if runs.exists():
            g.parse(runs, format="turtle")
            named(GR + "activity-runs", runs, "activity_runs")
        if extra is not None:
            g += extra
        from github2kg.kg import add_labels
        add_labels(g)
        out = self.root / "kg.ttl"
        atomic_write(out, g.serialize(format="turtle"))
        atomic_write(self.root / "kg.trig", ds.serialize(format="trig"))
        return out

    def write_report(self, name: str, report: dict) -> Path:
        p = self.root / "runs" / f"{now_iso().replace(':', '').replace('.', '_')}-{name}.json"
        atomic_write(p, json.dumps(report, indent=2, default=str))
        return p
