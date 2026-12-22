"""The steps, end to end: discover -> harvest -> prefilter -> read (LLM) -> ground ->
BKR record -> graph -> activity check -> store; and refresh / watch over time."""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from typing import Iterable, Optional

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF

from github2kg import config as config_mod, kg, ols, record as record_mod
from github2kg.domains import heuristic_classification
from github2kg.github import GitHub, GitHubError, now_iso
from github2kg.llm import HostModeRequired, LLMError, get_provider, read_with_retries
from github2kg.llm.reading import PROMPT_VERSION, READING_SCHEMA, SYSTEM_PROMPT, USER_TEMPLATE
from github2kg.snapshot import RepoSnapshot, harvest
from github2kg.store import Store, atomic_write
from github2kg.vendor import resource_activity as ra


def log(msg: str):
    print(msg, file=sys.stderr, flush=True)


class Pipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.store = Store(cfg["store"]["dir"])
        token = config_mod.github_token(cfg)
        if token:   # the vendored activity checker reads only GITHUB_TOKEN / GH_TOKEN
            import os
            if not os.environ.get("GITHUB_TOKEN"):   # unset or empty; a set value is kept
                os.environ["GITHUB_TOKEN"] = token
        self.gh = GitHub(token=token, timeout=int(cfg["github"]["timeout"]))
        self.provider = get_provider(cfg)
        self.report: dict = {"started_at": now_iso(), "provider": self.provider.describe(), "repos": []}

    # ------------------------------------------------------------ discovery
    def discover(self, queries: Optional[list[str]] = None, owners: Iterable[str] = (),
                 max_per_query: Optional[int] = None) -> list[str]:
        gcfg = self.cfg["github"]
        quals = []
        if gcfg.get("min_stars"):
            quals.append(f"stars:>={int(gcfg['min_stars'])}")
        if not gcfg.get("include_forks"):
            quals.append("fork:false")
        if gcfg.get("pushed_after"):
            quals.append(f"pushed:>={gcfg['pushed_after']}")
        found: dict[str, dict] = {}
        for q in (queries if queries is not None else gcfg["queries"]):
            full_q = " ".join([q] + quals)
            n = 0
            try:
                for it in self.gh.search_repositories(full_q, int(max_per_query or gcfg["max_results_per_query"])):
                    found.setdefault(it["full_name"].lower(), it)
                    n += 1
            except GitHubError as e:
                log(f"search {full_q!r}: {e}")
            log(f"search {full_q!r}: {n} repositories")
        for owner in owners:
            for it in self.gh.owner_repositories(owner):
                if not it.get("fork") or gcfg.get("include_forks"):
                    found.setdefault(it["full_name"].lower(), it)
        return [v["full_name"] for v in found.values()]

    # ------------------------------------------------------------- one repo
    def process(self, full_name: str, explicit: bool = False, force: bool = False) -> dict:
        try:
            return self._process(full_name, explicit, force)
        except Exception as e:  # one repository must not stop a scan or a refresh
            return self._done(full_name, {"repo": full_name, "status": "error", "error": f"{type(e).__name__}: {e}"})

    def observe(self, full_name: str, repo: dict, head: dict, n_releases: Optional[int] = None):
        """Append a dated set of observations (time series) for a repository in the graph."""
        st = self.store.known(full_name) or {}
        if st.get("status") != "in_kg":
            return
        weekly = self.gh.commit_activity(full_name)
        g = kg.observation_graph(self.cfg, full_name, st.get("name") or repo["name"], repo, head,
                                 n_releases if n_releases is not None else st.get("release_count"),
                                 weekly, now_iso())
        self.store.append_observations(full_name, g)
        rs = self.store.repo_state(full_name)
        rs.update(observed_at=now_iso(), stars=repo.get("stargazers_count"), pushed_at=repo.get("pushed_at"))

    def _process(self, full_name: str, explicit: bool = False, force: bool = False) -> dict:
        st_known = self.store.known(full_name) or {}
        out = {"repo": full_name}
        try:
            repo = self.gh.repo(full_name)
            full_name = repo["full_name"]
            head_commit = self.gh.commit(full_name, repo.get("default_branch") or "main")
            head = head_commit["sha"]
        except GitHubError as e:
            out.update(status="error", error=str(e))
            if e.status == 404 and st_known.get("status") == "in_kg":
                out["note"] = "repository no longer found; kept in the graph, the activity check records it"
            return self._done(full_name, out)
        if not force and st_known.get("head_sha") == head and st_known.get("status") in ("in_kg", "not_neuroscience", "below_prefilter"):
            self.observe(full_name, repo, head_commit)
            out.update(status="unchanged", head_sha=head)
            return self._done(full_name, out, touch=False)

        s = harvest(self.gh, full_name, self.cfg, ref=head)
        self.store.save_snapshot(s)
        # Whether this harvest keeps its snapshot sticks to the repository, so a later `ingest`
        # (host mode) keeps it too without --keep-snapshots. Harvesting the same commit again
        # (e.g. `prepare` run again without the option) does not undo it; a new commit does.
        st = self.store.repo_state(full_name)
        keep = bool(self.cfg["store"].get("keep_snapshots")) or st.get("keep_snapshot_sha") == s.head_sha
        st.update(keep_snapshot=keep, keep_snapshot_sha=s.head_sha if keep else None)
        heur = heuristic_classification(s.source_text)
        out.update(head_sha=s.head_sha, keyword_score=heur["keyword_score"])
        if not explicit and heur["keyword_score"] < int(self.cfg["classify"]["prefilter_min_score"]):
            st = self.store.repo_state(full_name)
            st.update(status="below_prefilter", head_sha=s.head_sha, checked_at=now_iso(),
                      keyword_score=heur["keyword_score"])
            out["status"] = "below_prefilter"
            self._drop(s)
            return self._done(full_name, out, touch=False)

        try:
            reading, meta = self.read(s)
        except HostModeRequired:
            if self.provider.name == "host":
                path = self.prepare_host(s)
                out.update(status="pending_host", bundle=str(path))
                st = self.store.repo_state(full_name)
                st.update(status="pending_host", pending_sha=s.head_sha, pending_explicit=explicit)
                return self._done(full_name, out, touch=False)
            reading, meta = None, None
        except LLMError as e:
            out.update(status="error", error=f"LLM: {e}")
            return self._done(full_name, out)
        out = self.finish(s, reading, meta, heur, explicit, out)
        if out.get("status") == "in_kg":
            self.observe(full_name, repo, head_commit, len(s.releases))
        return out

    def reread(self, full_name: str, sha: Optional[str] = None) -> dict:
        """Read the stored snapshot again (another model, a new prompt) without harvesting."""
        if self.provider.name == "host":
            # host mode has no reader to call here: the record would fall back to keyword
            # heuristics and overwrite the agent's reading in the graph
            raise SystemExit("reread needs an LLM provider: pass --provider ollama, openai or anthropic "
                             "(or none for keyword heuristics). To read the repository yourself again, "
                             f"`github2kg prepare {full_name}` harvests it and writes a new bundle.")
        st = self.store.known(full_name) or {}
        pending = st.get("pending_sha") if st.get("status") == "pending_host" else None
        if pending and (sha or st.get("head_sha") or pending) != pending:
            raise SystemExit(f"{full_name} has commit {pending[:12]} waiting for a host reading "
                             f"(see `github2kg pending`): rereading the older commit would discard it. "
                             f"Write that reading and run `github2kg ingest {full_name}`, or run "
                             f"`github2kg add {full_name} --force --provider <provider>` to harvest and read "
                             f"the latest commit instead.")
        sha = sha or st.get("head_sha") or st.get("pending_sha")
        if not sha:
            snaps = sorted((self.store.root / "snapshots" / full_name.lower().replace("/", "__")).glob("*/snapshot.json"),
                           key=lambda p: p.stat().st_mtime)
            sha = snaps[-1].parent.name if snaps else None
        if not sha or not (self.store.snapshot_dir(full_name, sha) / "snapshot.json").exists():
            raise SystemExit(f"no stored snapshot of {full_name}: snapshots are kept only with --keep-snapshots "
                             f"(store.keep_snapshots = true) when the repository is harvested. Use "
                             f"`github2kg add {full_name} --force --keep-snapshots` to harvest and read it again "
                             f"and keep the snapshot for later rereads")
        s = self.store.load_snapshot(full_name, sha)
        heur = heuristic_classification(s.source_text)
        out = {"repo": s.full_name, "head_sha": sha, "keyword_score": heur["keyword_score"], "reread": True}
        try:
            reading, meta = self.read(s)
        except HostModeRequired:
            reading, meta = None, None
        except LLMError as e:
            out.update(status="error", error=f"LLM: {e}")
            return self._done(s.full_name, out)
        # a reread keeps the snapshot it read, so it can be read again, and the graph records
        # it as stored, whatever store.keep_snapshots says for new harvests
        return self.finish(s, reading, meta, heur, True, out, keep_snapshot=True)

    def read(self, s: RepoSnapshot) -> tuple[dict, dict]:
        user = USER_TEMPLATE.format(sha=s.head_sha, text=s.source_text)
        reading, meta = read_with_retries(
            self.provider, SYSTEM_PROMPT, user, READING_SCHEMA,
            lambda r: record_mod.validate_reading(record_mod.coerce_reading(r)),
            int(self.cfg["llm"].get("retries", 1)))
        meta["prompt_version"] = PROMPT_VERSION
        return record_mod.coerce_reading(reading), meta

    def finish(self, s: RepoSnapshot, reading: Optional[dict], meta: Optional[dict], heur: dict,
               explicit: bool, out: dict, keep_snapshot: Optional[bool] = None) -> dict:
        full_name = s.full_name
        keep = self._keeps(s) if keep_snapshot is None else keep_snapshot
        g = record_mod.Grounder(s.source_text)
        if reading:
            domain = {k: reading[k] for k in ("is_neuroscience", "primary_domain", "secondary_domains",
                                               "neuroscience_subdomains", "domain_confidence", "domain_rationale")}
            domain["domain_evidence"] = [q for q in reading.get("domain_evidence") or [] if g.has(q)]
            domain["method"] = "host_llm" if (meta or {}).get("provider") == "host" else "llm"
            if domain["is_neuroscience"] and domain["primary_domain"] != "neuroscience" and "neuroscience" not in domain["secondary_domains"]:
                domain["secondary_domains"] = domain["secondary_domains"] + ["neuroscience"]
            if not domain["is_neuroscience"]:
                domain["neuroscience_subdomains"] = []
        else:
            domain = {**heur, "secondary_domains": [], "domain_evidence": [], "method": "keyword_heuristic"}
        domain["keyword_score"] = heur["keyword_score"]
        out.update(domain=domain["primary_domain"], is_neuroscience=domain["is_neuroscience"],
                   subdomains=domain["neuroscience_subdomains"])

        st = self.store.repo_state(full_name)
        if not domain["is_neuroscience"] and not explicit and not self.cfg["classify"]["keep_non_neuroscience"]:
            st.update(status="not_neuroscience", head_sha=s.head_sha, checked_at=now_iso(),
                      domain=domain["primary_domain"], domain_method=domain["method"])
            out["status"] = "not_neuroscience"
            self._drop(s, keep)
            return self._done(full_name, out, touch=False)

        rec, grounding = record_mod.build_record(s, reading, meta, domain)
        errors = record_mod.validate_record(rec)
        if errors:
            out.update(status="error", error="record does not match the BKR extraction schema: " + "; ".join(errors[:5]))
            return self._done(full_name, out)
        mappings = {}
        if self.cfg["mapping"].get("ols"):
            mappings = ols.map_record(rec, int(self.cfg["mapping"].get("timeout", 20)))
        gcfg = {**self.cfg, "store": {**self.cfg["store"], "keep_snapshots": keep}}   # what the graph says about the text
        graph = kg.build(gcfg, s, rec, reading, meta, domain, grounding, mappings)
        res = kg.resource_iri(self.cfg, full_name, s.name)

        prev_record, prev_sha = st.get("record_iri"), st.get("head_sha")
        new_record = next(iter(graph.subjects(URIRef("https://brainkb.org/resource/describesResource"), res)), None)
        if prev_record and prev_sha and prev_sha != s.head_sha and new_record is not None \
                and URIRef(prev_record) != new_record:
            # the earlier record's graph moves to history/<sha>.ttl; the new record points at it
            graph.add((new_record, kg.G2K.supersededSnapshot, URIRef(prev_record)))
            graph.add((URIRef(prev_record), kg.G2K.commitSha, Literal(prev_sha)))
        superseded = self.store.save_extraction(full_name, graph, s.head_sha, {
            "record.json": {"extracted_resources": [rec]}, "reading.json": reading or {},
            "llm_meta.json": meta or {}, "grounding.json": grounding, "domain.json": domain})
        new_record_iri = str(new_record or "")
        st.update(status="in_kg", head_sha=s.head_sha, extracted_at=now_iso(), resource_iri=str(res),
                  record_iri=new_record_iri, domain=domain["primary_domain"], domain_method=domain["method"],
                  is_neuroscience=domain["is_neuroscience"], subdomains=domain["neuroscience_subdomains"],
                  name=s.name, pushed_at=s.repo.get("pushed_at"), stars=s.repo.get("stargazers_count"),
                  release_count=len(s.releases),
                  datasets_in_code=[h["name"] for h in s.dataset_hits], warnings=s.warnings)
        st.pop("pending_sha", None)
        st.pop("pending_explicit", None)
        self._drop(s, keep)
        out.update(status="in_kg", triples=len(graph), removed_by_grounding=len(grounding["removed"]),
                   datasets=len(s.dataset_hits), dependencies=len(s.dependencies),
                   entities=len(grounding["entities"]), superseded=superseded)
        return self._done(full_name, out)

    def _keeps(self, s: RepoSnapshot) -> bool:
        """Keep this snapshot: --keep-snapshots now, or when it was harvested."""
        return bool(self.cfg["store"].get("keep_snapshots")
                    or (self.store.known(s.full_name) or {}).get("keep_snapshot"))

    def _bundle_sha(self, full_name: str) -> Optional[str]:
        """The commit the host bundle was prepared for; None when there is no readable ref."""
        try:
            return json.loads((self.store.host_dir(full_name) / "snapshot.ref.json").read_text()).get("sha")
        except (OSError, ValueError, AttributeError):
            return None

    def _drop(self, s: RepoSnapshot, keep: Optional[bool] = None):
        """Clean up after a repository is finished: the host bundle always goes, the snapshot
        unless it is kept. (A bundle for a newer pending commit is protected by `reread`
        refusing to read an older one.)"""
        self.store.drop_host_bundle(s.full_name)
        if not (self._keeps(s) if keep is None else keep):
            self.store.drop_snapshot(s.full_name, s.head_sha)

    def _done(self, full_name: str, out: dict, touch: bool = True) -> dict:
        self.report["repos"].append(out)
        self.store.save_state()
        log(f"{full_name}: {out.get('status')}" + (f" ({out.get('domain')})" if out.get("domain") else "")
            + (f" - {out['error']}" if out.get("error") else ""))
        return out

    # ---------------------------------------------------------- host mode
    def prepare_host(self, s: RepoSnapshot):
        d = self.store.host_dir(s.full_name)
        if d.exists() and self._bundle_sha(s.full_name) != s.head_sha:
            # a reading (and its meta and checks) belongs to the snapshot it was written for;
            # a missing or unreadable ref counts as another snapshot
            for name in ("reading.json", "reading.meta.json", "reading.checks.jsonl"):
                (d / name).unlink(missing_ok=True)
        d.mkdir(parents=True, exist_ok=True)
        (d / "system_prompt.md").write_text(SYSTEM_PROMPT)
        (d / "user_prompt.md").write_text(USER_TEMPLATE.format(sha=s.head_sha, text=s.source_text))
        (d / "reading.schema.json").write_text(json.dumps(READING_SCHEMA, indent=1))
        atomic_write(d / "snapshot.ref.json", json.dumps({"full_name": s.full_name, "sha": s.head_sha}))
        (d / "INSTRUCTIONS.md").write_text(
            "Read system_prompt.md and user_prompt.md. Write reading.json that validates against "
            "reading.schema.json (quotes copied verbatim from the source text). Then run:\n\n"
            f"    github2kg ingest {s.full_name} --reading {d / 'reading.json'} --reader-model <your model id>\n")
        return d

    def pending_bundles(self) -> list:
        """(full_name, bundle dir) for every repository waiting on a host reading."""
        out = []
        for v in sorted(self.store.state["repos"].values(), key=lambda v: v["full_name"].lower()):
            if v.get("status") == "pending_host":
                d = self.store.host_dir(v["full_name"])
                if (d / "snapshot.ref.json").exists():
                    out.append((v["full_name"], d))
        return out

    def check_reading(self, full_name: str, reading_path: str, record_as: Optional[str] = None) -> dict:
        """Check a host reading: schema errors and quotes the grounder would drop. Never touches
        state.json; with record_as, the check is appended to the bundle's reading.checks.jsonl."""
        res = self._check_reading(full_name, reading_path)
        if record_as:
            import hashlib
            from github2kg import __version__
            try:
                rsha = hashlib.sha256(open(reading_path, "rb").read()).hexdigest()
            except OSError:
                rsha = ""
            entry = {"checked_at": now_iso(), "checker": f"github2kg {__version__}", "reader": record_as,
                     "ok": res["ok"], "schema_errors": len(res["schema_errors"]),
                     "ungrounded": len(res["ungrounded"]), "reading_sha256": rsha}
            with open(self.store.host_dir(full_name) / "reading.checks.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")
        return res

    def _check_reading(self, full_name: str, reading_path: str) -> dict:
        d = self.store.host_dir(full_name)
        ref = json.loads((d / "snapshot.ref.json").read_text())
        s = self.store.load_snapshot(ref["full_name"], ref["sha"])
        try:
            raw = json.loads(open(reading_path).read())
        except (OSError, ValueError) as e:
            return {"ok": False, "schema_errors": [f"cannot parse: {e}"], "ungrounded": []}
        errs = record_mod.validate_reading(raw)
        g = record_mod.Grounder(s.source_text)
        bad = []
        for q in raw.get("domain_evidence") or []:
            if not g.has(q):
                bad.append({"field": "domain_evidence", "quote": q})
        for fld in ("entities", "tasks", "inputs", "outputs", "limitations"):
            for x in raw.get(fld) or []:
                if isinstance(x, dict) and not g.has(x.get("quote") or ""):
                    bad.append({"field": fld, "value": x.get("text") or x.get("label") or x.get("name") or x.get("statement"),
                                "quote": x.get("quote")})
        for x in raw.get("entities") or []:
            if isinstance(x, dict) and x.get("text") and not g.has(x["text"], fuzzy=1):
                bad.append({"field": "entities.text", "value": x["text"], "reason": "surface form not in source"})
        if raw.get("scope_quote") and not g.has(raw["scope_quote"]):
            bad.append({"field": "scope_quote", "quote": raw["scope_quote"]})
        return {"ok": not errs, "schema_errors": errs, "ungrounded": bad}

    def ingest_host(self, full_name: str, reading_path: str, model: str, explicit: Optional[bool] = True) -> dict:
        d = self.store.host_dir(full_name)
        if explicit is None:   # batch ingest: honour how the repository entered (scan vs add/prepare)
            explicit = bool((self.store.known(full_name) or {}).get("pending_explicit", True))
        ref = json.loads((d / "snapshot.ref.json").read_text())
        s = self.store.load_snapshot(ref["full_name"], ref["sha"])
        raw = json.loads(open(reading_path).read())
        reading = record_mod.coerce_reading(raw)
        errs = record_mod.validate_reading(reading)
        if errs:
            raise SystemExit("reading does not validate: " + "; ".join(errs))
        user = USER_TEMPLATE.format(sha=s.head_sha, text=s.source_text)
        import hashlib, os
        from github2kg import __version__
        # who read it and when (written by the orchestrator next to the reading), and every check
        rmeta = {}
        if (d / "reading.meta.json").exists():
            rmeta = json.loads((d / "reading.meta.json").read_text())
        written = rmeta.get("written_at") or dt.datetime.fromtimestamp(
            os.path.getmtime(reading_path), dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        checks = []
        if (d / "reading.checks.jsonl").exists():
            checks = [json.loads(l) for l in (d / "reading.checks.jsonl").read_text().splitlines() if l.strip()]
        final = self._check_reading(full_name, reading_path)          # the ingest gate itself
        checks.append({"checked_at": now_iso(), "checker": f"github2kg {__version__}", "reader": "ingest gate",
                       "ok": final["ok"], "schema_errors": len(final["schema_errors"]),
                       "ungrounded": len(final["ungrounded"]),
                       "reading_sha256": hashlib.sha256(open(reading_path, "rb").read()).hexdigest()})
        model = rmeta.get("reader_model") or model
        meta = {"provider": "host", "model_requested": model, "model_served": model,
                "requested_at": rmeta.get("assigned_at") or written, "completed_at": written,
                "ingested_at": now_iso(), "prompt_version": PROMPT_VERSION,
                "prompt_sha256": hashlib.sha256((SYSTEM_PROMPT + "\n\x1e\n" + user).encode()).hexdigest(),
                "temperature": 0.0, "endpoint": rmeta.get("endpoint") or "host agent",
                "reader_agent": rmeta.get("reader_agent"), "orchestrator": rmeta.get("orchestrator"),
                "reading_sha256": checks[-1]["reading_sha256"], "checks": checks}
        heur = heuristic_classification(s.source_text)
        out = {"repo": s.full_name, "head_sha": s.head_sha, "keyword_score": heur["keyword_score"]}
        return self.finish(s, reading, meta, heur, explicit, out)

    # ----------------------------------------------------- activity checks
    def check_activity(self, repos: Optional[list[str]] = None) -> dict:
        acfg = self.cfg["activity"]
        rep = {"checked": 0, "by_status": {}, "rate_limited": [], "skipped": []}
        if not acfg.get("enabled", True):
            return rep
        run_g = Graph()
        run = ra.new_run(run_g, stale_after=int(acfg["stale_after_days"]), inactive_after=int(acfg["inactive_after_days"]))
        fetch = ra._RateLimits(ra.http_fetch)
        for full in repos if repos is not None else self.store.tracked():
            st = self.store.known(full) or {}
            ext = self.store.extraction_graph(full)
            res = URIRef(st["resource_iri"]) if st.get("resource_iri") else None
            if res is None or (res, RDF.type, URIRef("https://brainkb.org/resource/Resource")) not in ext:
                rep["skipped"].append(full)
                continue
            result = ra.check(ra._found_in(ext, res), fetch=fetch, stale_after=int(acfg["stale_after_days"]),
                              inactive_after=int(acfg["inactive_after_days"]),
                              follow_repository=bool(acfg.get("follow_repository", True)),
                              name=ra._name(ext, res), types=ra._types(ext, res))
            if result is None:
                rep["skipped"].append(full)
                continue
            if any(s_["rate_limited"] for s_ in result["signals"]):
                rep["rate_limited"].append(full)      # record nothing: a partial answer could hide 'archived'
                continue
            g = self.store.activity_graph(full)
            ra.add_to_graph(g, res, result, run)
            self.store.save_activity(full, g)
            stv = self.store.repo_state(full)
            stv.update(activity_status=result["status"], last_activity=result["last_activity"],
                       activity_checked_at=result["ended_at"], activity_reason=result.get("reason"))
            rep["checked"] += 1
            rep["by_status"][result["status"]] = rep["by_status"].get(result["status"], 0) + 1
            log(f"{full}: activity {result['status']}" + (f" (last {result['last_activity']})" if result["last_activity"] else ""))
        if rep["checked"]:
            ra.close_run(run_g, run, rep["checked"])
            self.store.append_runs(run_g)
        if rep["rate_limited"]:
            log(f"{len(rep['rate_limited'])} repositories not checked (rate limited); set GITHUB_TOKEN and re-run")
        self.store.save_state()
        return rep

    # ------------------------------------------------------------- refresh
    def refresh(self, reextract: bool = True, scan: bool = False) -> dict:
        """Re-check what is tracked: re-extract repositories whose default branch moved,
        then run an activity check on every one. With scan, also look for new ones."""
        if scan:
            for full in self.discover():
                if not self.store.known(full):
                    self.process(full)
        if reextract:
            for full in self.store.tracked():
                self.process(full)
        self.report["activity"] = self.check_activity()
        self.store.rebuild_kg()
        return self.finalize("refresh")

    def finalize(self, name: str) -> dict:
        self.report["ended_at"] = now_iso()
        self.report["github_calls"] = len(self.gh.log)
        self.report["report_file"] = str(self.store.write_report(name, self.report))
        return self.report


def watch(cfg: dict, once: bool = False):
    interval = config_mod.parse_interval(cfg["watch"]["interval"])
    while True:
        started = time.time()
        p = Pipeline(cfg)
        try:
            rep = p.refresh(reextract=bool(cfg["watch"].get("reextract_on_change", True)),
                            scan=bool(cfg["watch"].get("scan_on_watch", False)))
            log(f"refresh done: {len(rep['repos'])} repositories, activity {rep['activity']['by_status']}; report {rep['report_file']}")
        except Exception as e:  # keep watching; the next run retries
            log(f"refresh failed: {e!r}")
        if once:
            return
        sleep_for = max(60, interval - int(time.time() - started))
        log(f"next refresh at {dt.datetime.now() + dt.timedelta(seconds=sleep_for):%Y-%m-%d %H:%M}")
        time.sleep(sleep_for)
