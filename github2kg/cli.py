"""github2kg command line.

    github2kg scan                         search GitHub with the configured queries, add neuroscience repos
    github2kg scan --query "topic:nwb" --owner AllenInstitute
    github2kg add owner/repo [owner/repo ...]   add specific repositories (no prefilter)
    github2kg refresh                      re-extract changed repos + activity check all; rebuild kg.ttl
    github2kg watch --interval 24h         refresh forever (or use cron with `refresh`)
    github2kg activity                     activity check only
    github2kg reread owner/repo            re-read the stored snapshot (e.g. with another --model)
    github2kg prepare owner/repo           provider=host: write a reading bundle for the calling agent
    github2kg ingest owner/repo --reading reading.json --reader-model <id>
    github2kg validate [kg.ttl]            SHACL gate (BKR shapes)
    github2kg query queries/06_star_history.rq   SPARQL over kg.ttl (--history: kg.trig)
    github2kg status                       what is tracked, by domain and activity status
    github2kg check-llm                    one tiny call to the configured provider
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from github2kg import __version__, config as config_mod


def _overrides(a) -> dict:
    o: dict = {}
    if getattr(a, "store", None):
        o.setdefault("store", {})["dir"] = a.store
    for k in ("provider", "model", "base_url"):
        if getattr(a, k, None):
            o.setdefault("llm", {})[k] = getattr(a, k)
    if getattr(a, "no_activity", False):
        o.setdefault("activity", {})["enabled"] = False
    if getattr(a, "no_ols", False):
        o.setdefault("mapping", {})["ols"] = False
    if getattr(a, "keep_snapshots", False):
        o.setdefault("store", {})["keep_snapshots"] = True
    if getattr(a, "prefilter", None) is not None:
        o.setdefault("classify", {})["prefilter_min_score"] = a.prefilter
    if getattr(a, "keep_all", False):
        o.setdefault("classify", {})["keep_non_neuroscience"] = True
    if getattr(a, "interval", None):
        o.setdefault("watch", {})["interval"] = a.interval
    return o


def _stamped_ok(d) -> bool:
    """A host bundle is ready for a safe incremental ingest when its reader provenance was stamped
    (reading.meta.json) and the latest recorded check of the *current* reading.json passed."""
    import hashlib
    meta, checks = d / "reading.meta.json", d / "reading.checks.jsonl"
    if not (meta.exists() and checks.exists()):
        return False
    lines = [ln for ln in checks.read_text().splitlines() if ln.strip()]
    if not lines:
        return False
    try:
        last = json.loads(lines[-1])
    except ValueError:
        return False
    sha = hashlib.sha256((d / "reading.json").read_bytes()).hexdigest()
    return bool(last.get("ok")) and not last.get("ungrounded") and last.get("reading_sha256") in (None, sha)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="github2kg", description="GitHub research code -> BKR knowledge graph (Turtle)")
    ap.add_argument("--version", action="version", version=f"github2kg {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="TOML config (default: $GITHUB2KG_CONFIG or ./github2kg.toml)")
    common.add_argument("--store", help="store directory (default: kg_store)")
    common.add_argument("--provider", help="ollama | openai | anthropic | host | none")
    common.add_argument("--model")
    common.add_argument("--base-url", dest="base_url")
    common.add_argument("--no-activity", action="store_true", help="skip the activity check")
    common.add_argument("--no-ols", action="store_true", help="skip OLS concept mapping")
    common.add_argument("--keep-snapshots", action="store_true", dest="keep_snapshots",
                        help="keep the snapshot text each repository was read from, so `reread` can read it "
                             "again later without harvesting (store.keep_snapshots)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", parents=[common], help="discover repositories and add the neuroscience ones")
    s.add_argument("--query", action="append", help="GitHub search query (repeatable); default: configured queries")
    s.add_argument("--owner", action="append", default=[], help="all repos of an org/user (repeatable)")
    s.add_argument("--max", type=int, help="max results per query")
    s.add_argument("--limit", type=int, help="process at most this many new repositories")
    s.add_argument("--keep-all", action="store_true", help="also keep repos classified as non-neuroscience")
    s.add_argument("--dry-run", action="store_true", help="only list what would be processed")
    s.add_argument("--prefilter", type=int, help="keyword score needed before a repo is read (0 = read every candidate)")

    a = sub.add_parser("add", parents=[common], help="add repositories by name (owner/repo or URL)")
    a.add_argument("repos", nargs="+")
    a.add_argument("--force", action="store_true", help="re-extract even if unchanged")

    r = sub.add_parser("refresh", parents=[common], help="re-extract changed repos, activity-check all")
    r.add_argument("--no-reextract", action="store_true")
    r.add_argument("--scan", action="store_true", help="also run discovery for new repositories")

    w = sub.add_parser("watch", parents=[common], help="refresh periodically")
    w.add_argument("--interval", help="e.g. 6h, 1d (default from config: 24h)")
    w.add_argument("--once", action="store_true")

    sub.add_parser("activity", parents=[common], help="activity check of every tracked repository")
    rr = sub.add_parser("reread", parents=[common], help="re-read the stored snapshot with the configured LLM (no harvest)")
    rr.add_argument("repos", nargs="+")

    p = sub.add_parser("prepare", parents=[common], help="provider=host: harvest and write a reading bundle")
    p.add_argument("repos", nargs="+")
    i = sub.add_parser("ingest", parents=[common], help="provider=host: build the graph from a reading JSON")
    i.add_argument("repo", nargs="?")
    i.add_argument("--reading", help="reading JSON (default: the bundle's reading.json)")
    i.add_argument("--all", action="store_true", help="ingest every pending bundle that has a reading.json")
    i.add_argument("--stamped", action="store_true",
                   help="with --all: only bundles whose reading.meta.json exists and whose latest recorded check passed")
    cr = sub.add_parser("check-reading", parents=[common], help="read-only: check a host reading (schema + grounding)")
    cr.add_argument("repo")
    cr.add_argument("--reading", help="default: the bundle's reading.json")
    cr.add_argument("--reader", help="agent that wrote the reading; the check is appended to reading.checks.jsonl (provenance)")
    pe = sub.add_parser("pending", parents=[common], help="list host bundles still waiting for a reading.json")
    pe.add_argument("--all", action="store_true", help="also list bundles that already have one")
    i.add_argument("--reader-model", dest="host_model", default="host-agent", help="model that wrote the reading (provenance)")

    v = sub.add_parser("validate", parents=[common], help="SHACL-validate a TTL file (default: the store's kg.ttl)")
    v.add_argument("ttl", nargs="?")
    st = sub.add_parser("status", parents=[common], help="summary of the store")
    st.add_argument("--json", action="store_true")
    q = sub.add_parser("query", parents=[common], help="run a SPARQL query (file or text) over kg.ttl, or kg.trig with --history")
    q.add_argument("sparql", help="path to a .rq file or the query text")
    q.add_argument("--history", action="store_true", help="query kg.trig (named graphs, superseded snapshots too)")
    q.add_argument("--csv", action="store_true")
    sub.add_parser("check-llm", parents=[common], help="test the configured LLM provider")
    sub.add_parser("rebuild", parents=[common], help="rebuild kg.ttl from the per-repository graphs")

    args = ap.parse_args(argv)
    from github2kg.github import parse_repo
    try:  # any GitHub link or owner/repo -> owner/repo
        if getattr(args, "repos", None):
            args.repos = [parse_repo(x) for x in args.repos]
        if args.cmd in ("ingest", "check-reading") and args.repo:
            args.repo = parse_repo(args.repo)
    except ValueError as e:
        ap.error(str(e))
    cfg = config_mod.load(args.config, _overrides(args))

    from github2kg.pipeline import Pipeline, log, watch

    if args.cmd == "validate":
        from github2kg import validate
        from pathlib import Path
        return validate.main(args.ttl or str(Path(cfg["store"]["dir"]) / "kg.ttl"))

    if args.cmd == "query":
        from pathlib import Path
        from rdflib import Dataset, Graph
        text = Path(args.sparql).read_text() if Path(args.sparql).is_file() else args.sparql
        root = Path(cfg["store"]["dir"])
        if args.history or args.sparql.endswith(".trig.rq"):
            g = Dataset(default_union=True)
            g.parse(root / "kg.trig", format="trig")
        else:
            g = Graph().parse(root / "kg.ttl", format="turtle")
        res = g.query(text)
        if args.csv:
            sys.stdout.write(res.serialize(format="csv").decode())
            return 0
        cols = [str(v) for v in res.vars]
        print("\t".join(cols))
        for row in res:
            print("\t".join("" if x is None else str(x) for x in row))
        return 0

    if args.cmd == "watch":
        watch(cfg, once=args.once)
        return 0

    if args.cmd == "prepare":
        cfg["llm"]["provider"] = "host"
    p = Pipeline(cfg)

    if args.cmd == "scan":
        cands = p.discover(args.query, args.owner, args.max)
        new = [c for c in cands if not p.store.known(c)]
        log(f"{len(cands)} found, {len(new)} new")
        if args.limit:
            new = new[: args.limit]
        if args.dry_run:
            print("\n".join(new))
            return 0
        for n, full in enumerate(new, 1):
            p.process(full)
            if n % 50 == 0:      # keep kg.ttl usable while a long scan runs
                p.store.rebuild_kg()
                log(f"[{n}/{len(new)}] kg.ttl rebuilt")
        p.report["activity"] = p.check_activity([f for f in new if f.lower() in
                                                  {k for k, v in p.store.state["repos"].items() if v.get("status") == "in_kg"}])
        p.store.rebuild_kg()
        rep = p.finalize("scan")
    elif args.cmd == "add":
        names = args.repos
        for full in names:
            p.process(full, explicit=True, force=args.force)
        p.report["activity"] = p.check_activity([n for n in names if p.store.known(n) and p.store.known(n).get("status") == "in_kg"])
        p.store.rebuild_kg()
        rep = p.finalize("add")
    elif args.cmd == "refresh":
        rep = p.refresh(reextract=not args.no_reextract, scan=args.scan)
    elif args.cmd == "reread":
        for full in args.repos:
            p.reread(full)
        p.store.rebuild_kg()
        rep = p.finalize("reread")
    elif args.cmd == "activity":
        p.report["activity"] = p.check_activity()
        p.store.rebuild_kg()
        rep = p.finalize("activity")
    elif args.cmd == "prepare":
        for full in args.repos:
            p.process(full, explicit=True, force=True)
        rep = p.finalize("prepare")
    elif args.cmd == "ingest":
        if args.all:
            done = []
            for full, d in p.pending_bundles():
                if not (d / "reading.json").exists():
                    continue
                if args.stamped and not _stamped_ok(d):
                    continue
                try:
                    out = p.ingest_host(full, str(d / "reading.json"), args.host_model, explicit=None)
                except (SystemExit, Exception) as e:
                    out = p._done(full, {"repo": full, "status": "error", "error": f"ingest: {e}"})
                if out.get("status") == "in_kg":
                    done.append(out["repo"])
                if len(p.report["repos"]) % 50 == 0:
                    p.store.rebuild_kg()
            p.report["activity"] = p.check_activity(done)
        else:
            if not args.repo:
                ap.error("ingest needs owner/repo or --all")
            reading = args.reading or str(p.store.host_dir(args.repo) / "reading.json")
            out = p.ingest_host(args.repo, reading, args.host_model)
            p.report["activity"] = p.check_activity([out["repo"]]) if out.get("status") == "in_kg" else {}
        p.store.rebuild_kg()
        rep = p.finalize("ingest")
    elif args.cmd == "check-reading":
        reading = args.reading or str(p.store.host_dir(args.repo) / "reading.json")
        res = p.check_reading(args.repo, reading, record_as=args.reader)
        print(json.dumps(res, indent=1))
        return 0 if res["ok"] else 1
    elif args.cmd == "pending":
        for full, d in p.pending_bundles():
            if args.all or not (d / "reading.json").exists():
                print(f"{full}\t{d}")
        return 0
    elif args.cmd == "rebuild":
        print(p.store.rebuild_kg())
        return 0
    elif args.cmd == "check-llm":
        from github2kg.llm import LLMError
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}, "word": {"type": "string"}},
                  "required": ["ok", "word"], "additionalProperties": False}
        try:
            r, meta = p.provider.complete("Reply with JSON only.", 'Return {"ok": true, "word": "neuron"}.', schema)
        except Exception as e:  # report any provider failure plainly
            print(f"{p.provider.describe()}: FAILED: {e}")
            return 1
        print(json.dumps({"reply": r, "meta": meta}, indent=2))
        return 0
    elif args.cmd == "status":
        repos = p.store.state["repos"].values()
        summary = {"by_status": dict(Counter(v.get("status") for v in repos)),
                   "in_kg_by_domain": dict(Counter(v.get("domain") for v in repos if v.get("status") == "in_kg")),
                   "in_kg_by_activity": dict(Counter(v.get("activity_status") for v in repos if v.get("status") == "in_kg")),
                   "subdomains": dict(Counter(s for v in repos if v.get("status") == "in_kg" for s in v.get("subdomains") or []))}
        if args.json:
            print(json.dumps({"summary": summary, "repos": list(repos)}, indent=2))
        else:
            print(json.dumps(summary, indent=2))
            for v in sorted(repos, key=lambda x: x["full_name"].lower()):
                if v.get("status") == "in_kg":
                    print(f"  {v['full_name']:45s} {v.get('domain', ''):22s} {v.get('activity_status') or '-':10s} "
                          f"{','.join(v.get('subdomains') or [])}")
        return 0
    else:
        return 2
    print(json.dumps({k: rep[k] for k in ("report_file", "github_calls")} |
                     {"by_status": dict(Counter(x.get("status") for x in rep["repos"]))} |
                     ({"activity": rep["activity"].get("by_status")} if rep.get("activity") else {}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
