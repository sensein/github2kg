"""Harvest one repository into a pinned snapshot.

Everything is read at one commit (the default branch head when harvesting), so every
statement in the graph can be traced to a file at a SHA. The snapshot also composes the
*source text*: GitHub metadata rendered as plain lines, then the README, then
CITATION.cff / codemeta.json. Every quote an LLM returns is checked against this text,
and the text itself is stored (with its sha256) next to the graph.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from github2kg import code_scan, deps as deps_mod
from github2kg.github import GitHub, GitHubError, now_iso


@dataclass
class RepoSnapshot:
    full_name: str
    html_url: str
    api_url: str
    default_branch: str
    head_sha: str
    head_commit_date: Optional[str]
    harvest_started_at: str
    harvest_ended_at: str = ""
    repo: dict = field(default_factory=dict)          # trimmed /repos payload
    readme: Optional[dict] = None                     # {path, sha, text}
    citation_cff: Optional[str] = None
    codemeta: Optional[dict] = None
    releases: list[dict] = field(default_factory=list)
    languages: dict = field(default_factory=dict)
    contributors: list[dict] = field(default_factory=list)
    dependencies: list[dict] = field(default_factory=list)
    dataset_hits: list[dict] = field(default_factory=list)
    scanned_files: int = 0
    source_text: str = ""
    source_sha256: str = ""
    api_calls: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def owner(self) -> str:
        return self.full_name.split("/")[0]

    @property
    def name(self) -> str:
        return self.full_name.split("/")[1]

    def permalink(self, path: str) -> str:
        return f"{self.html_url}/blob/{self.head_sha}/{path}"

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "RepoSnapshot":
        return cls(**d)


KEEP_REPO_FIELDS = ("id", "node_id", "full_name", "name", "description", "homepage", "html_url",
                    "topics", "language", "stargazers_count", "forks_count", "open_issues_count",
                    "subscribers_count", "watchers_count", "archived", "disabled", "fork",
                    "created_at", "updated_at", "pushed_at", "default_branch", "visibility",
                    "has_issues", "has_wiki", "has_pages", "size")


def _trim_repo(d: dict) -> dict:
    out = {k: d.get(k) for k in KEEP_REPO_FIELDS}
    lic = d.get("license") or {}
    out["license"] = {"spdx_id": lic.get("spdx_id"), "name": lic.get("name")} if lic else None
    own = d.get("owner") or {}
    out["owner"] = {"login": own.get("login"), "type": own.get("type"), "html_url": own.get("html_url")}
    if d.get("parent"):
        out["parent"] = d["parent"].get("full_name")
    return out


def compose_source_text(s: RepoSnapshot, max_chars: int) -> tuple[str, Optional[int]]:
    r = s.repo
    lines = [f"Repository: {s.full_name}", f"URL: {s.html_url}", f"Commit: {s.head_sha}"]
    if r.get("description"):
        lines.append(f"Description: {r['description']}")
    if r.get("homepage"):
        lines.append(f"Homepage: {r['homepage']}")
    if r.get("topics"):
        lines.append("Topics: " + ", ".join(r["topics"]))
    if r.get("license") and r["license"].get("spdx_id"):
        lines.append(f"License: {r['license']['spdx_id']} ({r['license'].get('name')})")
    if s.languages:
        lines.append("Languages: " + ", ".join(s.languages))
    owner = r.get("owner") or {}
    lines.append(f"Owner: {owner.get('login')} ({owner.get('type')})")
    for rel in s.releases[:15]:
        lines.append(f"Release: {rel['tag']} ({(rel.get('published_at') or '')[:10]})")
    if s.dependencies:
        lines.append("Dependencies: " + ", ".join(sorted({d["name"] for d in s.dependencies}))[:4000])
    if s.dataset_hits:
        lines.append("Datasets referenced in code: " + ", ".join(h["name"] for h in s.dataset_hits))
    head = "\n".join(lines)
    parts = [head]
    if s.readme:
        parts.append(f"\n\n===== {s.readme['path']} =====\n{s.readme['text']}")
    if s.citation_cff:
        parts.append(f"\n\n===== CITATION.cff =====\n{s.citation_cff}")
    if s.codemeta:
        parts.append(f"\n\n===== codemeta.json =====\n{json.dumps(s.codemeta, indent=1, ensure_ascii=False)[:20000]}")
    text = "".join(parts)
    if len(text) > max_chars:
        return text[:max_chars], len(text)
    return text, None


def harvest(gh: GitHub, full_name: str, cfg: dict, ref: Optional[str] = None) -> RepoSnapshot:
    started = now_iso()
    log_start = len(gh.log)
    raw = gh.repo(full_name)
    full_name = raw["full_name"]                       # canonical case / follows renames
    branch = raw.get("default_branch") or "main"
    head = gh.commit(full_name, ref or branch)
    sha = head["sha"]
    s = RepoSnapshot(full_name=full_name, html_url=raw["html_url"], api_url=raw["url"],
                     default_branch=branch, head_sha=sha,
                     head_commit_date=((head.get("commit") or {}).get("committer") or {}).get("date"),
                     harvest_started_at=started, repo=_trim_repo(raw))
    s.readme = gh.readme(full_name, sha)
    if s.readme:
        s.readme["text"] = s.readme["text"].replace("\r\n", "\n")
    s.languages = gh.languages(full_name)
    s.contributors = [{"login": c.get("login"), "contributions": c.get("contributions"),
                       "html_url": c.get("html_url"), "type": c.get("type")}
                      for c in gh.contributors(full_name, 10)]
    rels = gh.releases(full_name, 30)
    s.releases = [{"tag": r.get("tag_name"), "name": r.get("name"), "published_at": r.get("published_at"),
                   "prerelease": r.get("prerelease"), "draft": r.get("draft"), "html_url": r.get("html_url"),
                   "target_commitish": r.get("target_commitish")} for r in rels if not r.get("draft")]
    if not s.releases:   # many research repos tag without releases
        s.releases = [{"tag": t.get("name"), "name": t.get("name"), "published_at": None,
                       "commit": (t.get("commit") or {}).get("sha"), "html_url": f"{s.html_url}/tree/{t.get('name')}"}
                      for t in gh.tags(full_name, 15)]

    # one tree listing, then raw files at the pinned commit
    tree = {}
    try:
        tree = gh.tree(full_name, sha)
        if tree.get("truncated"):
            s.warnings.append("git tree listing truncated by GitHub (very large repository); scan is partial")
    except GitHubError as e:
        s.warnings.append(f"could not list files: {e}")
    paths = {t["path"]: t for t in tree.get("tree", []) if t.get("type") == "blob"}

    for name in ("CITATION.cff", "codemeta.json"):
        if name in paths:
            txt = gh.raw_file(full_name, sha, name)
            if name == "CITATION.cff":
                s.citation_cff = txt
            elif txt:
                try:
                    s.codemeta = json.loads(txt)
                except ValueError:
                    s.warnings.append("codemeta.json is not valid JSON")

    if cfg["dependencies"]["enabled"]:
        found = []
        for m in deps_mod.MANIFESTS:
            if m in paths:
                txt = gh.raw_file(full_name, sha, m)
                if txt:
                    found += deps_mod.parse_manifest(m, txt)
        s.dependencies = [asdict(d) for d in deps_mod.dedupe(found, int(cfg["dependencies"]["max"]))]

    if cfg["code_scan"]["enabled"] and tree:
        files = code_scan.select_files(tree, int(cfg["code_scan"]["max_files"]),
                                       int(cfg["code_scan"]["max_file_bytes"]))
        base = f"{s.html_url}/blob/{sha}"
        from concurrent.futures import ThreadPoolExecutor

        def fetch(p):
            if s.readme and p == s.readme["path"]:
                return p, s.readme["text"]
            try:
                return p, gh.raw_file(full_name, sha, p)
            except GitHubError as e:
                s.warnings.append(f"could not read {p}: {e}")
                return p, None
        hits = []
        with ThreadPoolExecutor(max_workers=8) as pool:      # raw.githubusercontent.com: no API quota
            for p, txt in pool.map(fetch, files):
                if txt:
                    hits += code_scan.scan_text(p, txt, base)
        s.scanned_files = len(files)
        s.dataset_hits = [asdict(h) for h in code_scan.merge_hits(
            hits, int(cfg["code_scan"]["max_locations_per_dataset"]))]

    s.source_text, full_len = compose_source_text(s, int(cfg["llm"]["max_source_chars"]))
    if full_len:
        s.warnings.append(f"source text cut from {full_len} to {len(s.source_text)} characters (llm.max_source_chars)")
    s.source_sha256 = hashlib.sha256(s.source_text.encode("utf-8")).hexdigest()
    s.harvest_ended_at = now_iso()
    s.api_calls = [{"url": c.url, "requested_at": c.requested_at, "status": c.status}
                   for c in gh.log[log_start:]]
    return s


# ---------------------------------------------------------------- small facts

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>)\]}]+)")
RRID_RE = re.compile(r"\bRRID:\s?(SCR_\d{6,})\b")
INSTALL_RE = re.compile(r"^\s*(?:\$\s*)?((?:pip3?|uv pip|conda|mamba) install [^\n#]+|install\.packages\([^)]*\)|BiocManager::install\([^)]*\)|npm install [^\n#]+)", re.M)


def dois(text: str) -> list[str]:
    return list(dict.fromkeys(d.rstrip(".,;") for d in DOI_RE.findall(text)))


def rrids(text: str) -> list[str]:
    return list(dict.fromkeys(f"RRID:{r}" for r in RRID_RE.findall(text)))


def install_commands(text: str) -> list[str]:
    return list(dict.fromkeys(c.strip() for c in INSTALL_RE.findall(text)))[:10]


def citation_authors(cff: Optional[str]) -> list[dict]:
    """Authors from CITATION.cff without a YAML dependency (the common layout)."""
    if not cff:
        return []
    out, cur = [], None
    in_authors = False
    for line in cff.splitlines():
        if re.match(r"^authors\s*:", line):
            in_authors = True
            continue
        if in_authors and re.match(r"^\S", line):
            break
        if not in_authors:
            continue
        m = re.match(r"^\s*-\s*(.*)$", line)
        if m:
            cur = {}
            out.append(cur)
            line = "  " + m.group(1)
        m = re.match(r"^\s+([a-z\-]+)\s*:\s*[\"']?(.*?)[\"']?\s*$", line)
        if m and cur is not None:
            cur[m.group(1)] = m.group(2)
    people = []
    for a in out:
        name = " ".join(x for x in (a.get("given-names"), a.get("family-names")) if x) or a.get("name")
        if name:
            people.append({"name": name, "orcid": a.get("orcid"), "affiliation": a.get("affiliation")})
    return people
