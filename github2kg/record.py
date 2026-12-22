"""Snapshot + reading -> a BKR extraction record (schema/bkr-resource-extraction.schema.json).

Two kinds of field:
* facts read from GitHub and the repository files (url, licence, owners, citation
  authors, releases, identifiers, install commands, declared dependencies, access) are
  filled by code, never by the LLM;
* interpretation (type, description, scope, tasks, IO, limitations, entities) comes from
  the reading, and survives only where its quote is found in the snapshot's source text
  (the same rule structsense's resource_kg.ground applies to papers).
"""
from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Optional

from github2kg import __version__, snapshot as snap_mod
from github2kg.config import SCHEMA_DIR
from github2kg.llm.reading import ENTITY_LABELS, EXTRACTED_TYPES, READING_SCHEMA

# entity label -> scope dimension of the BKR record (structsense concept_routing)
LABEL_TO_DIMENSION = {
    "Species": "species", "BrainRegion": "anatomical_structures", "CellType": "cell_types",
    "DevelopmentalStage": "developmental_stages", "Disease": "conditions",
    "ExperimentalMethod": "assays", "Assay": "assays",
    "ImagingModality": "modalities", "ElectrophysiologyModality": "modalities",
}
# entity label -> extracted_type of a mention (a resource the repository names)
LABEL_TO_MENTION_TYPE = {"Dataset": "dataset", "Software": "software_library",
                         "DataFormat": "schema", "Publication": "publication"}


# ------------------------------------------------------------------ grounding

def strip_markup(text: str) -> str:
    """Markdown links/images -> their text, <url> -> url, backslash escapes, BibTeX braces."""
    t = re.sub(r"!?\[([^\]\n]*)\]\([^)\n]*\)", r"\1", text)
    t = re.sub(r"!?\[([^\]\n]+)\]\[[^\]\n]*\]", r"\1", t)    # reference-style links [text][ref]
    t = re.sub(r"`([^`<\n]+?)\s*<[^>\n]+>`_{1,2}", r"\1", t)    # reStructuredText links
    t = re.sub(r"<(https?://[^>\s]+)>", r"\1", t)
    t = re.sub(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>\n]*)?/?>", "", t)   # HTML tags
    t = re.sub(r"\\([\\_*\[\]()#.!{}-])", r"\1", t)
    return re.sub(r"[{}]", "", t)


def normalise(text: str, markup: bool = True) -> str:
    """markup=False also strips markdown link syntax, escapes and braces."""
    t = unicodedata.normalize("NFKC", text or "")
    if not markup:
        t = strip_markup(t)
    t = t.replace("­", "")
    t = re.sub(r"[‘’‚‛]", "'", t)
    t = re.sub(r"[“”„‟]", '"', t)
    t = re.sub(r"[‐-―]", "-", t)
    t = re.sub(r"[*`]", "", t)               # markdown emphasis / code marks are not content
    t = re.sub(r"[#>|]", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()


class Grounder:
    def __init__(self, source_text: str):
        self.norm = normalise(source_text)                    # as written (markdown kept)
        self.plain = normalise(source_text, markup=False)     # visible text (links -> their text)
        self.removed: list[dict] = []

    def has(self, quote: str, fuzzy: float = 0.95) -> bool:
        """A quote is grounded if it matches the source as written or its visible text."""
        return self._has(normalise(quote), self.norm, fuzzy) or \
            self._has(normalise(quote, markup=False), self.plain, fuzzy)

    @staticmethod
    def _has(q: str, norm: str, fuzzy: float) -> bool:
        if not q or (len(q) == 1 and not q.isalpha()):
            return False
        if len(q) < 3:   # one-letter languages (R, C) and short names: whole word only   # short names (h5, Qt, MR, T2, CT): whole-word match only
            return re.search(rf"(?<![a-z0-9]){re.escape(q)}(?![a-z0-9])", norm) is not None
        if q in norm:
            return True
        if len(q) < 20 or fuzzy >= 1:
            return False
        # tolerate small extraction noise: best window of the same length
        first = q.split(" ")[0]
        for m in re.finditer(re.escape(first), norm):
            window = norm[m.start(): m.start() + len(q) + 10]
            if SequenceMatcher(None, q, window[:len(q)]).ratio() >= fuzzy:
                return True
        return False

    def keep(self, field: str, quote: str, value=None) -> bool:
        ok = bool(quote) and self.has(quote)
        if not ok:
            self.removed.append({"field": field, "value": value, "quote": quote,
                                 "reason": "quote not found in source text" if quote else "no quote"})
        return ok

    def mentioned(self, field: str, label: str) -> bool:
        ok = self.has(label, fuzzy=1)
        if not ok:
            self.removed.append({"field": field, "value": label, "reason": "label not found in source text"})
        return ok


# ------------------------------------------------------------- reading checks

def validate_reading(r: dict) -> list[str]:
    """Light structural validation (jsonschema when installed)."""
    try:
        import jsonschema
        v = jsonschema.Draft202012Validator(READING_SCHEMA)
        return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in v.iter_errors(r)][:20]
    except ImportError:
        missing = [k for k in READING_SCHEMA["required"] if k not in r]
        return [f"missing {k}" for k in missing]


def coerce_reading(r: dict) -> dict:
    """Fill gaps a weaker model leaves, so a reading with one bad field is not lost."""
    out = {}
    for k, spec in READING_SCHEMA["properties"].items():
        v = r.get(k)
        t = spec.get("type")
        if t == "array":
            v = v if isinstance(v, list) else []
            if spec["items"].get("enum"):
                v = [x for x in v if x in spec["items"]["enum"]]
            elif spec["items"].get("type") == "object":
                props = spec["items"]["properties"]
                v = [{p: (x.get(p) if not isinstance(x.get(p), type(None)) else ("" if props[p].get("type") == "string" else 0.5))
                      for p in props} for x in v if isinstance(x, dict)]
                if "label" in props and props["label"].get("enum"):
                    v = [x if x["label"] in props["label"]["enum"] else {**x, "label": "Other"} for x in v]
                if "role" in props:
                    v = [x if x.get("role") in props["role"]["enum"] else {**x, "role": "other"} for x in v]
        elif t == "boolean":
            v = bool(v)
        elif t == "number":
            try:
                v = max(0.0, min(1.0, float(v)))
            except (TypeError, ValueError):
                v = 0.5
        else:
            v = "" if v is None else str(v)
            if spec.get("enum") and v not in spec["enum"]:
                v = {"extracted_type": "tool", "primary_domain": "other"}.get(k, spec["enum"][0])
        out[k] = v
    return out


# ------------------------------------------------------------------ the record

SPDX = "https://spdx.org/licenses/{}.html"


def record_id(s) -> str:
    return f"github:{s.full_name.lower()}@{s.head_sha[:12]}"


def build_record(s, reading: Optional[dict], meta: Optional[dict], domain: dict) -> tuple[dict, dict]:
    """Return (BKR record, grounding report)."""
    g = Grounder(s.source_text)
    r = s.repo
    rid = record_id(s)
    rec: dict = {"record_id": rid, "name": s.name, "url": s.html_url}
    not_found: list[str] = []
    field_evidence: list[dict] = []

    def evid(field, quote):
        field_evidence.append({"field": field, "quote": quote, "document": s.permalink(s.readme["path"]) if s.readme and normalise(quote) in normalise(s.readme["text"]) else f"{s.html_url}@{s.head_sha}"})

    # ---- type + description
    etype = (reading or {}).get("extracted_type") or "tool"
    rec["extracted_type"] = etype if etype in EXTRACTED_TYPES else "tool"
    desc = (reading or {}).get("description") or r.get("description")
    if desc:
        rec["description"] = desc.strip()
    else:
        not_found.append("description")
    if r.get("description"):
        evid("description", r["description"])

    # ---- identifiers: the repository URL, plus DOIs / RRIDs stated in the text
    ids = [{"value": s.html_url, "scheme": "URL", "resolves_through": "GitHub"}]
    for d in snap_mod.dois(s.source_text)[:10]:
        ids.append({"value": d, "scheme": "DOI", "resolves_through": "doi.org"})
        evid("stable_identifiers", d)
    for rr in snap_mod.rrids(s.source_text):
        ids.append({"value": rr, "scheme": "RRID", "resolves_through": "scicrunch.org"})
        evid("stable_identifiers", rr)
    rec["stable_identifiers"] = ids

    # ---- licence + access (GitHub states both)
    spdx = ((r.get("license") or {}).get("spdx_id") or "")
    if spdx and spdx not in ("NOASSERTION", "OTHER"):
        rec["license"] = SPDX.format(spdx)
        evid("license", f"License: {spdx}")
    elif r.get("license"):
        rec["license"] = r["license"].get("name") or "license file present (not recognised by GitHub)"
    else:
        not_found.append("license")
    rec["access"] = {"level": "open", "request_url": s.html_url}

    # ---- owners: the GitHub owner, CITATION.cff authors (creators)
    own = r.get("owner") or {}
    owners = []
    if own.get("login"):
        owners.append({"name": own["login"], "agent_type": "organization" if own.get("type") == "Organization" else "person",
                       "role": "owner", "identifier": own.get("html_url")})
    for a in snap_mod.citation_authors(s.citation_cff):
        owners.append({"name": a["name"], "agent_type": "person", "role": "creator",
                       "identifier": a.get("orcid"), "affiliation": a.get("affiliation")})
    if owners:
        rec["owners"] = owners

    # ---- versions: releases (or tags), oldest first so previousVersion chains run forward
    versions = []
    for rel in reversed(s.releases[:30]):
        if not rel.get("tag"):
            continue
        v = {"version": rel["tag"], "status": "released"}
        if rel.get("published_at"):
            v["release_date"] = rel["published_at"][:10]
        if rel.get("commit"):
            v["commit"] = rel["commit"]
        versions.append(v)
    if versions:
        rec["versions"] = versions
    else:
        not_found.append("versions")

    # ---- usage examples: install commands written in the README
    readme = (s.readme or {}).get("text") or ""
    ex = [{"description": "installation command stated in the README", "code": c, "url": s.permalink(s.readme["path"])}
          for c in snap_mod.install_commands(readme)]
    if ex:
        rec["usage_examples"] = ex

    # ---- declared dependencies
    reqs = []
    for d in s.dependencies:
        req = {"statement": f"{d['name']} {d['spec']}".strip() + f" ({d['ecosystem']}, declared in {d['manifest']})",
               "type": "software_dependency", "required_resource": d["name"]}
        if d.get("minimum_version"):
            req["minimum_version"] = d["minimum_version"]
        reqs.append(req)
    if reqs:
        rec["requirements"] = reqs

    # ---- interpretation from the reading, grounded
    kept_entities = []
    if reading:
        for i, e in enumerate(reading.get("entities") or []):
            label = e.get("label") if e.get("label") in ENTITY_LABELS else "Other"
            text = (e.get("text") or "").strip()
            if not text or not g.mentioned(f"entities[{i}].text", text):
                continue
            quote = e.get("quote") or ""
            if quote and not g.has(quote):
                g.removed.append({"field": f"entities[{i}].quote", "value": text, "quote": quote,
                                  "reason": "quote not found; the entity is kept on its surface form"})
                quote = ""
            kept_entities.append({**e, "label": label, "text": text, "quote": quote})

        scope: dict = {"evidence_level": "developer_asserted", "evidence": []}
        if reading.get("scope_statement") and g.keep("applicability.declared[0]", reading.get("scope_quote", ""), reading["scope_statement"]):
            scope["statement"] = reading["scope_statement"]
            scope["evidence"].append({"quote": reading["scope_quote"], "document": f"{s.html_url}@{s.head_sha}"})
        for e in kept_entities:
            dim = LABEL_TO_DIMENSION.get(e["label"])
            if dim and e["role"] in ("studied_subject", "method_used", "input_data", "implemented_here", "other"):
                if e["text"] not in [c["label"] for c in scope.get(dim, [])]:
                    scope.setdefault(dim, []).append({"label": e["text"]})
        for i, t in enumerate(reading.get("tasks") or []):
            if t.get("label") and g.mentioned(f"tasks[{i}]", t["label"]):
                scope.setdefault("tasks", []).append({"label": t["label"]})
        topics = [t for t in (r.get("topics") or [])]
        if topics:
            scope["topics"] = [{"label": t} for t in topics]
        if not scope["evidence"]:
            scope.pop("evidence")
        dims = [k for k in scope if k not in ("evidence_level", "evidence")]
        if dims:
            rec["applicability"] = {"declared": [scope]}
        else:
            not_found.append("applicability")

        for direction in ("inputs", "outputs"):
            items = []
            for i, io in enumerate(reading.get(direction) or []):
                if io.get("name") and g.keep(f"{direction}[{i}]", io.get("quote", ""), io["name"]):
                    items.append({k: v for k, v in {"name": io["name"], "format": io.get("format") or None,
                                                    "description": io.get("description") or None}.items() if v})
                    evid(f"{direction}[{len(items) - 1}]", io["quote"])
            if items:
                rec[direction] = items
            else:
                not_found.append(direction)
        lims = []
        for i, l in enumerate(reading.get("limitations") or []):
            if l.get("statement") and g.keep(f"limitations[{i}]", l.get("quote", ""), l["statement"]):
                lims.append({"statement": l["statement"]})
                evid(f"limitations[{len(lims) - 1}]", l["quote"])
        if lims:
            rec["limitations"] = lims
        else:
            not_found.append("limitations")

        mentions, seen = [], set()
        for e in kept_entities:
            mt = LABEL_TO_MENTION_TYPE.get(e["label"])
            if mt and e["text"].lower() not in seen and e["text"].lower() != s.name.lower():
                seen.add(e["text"].lower())
                mentions.append({"name": e["text"], "extracted_type": mt})
        if mentions:
            rec["mentions"] = mentions
    else:
        not_found += ["applicability", "inputs", "outputs", "limitations"]

    # ---- provenance block (BKR): source documents, extraction run, review state
    rec["provenance"] = {
        "source_documents": [{"title": f"{s.full_name} repository snapshot",
                              "identifier": f"{s.html_url}@{s.head_sha}",
                              "url": f"{s.html_url}/tree/{s.head_sha}", "version": s.head_sha}],
        "extraction": {
            "pipeline": "github2kg", "pipeline_version": __version__,
            "model_name": (meta or {}).get("model_served") or (meta or {}).get("model_requested") or None,
            "model_provider": (meta or {}).get("provider"),
            "model_version": (meta or {}).get("model_digest") or (meta or {}).get("response_id") or None,
            "timestamp": (meta or {}).get("completed_at") or s.harvest_ended_at,
            "snapshot_id": f"{s.full_name}@{s.head_sha}",
        },
        "review": {"status": "unreviewed", "confidence": round(float(domain.get("domain_confidence", 0.5)), 3)},
        "field_evidence": [fe for fe in field_evidence if g.has(fe["quote"])],
    }
    rec["provenance"]["extraction"] = {k: v for k, v in rec["provenance"]["extraction"].items() if v is not None}
    rec["not_found_fields"] = sorted(set(not_found))
    looked = ["description", "license", "versions", "applicability", "inputs", "outputs", "limitations"]
    rec["field_completeness"] = round(1 - len([f for f in looked if f in not_found]) / len(looked), 3)
    return rec, {"removed": g.removed, "entities": kept_entities}


_SCHEMA = None


def validate_record(rec: dict) -> list[str]:
    """Validate against the copied BKR extraction schema (needs jsonschema)."""
    global _SCHEMA
    try:
        import jsonschema
    except ImportError:
        return []
    if _SCHEMA is None:
        _SCHEMA = json.loads((SCHEMA_DIR / "bkr-resource-extraction.schema.json").read_text())
    v = jsonschema.Draft202012Validator(_SCHEMA)
    return [f"{'/'.join(map(str, e.path))}: {e.message}" for e in v.iter_errors({"extracted_resources": [rec]})]
