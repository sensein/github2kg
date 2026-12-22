"""Tool-backed concept mapping of scope labels through EBI OLS4 (exact matches only).

Same policy as structsense: a mapping is published only when a retrieval tool found it.
Exact label match -> relation exact, synonym match -> close (both 'accepted', the
structsense accepted tiers); two different terms at the best tier -> 'ambiguous' with no
IRI; nothing -> no mapping (the label stays, unmapped). The LLM never supplies an IRI.
"""
from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from github2kg import __version__

OLS = "https://www.ebi.ac.uk/ols4/api/search"
# BKR scope dimension -> ontologies (structsense concept_routing / label_routing)
ROUTING = {
    "species": ["ncbitaxon"],
    "anatomical_structures": ["uberon"],
    "cell_types": ["cl"],
    "developmental_stages": ["uberon", "mmusdv", "hsapdv"],
    "assays": ["obi", "efo"],
    "modalities": ["obi", "efo"],
    "conditions": ["mondo", "doid"],
}


def _search(label: str, ontologies: list[str], timeout: int) -> list[dict]:
    q = urlencode({"q": label, "ontology": ",".join(ontologies), "exact": "true", "rows": 10,
                   "fieldList": "iri,label,obo_id,ontology_name,synonym,is_obsolete"})
    try:
        with urlopen(Request(f"{OLS}?{q}", headers={"User-Agent": f"github2kg/{__version__}"}), timeout=timeout) as r:
            return (json.loads(r.read()).get("response") or {}).get("docs") or []
    except (HTTPError, URLError, ValueError, TimeoutError):
        return []


def map_label(dim: str, label: str, timeout: int = 20) -> dict | None:
    onts = ROUTING.get(dim)
    if not onts:
        return None
    docs = [d for d in _search(label, onts, timeout) if not d.get("is_obsolete")]
    low = label.strip().lower()
    exact = [d for d in docs if (d.get("label") or "").lower() == low]
    syn = [d for d in docs if low in [s.lower() for s in (d.get("synonym") or [])]]
    tier, hits = ("exact", exact) if exact else ("close", syn)
    iris = list(dict.fromkeys(d["iri"] for d in hits))
    if not iris:
        return None
    if len(iris) > 1:
        return {"status": "ambiguous", "method": "exact_lexical", "relation": tier, "provenance_raw": "tool",
                "concept_label": "; ".join(f"{d.get('obo_id')} {d.get('label')}" for d in hits[:5])}
    d = hits[0]
    return {"concept_iri": d["iri"], "concept_id": d.get("obo_id"), "concept_label": d.get("label"),
            "ontology": (d.get("ontology_name") or "").upper(), "relation": tier, "status": "accepted",
            "method": "exact_lexical", "provenance_raw": "tool", "confidence": 1.0 if tier == "exact" else 0.9}


def map_record(rec: dict, timeout: int = 20) -> dict:
    """{(dimension, label.lower()): mapping} for every scope concept the routing covers."""
    out = {}
    for scope in (rec.get("applicability") or {}).get("declared") or []:
        for dim in ROUTING:
            for c in scope.get(dim) or []:
                key = (dim, c["label"].lower())
                if key not in out:
                    m = map_label(dim, c["label"], timeout)
                    if m:
                        out[key] = m
    return out
