"""SHACL gate: the copied BKR policy shapes over the graph + ontologies (needs pyshacl).

As in structsense, source silence is a finding, not a defect: a repository that states
no licence (CitableResourceShape) or no applicability (ScopedResourceShape, when the
record lists `applicability` in not_found_fields) is reported, not failed. Warnings are
reported. Anything else is a violation and fails the gate (exit 1).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF

from github2kg.config import SCHEMA_DIR

SH = Namespace("http://www.w3.org/ns/shacl#")
BKR = Namespace("https://brainkb.org/resource/")
SOURCE_SILENCE = {"CitableResourceShape"}
ABSENCE = {"ScopedResourceShape": "applicability"}


def _declared_absent(data: Graph, focus, field: str) -> bool:
    for rec in data.subjects(BKR.describesResource, focus):
        if (rec, BKR.notFoundField, Literal(field)) in data:
            return True
    return (focus, URIRef("http://purl.org/dc/terms/identifier"), None) in data and any(
        str(o).startswith("mentioned/") for o in data.objects(focus, URIRef("http://purl.org/dc/terms/identifier")))


def validate(ttl: str | Path) -> dict:
    try:
        from pyshacl import validate as shacl
    except ImportError:
        raise SystemExit("validation needs pyshacl: pip install 'github2kg[validate]'")
    data = Graph().parse(ttl, format="turtle")
    onto = Graph()
    onto.parse(SCHEMA_DIR / "brainkb_resource_ontology.owl", format="xml")
    onto.parse(SCHEMA_DIR / "github2kg_extension.ttl", format="turtle")
    shapes = Graph().parse(SCHEMA_DIR / "brainkb_resource_shapes.ttl", format="turtle")
    _, results, _ = shacl(data, shacl_graph=shapes, ont_graph=onto, inference="none",
                          advanced=True, allow_warnings=True)
    out = {"violations": [], "findings": [], "warnings": [], "triples": len(data)}
    for r in results.subjects(RDF.type, SH.ValidationResult):
        shape = str(results.value(r, SH.sourceShape) or "")
        sev = results.value(r, SH.resultSeverity)
        focus = results.value(r, SH.focusNode)
        # property shapes are blank nodes: find the node shape that owns them
        owner = next((str(s) for s in shapes.subjects(SH.property, results.value(r, SH.sourceShape))), shape)
        name = owner.rsplit("/", 1)[-1]
        item = {"shape": name, "focus": str(focus), "message": str(results.value(r, SH.resultMessage) or ""),
                "path": str(results.value(r, SH.resultPath) or "")}
        if name in SOURCE_SILENCE or (name in ABSENCE and _declared_absent(data, focus, ABSENCE[name])):
            out["findings"].append(item)
        elif sev == SH.Violation:
            out["violations"].append(item)
        else:
            out["warnings"].append(item)
    out["summary"] = {k: dict(Counter(i["shape"] for i in v)) for k, v in out.items() if isinstance(v, list)}
    out["ok"] = not out["violations"]
    return out


def main(path: str) -> int:
    rep = validate(path)
    print(json.dumps(rep["summary"], indent=2))
    for v in rep["violations"][:20]:
        print(f"VIOLATION {v['shape']} {v['focus']}: {v['message']}")
    print(f"{len(rep['violations'])} violations, {len(rep['findings'])} source-silence findings, "
          f"{len(rep['warnings'])} warnings over {rep['triples']} triples")
    return 0 if rep["ok"] else 1
