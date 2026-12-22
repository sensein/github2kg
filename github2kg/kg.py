"""Record + snapshot -> RDF (Turtle), BKR-aligned, with full provenance.

The BKR part is produced by structsense's converter (vendor/bkr_convert.py, unchanged
logic), so a repository record is shaped exactly like a resource record structsense
extracts from a paper. github2kg then adds, for the same resource:

* harvest provenance: a prov:Activity (github2kg harvest) that used the GitHub API
  responses (each a prov:Entity with its URL and retrieval time) and generated the
  snapshot text (ner:DocumentVersion, sha256, media type), pinned to the commit;
* the domain classification (g2k:DomainClassification) with its method, model agent,
  confidence, rationale and verbatim evidence;
* LLM-classified entities as ner:EntityMention -> ner:EntityClassification ->
  Named Entity Ontology class, with their quote and role;
* datasets used in code: bkr:ResourceRelation (relation-type Requires when loaded in
  code, References when only named in documentation) to a dcat:Dataset, each anchored
  by ner:EntityMention of the code line at a commit permalink;
* bkr:hasDependency to each declared dependency;
* optional OLS lookups for scope concepts (tool-backed mappings only).
"""
from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Optional

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS, XSD

from github2kg import __version__
from github2kg.config import SCHEMA_DIR
from github2kg.domains import DOMAIN_NS, NEURO_SUBDOMAINS, PRIMARY_DOMAINS
from github2kg.llm.reading import ENTITY_LABELS
from github2kg.vendor import bkr_convert

BKR = Namespace("https://brainkb.org/resource/")
NER = Namespace("https://brainkb.org/ner/")
PROV = Namespace("http://www.w3.org/ns/prov#")
DCT = Namespace("http://purl.org/dc/terms/")
DCAT = Namespace("http://www.w3.org/ns/dcat#")
ADMS = Namespace("http://www.w3.org/ns/adms#")
SOSA = Namespace("http://www.w3.org/ns/sosa/")
NIDM = Namespace("http://purl.org/nidash/nidm#")
# The package was renamed from git2kg to github2kg. The namespace, agent IRIs and labels written
# into graphs keep the old name, so existing stores and queries still join with new output.
G2K = Namespace("https://brainkb.org/git2kg/")
DOM = Namespace(DOMAIN_NS)

_TYPE_MAP = None



def _u(url: str) -> URIRef:
    """URIRef for a web URL, percent-encoding characters Turtle cannot carry (spaces in file paths)."""
    from urllib.parse import quote
    return URIRef(quote(url, safe=":/?#[]@!$&'()*+,;=%-._~"))

def type_map():
    global _TYPE_MAP
    if _TYPE_MAP is None:
        _TYPE_MAP = bkr_convert.load_type_map(SCHEMA_DIR / "brainkb_resource_ontology.owl")
    return _TYPE_MAP


def norm_name(name: str) -> str:
    """structsense resource_kg.norm_name: the cross-paper resource identity key."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9+#.\- ]", " ", str(name).lower())).strip(" .-")


def repo_key(full_name: str) -> str:
    return f"github.com/{full_name.lower()}"


def resource_iri(cfg: dict, full_name: str, name: str) -> URIRef:
    """The resource node, as the converter mints it (stable across snapshots)."""
    conv = bkr_convert.Converter(cfg["kg"]["instance_base"], {}, id_style="uuid")
    key = norm_name(name) if cfg["kg"].get("resource_key") == "name" else repo_key(full_name)
    return conv.iri("resource", key)


def snapshot_document_id(s) -> str:
    return f"{s.html_url}@{s.head_sha}"


def lit(v, dt=None):
    return Literal(v, datatype=dt) if dt else Literal(v)


def bind(g: Graph):
    for p, ns in [("bkr", BKR), ("ner", NER), ("prov", PROV), ("dcterms", DCT), ("dcat", DCAT),
                  ("adms", ADMS), ("sosa", SOSA), ("nidm", NIDM), ("g2k", G2K), ("g2kdom", DOM),
                  ("skos", SKOS), ("owl", OWL), ("bkrls", Namespace("https://brainkb.org/resource/lifesci/")),
                  ("schema", Namespace("https://schema.org/")), ("dqv", Namespace("http://www.w3.org/ns/dqv#"))]:
        g.bind(p, ns)


def domain_scheme() -> Graph:
    """The domain vocabulary as SKOS (emitted once into the combined graph)."""
    g = Graph()
    bind(g)
    scheme = URIRef(DOMAIN_NS)
    g.add((scheme, RDF.type, SKOS.ConceptScheme))
    g.add((scheme, RDFS.label, lit("git2kg research domains")))
    for k, label in PRIMARY_DOMAINS.items():
        c = DOM[k]
        g.add((c, RDF.type, SKOS.Concept)); g.add((c, SKOS.prefLabel, Literal(label, lang="en")))
        g.add((c, SKOS.inScheme, scheme)); g.add((c, SKOS.topConceptOf, scheme))
        g.add((c, SKOS.notation, lit(k)))
    for k, (label, words) in NEURO_SUBDOMAINS.items():
        c = DOM[f"neuroscience/{k}"]
        g.add((c, RDF.type, SKOS.Concept)); g.add((c, SKOS.prefLabel, Literal(label, lang="en")))
        g.add((c, SKOS.inScheme, scheme)); g.add((c, SKOS.broader, DOM["neuroscience"]))
        g.add((c, SKOS.notation, lit(k)))
        g.add((c, SKOS.scopeNote, Literal("keywords: " + ", ".join(words), lang="en")))
    return g


class RepoGraphBuilder:
    def __init__(self, cfg: dict, s, rec: dict, reading: Optional[dict], meta: Optional[dict],
                 domain: dict, grounding: dict, ols_mappings: Optional[dict] = None):
        self.cfg, self.s, self.rec, self.reading, self.meta = cfg, s, rec, reading, meta
        self.domain, self.grounding = domain, grounding
        base = cfg["kg"]["instance_base"]
        self.snap_doc_id = snapshot_document_id(s)
        key_fn = ((lambda r: norm_name(r["name"])) if cfg["kg"].get("resource_key") == "name"
                  else (lambda r: repo_key(s.full_name)))
        self.ns_uuid = uuid.uuid5(uuid.NAMESPACE_URL, base)
        self.base = Namespace(base)
        snap_node = self.iri("snapshot-document", s.full_name, s.head_sha)
        self.conv = bkr_convert.Converter(base, type_map(), emit_skos=True, resource_key=key_fn,
                                          documents={self.snap_doc_id: str(snap_node)})
        self.g = self.conv.g
        bind(self.g)
        self.snap_node = snap_node
        self.ols = ols_mappings or {}

    def iri(self, *parts) -> URIRef:
        key = "/".join(bkr_convert.slug(p) for p in parts)
        return self.base[str(uuid.uuid5(self.ns_uuid, key))]

    def add(self, *t):
        self.g.add(t)

    # ------------------------------------------------------------------ build
    def build(self) -> Graph:
        for dim_rec in ((self.rec.get("applicability") or {}).get("declared") or []):
            self._attach_ols(dim_rec)
        res = self.conv.convert(self.rec)
        self.res = res
        self.record = self.conv.iri(self.rec["record_id"], "record")
        self.extraction = self.conv.iri(self.rec["record_id"], "extraction")
        self._harvest_provenance()
        self._resource_facts()
        self._domain()
        self._entities()
        self._datasets()
        self._dependencies()
        self._labels()
        return self.g

    _LABEL_SOURCES = (DCT.title, BKR.resourceName, SKOS.prefLabel, NER.normalizedEntityLabel,
                      Namespace("https://schema.org/").name, BKR.versionIdentifier,
                      BKR.identifierValue, SKOS.notation, Namespace("http://xmlns.com/foaf/0.1/").name)

    def _labels(self):
        """Every UUID node gets an rdfs:label so the graph is readable in any viewer."""
        g = self.g
        for subj in set(g.subjects(RDF.type, None)):
            if not isinstance(subj, URIRef) or (subj, RDFS.label, None) in g:
                continue
            for p in self._LABEL_SOURCES:
                o = g.value(subj, p)
                if o is not None:
                    g.add((subj, RDFS.label, lit(str(o)[:200])))
                    break
            else:
                t = g.value(subj, RDF.type)
                frag = re.split(r"[/#]", str(t))[-1] if t is not None else "node"
                g.add((subj, RDFS.label, lit(f"{self.s.name}: {frag}")))

    def _attach_ols(self, scope: dict):
        for dim, concepts in scope.items():
            if not isinstance(concepts, list):
                continue
            for c in concepts:
                if isinstance(c, dict) and c.get("label") and (dim, c["label"].lower()) in self.ols:
                    c["mapped"] = [self.ols[(dim, c["label"].lower())]]

    # ------------------------------------------------------------- provenance
    def _agent(self) -> URIRef:
        a = URIRef(f"{self.cfg['kg']['instance_base']}agent/git2kg/{__version__}")
        self.add(a, RDF.type, PROV.SoftwareAgent); self.add(a, RDF.type, NER.PipelineAgent)
        self.add(a, RDFS.label, lit(f"git2kg {__version__}")); self.add(a, NER.agentVersion, lit(__version__))
        self.add(a, NIDM.NIDM_0000122, lit(__version__))
        self.add(a, RDFS.seeAlso, URIRef("https://brainkb.org/git2kg/"))
        return a

    def _harvest_provenance(self):
        s, g = self.s, self.g
        agent = self._agent()
        self.agent = agent
        # the converter's pipeline agent is the same software; say so
        pipe = self.conv.iri("agent", "git2kg")
        self.add(pipe, OWL.sameAs, agent)

        act = self.iri("harvest", s.full_name, s.head_sha)
        self.harvest = act
        self.add(act, RDF.type, PROV.Activity); self.add(act, RDF.type, NER.DocumentIngestionActivity)
        self.add(act, RDFS.label, lit(f"git2kg harvest of {s.full_name} at {s.head_sha[:12]}"))
        self.add(act, PROV.startedAtTime, lit(s.harvest_started_at, XSD.dateTime))
        self.add(act, PROV.endedAtTime, lit(s.harvest_ended_at, XSD.dateTime))
        self.add(act, PROV.wasAssociatedWith, agent)

        # the repository at the commit (a code version), and the composed snapshot text
        commit = URIRef(f"{s.html_url}/commit/{s.head_sha}")
        self.add(commit, RDF.type, NER.CodeVersion); self.add(commit, RDF.type, PROV.Entity)
        self.add(commit, RDFS.label, lit(f"{s.full_name}@{s.head_sha}"))
        self.add(commit, G2K.commitSha, lit(s.head_sha))
        if s.head_commit_date:
            self.add(commit, G2K.commitDate, lit(s.head_commit_date, XSD.dateTime))
        self.add(commit, G2K.branch, lit(s.default_branch))
        self.add(self.res, G2K.harvestedAtCommit, commit)

        doc = self.snap_node
        self.add(doc, RDF.type, NER.DocumentVersion)
        self.add(doc, NER.mediaType, lit("text/plain"))
        self.add(doc, NER.checksum, lit(f"sha256:{s.source_sha256}"))
        self.add(doc, G2K.characterCount, lit(len(s.source_text), XSD.integer))
        if self.cfg["store"].get("keep_snapshots"):
            self.add(doc, G2K.storedAt, lit(f"snapshots/{s.full_name.lower().replace('/', '__')}/{s.head_sha}/source.txt"))
        else:
            self.add(doc, RDFS.comment, lit("snapshot text not retained on disk (store.keep_snapshots = false); "
                                            "the sha256 checksum and the commit pin exactly what was read"))
        self.add(doc, PROV.wasGeneratedBy, act)
        self.add(doc, PROV.wasDerivedFrom, commit)
        self.add(doc, DCT.source, URIRef(s.html_url))
        self.add(doc, RDFS.comment, lit("git2kg snapshot text: GitHub metadata lines, then README, CITATION.cff and "
                                        "codemeta.json at the commit. Every quote in this record was checked against it."))
        for w in s.warnings:
            self.add(doc, RDFS.comment, lit(f"harvest warning: {w}"))
        if s.readme:
            rd = _u(s.permalink(s.readme["path"]))
            self.add(rd, RDF.type, NER.DocumentVersion); self.add(rd, NER.mediaType, lit("text/markdown"))
            self.add(rd, NER.checksum, lit("sha256:" + hashlib.sha256(s.readme["text"].encode()).hexdigest()))
            self.add(rd, G2K.gitBlobSha, lit(s.readme.get("sha") or ""))
            self.add(rd, DCT.isPartOf, commit); self.add(doc, PROV.wasDerivedFrom, rd)
        for c in s.api_calls:
            e = URIRef(c["url"]) if c["url"].startswith("http") else self.iri("api", c["url"])
            resp = self.iri("api-response", c["url"], c["requested_at"])
            self.add(resp, RDF.type, PROV.Entity)
            self.add(resp, PROV.hadPrimarySource, e)
            self.add(resp, PROV.generatedAtTime, lit(c["requested_at"], XSD.dateTime))
            self.add(resp, G2K.httpStatus, lit(int(c["status"]), XSD.integer))
            self.add(act, PROV.used, resp)
            if c["status"] < 400:
                self.add(doc, PROV.wasDerivedFrom, resp)

        # the extraction (converter's bkr:AutomatedExtraction) used the snapshot text
        ext = self.extraction
        self.add(ext, PROV.used, doc)
        self.add(ext, PROV.wasInformedBy, act)
        m = self.meta or {}
        if m:
            if m.get("requested_at"):
                self.add(ext, PROV.startedAtTime, lit(m["requested_at"], XSD.dateTime))
            self.add(ext, G2K.promptVersion, lit(m.get("prompt_version", "")))
            self.add(ext, G2K.promptChecksum, lit(f"sha256:{m.get('prompt_sha256', '')}"))
            self.add(ext, G2K.temperature, lit(float(m.get("temperature", 0.0)), XSD.decimal))
            if m.get("endpoint"):
                self.add(ext, G2K.endpoint, lit(m["endpoint"]))
            for k in ("input_tokens", "output_tokens"):
                v = (m.get("usage") or {}).get(k)
                if v is not None:
                    self.add(ext, G2K[k.replace("_t", "T")], lit(int(v), XSD.integer))
            model = self.conv.iri("agent", m.get("model_served") or m.get("model_requested"))
            for k, p in (("model_digest", G2K.modelDigest), ("model_parameter_size", G2K.modelParameterSize),
                         ("model_quantization", G2K.modelQuantization), ("model_family", G2K.modelFamily),
                         ("model_requested", G2K.modelRequested)):
                if m.get(k):
                    self.add(model, p, lit(str(m[k])))
            self.add(model, RDF.type, PROV.SoftwareAgent)
            self.add(ext, PROV.wasAssociatedWith, agent)
            self._reader_provenance(ext, model, agent, m)
        else:
            self.add(ext, RDF.type, BKR.AutomatedExtraction)
            self.add(ext, PROV.wasAssociatedWith, agent)
            self.add(self.record, PROV.wasGeneratedBy, ext)
            self.add(self.record, PROV.wasAttributedTo, agent)
            self.add(ext, RDFS.comment, lit("no LLM: fields from GitHub metadata and keyword heuristics only"))
        self.add(ext, PROV.endedAtTime, lit((m or {}).get("completed_at") or s.harvest_ended_at, XSD.dateTime))
        self.add(ext, BKR.usedResource, doc)
        for rm in self.grounding.get("removed") or []:
            self.add(self.record, G2K.groundingRemoval,
                     lit(f"{rm['field']}: {rm.get('value') or ''} ({rm['reason']})"[:500]))

    def _reader_provenance(self, ext, model, agent, m: dict):
        """Who read the repository, on whose behalf, when, and every check of the reading."""
        rid = self.rec["record_id"]
        self.add(model, RDF.type, NER.LanguageModelAgent)
        self.add(model, RDFS.label, lit(m.get("model_served") or m.get("model_requested") or "model"))
        self.add(ext, PROV.wasAssociatedWith, model)
        reader = None
        if m.get("reader_agent"):
            reader = self.conv.iri("agent", m["reader_agent"])
            self.add(reader, RDF.type, PROV.SoftwareAgent)
            self.add(reader, RDFS.label, lit(m["reader_agent"]))
            self.add(reader, G2K.usesModel, model)
            self.add(ext, PROV.wasAssociatedWith, reader)
            if m.get("orchestrator"):
                orch = self.conv.iri("agent", m["orchestrator"])
                self.add(orch, RDF.type, PROV.SoftwareAgent)
                self.add(orch, RDFS.label, lit(m["orchestrator"]))
                self.add(reader, PROV.actedOnBehalfOf, orch)
        if m.get("reading_sha256"):
            rd = self.iri(rid, "reading")
            self.add(rd, RDF.type, PROV.Entity); self.add(rd, RDF.type, G2K.Reading)
            self.add(rd, RDFS.label, lit(f"LLM reading of {self.s.full_name} at {self.s.head_sha[:12]}"))
            self.add(rd, NER.checksum, lit(f"sha256:{m['reading_sha256']}"))
            self.add(rd, PROV.wasGeneratedBy, ext)
            self.add(rd, PROV.wasAttributedTo, reader or model)
            if m.get("completed_at"):
                self.add(rd, PROV.generatedAtTime, lit(m["completed_at"], XSD.dateTime))
            self.add(rd, PROV.wasDerivedFrom, self.snap_node)
            self.add(self.record, PROV.wasDerivedFrom, rd)
            for i, c in enumerate(m.get("checks") or []):
                ck = self.iri(rid, "reading-check", i, c.get("checked_at", ""))
                self.add(ck, RDF.type, PROV.Activity); self.add(ck, RDF.type, G2K.ReadingCheck)
                self.add(ck, RDFS.label, lit(f"reading check {i + 1} of {self.s.full_name} ({c.get('reader')})"))
                self.add(ck, PROV.used, rd); self.add(ck, PROV.used, self.snap_node)
                self.add(ck, PROV.wasAssociatedWith, agent)
                self.add(ck, PROV.startedAtTime, lit(c["checked_at"], XSD.dateTime))
                self.add(ck, PROV.endedAtTime, lit(c["checked_at"], XSD.dateTime))
                self.add(ck, G2K.checkPassed, lit(bool(c.get("ok")) and not c.get("ungrounded")))
                self.add(ck, G2K.schemaErrorCount, lit(int(c.get("schema_errors", 0)), XSD.integer))
                self.add(ck, G2K.ungroundedCount, lit(int(c.get("ungrounded", 0)), XSD.integer))
                self.add(ck, G2K.checkedReadingChecksum, lit(f"sha256:{c.get('reading_sha256', '')}"))
                if c.get("reader") and c["reader"] != "ingest gate":
                    self.add(ck, PROV.wasStartedBy, self.conv.iri("agent", c["reader"]))
                self.add(ck, PROV.wasInformedBy, ext)
        if m.get("ingested_at"):
            ing = self.iri(rid, "ingest", m["ingested_at"])
            self.add(ing, RDF.type, PROV.Activity); self.add(ing, RDF.type, G2K.IngestActivity)
            self.add(ing, RDFS.label, lit(f"git2kg ingest of {self.s.full_name} (grounding + graph build)"))
            self.add(ing, PROV.startedAtTime, lit(m["ingested_at"], XSD.dateTime))
            self.add(ing, PROV.wasAssociatedWith, agent)
            self.add(ing, PROV.wasInformedBy, ext)
            self.add(self.record, PROV.wasGeneratedBy, ing)

    def _resource_facts(self):
        s, r = self.s, self.s.repo
        SDO = Namespace("https://schema.org/")
        gh = URIRef(s.html_url)
        # the resource node is a UUID (structsense-compatible); make it readable and linked
        self.add(self.res, RDFS.label, lit(s.name))
        self.add(self.res, SDO.name, lit(s.name))
        self.add(self.res, G2K.repositoryFullName, lit(s.full_name))
        self.add(self.res, SDO.codeRepository, gh)
        self.add(self.res, SDO.sameAs, gh)
        self.add(self.res, RDFS.seeAlso, gh)
        self.add(gh, RDFS.label, lit(f"github.com/{s.full_name}"))
        if r.get("homepage"):
            self.add(self.res, SDO.url, lit(r["homepage"], XSD.anyURI))
        total = sum(v for v in s.languages.values() if isinstance(v, (int, float))) or 0
        for lang, nbytes in s.languages.items():
            self.add(self.res, SDO.programmingLanguage, lit(lang))
            if total and isinstance(nbytes, (int, float)):
                share = self.iri("language-share", s.full_name, s.head_sha, lang)
                self.add(self.res, G2K.hasLanguageShare, share)
                self.add(share, RDF.type, G2K.LanguageShare)
                self.add(share, RDFS.label, lit(f"{s.name}: {lang} {100 * nbytes / total:.1f}%"))
                self.add(share, SDO.programmingLanguage, lit(lang))
                self.add(share, G2K.languageBytes, lit(int(nbytes), XSD.integer))
                self.add(share, G2K.languageFraction, lit(round(nbytes / total, 4), XSD.decimal))
                self.add(share, PROV.wasDerivedFrom, URIRef(f"https://api.github.com/repos/{s.full_name}/languages"))
        for t in r.get("topics") or []:
            self.add(self.res, SDO.keywords, lit(t))
        if r.get("pushed_at"):
            self.add(self.res, SDO.dateModified, lit(r["pushed_at"], XSD.dateTime))
        if s.releases:
            self.add(self.res, SDO.softwareVersion, lit(s.releases[0]["tag"]))
        rel_by_tag = {x["tag"]: x for x in s.releases if x.get("tag")}
        for v in list(self.g.objects(self.res, BKR.hasVersion)):
            tag = next((str(o) for o in self.g.objects(v, BKR.versionIdentifier)), None)
            if not tag:
                continue
            self.add(v, RDFS.label, lit(f"{s.name} {tag}"))
            self.add(v, SDO.softwareVersion, lit(tag))
            rel = rel_by_tag.get(tag)
            if rel and rel.get("html_url"):
                self.add(v, SDO.url, _u(rel["html_url"]))
                self.add(v, RDFS.seeAlso, _u(rel["html_url"]))
            if rel and rel.get("commit"):
                self.add(v, G2K.commitSha, lit(rel["commit"]))
        if r.get("created_at"):
            self.add(self.res, DCT.created, lit(r["created_at"], XSD.dateTime))
        if r.get("fork") and r.get("parent"):
            parent = URIRef(f"https://github.com/{r['parent']}")
            self.add(self.res, PROV.wasDerivedFrom, parent)
        for c in s.contributors:
            if c.get("login") and c.get("type") != "Bot":
                a = self.conv.iri("agent", c["login"])
                self.add(a, RDF.type, PROV.Agent); self.add(a, RDFS.label, lit(c["login"]))
                if c.get("html_url"):
                    self.add(a, RDFS.seeAlso, _u(c["html_url"]))
                self.add(self.res, URIRef("https://schema.org/contributor"), a)

    def _domain(self):
        d, s = self.domain, self.s
        n = self.iri("domain-classification", s.full_name, s.head_sha)
        self.add(n, RDF.type, G2K.DomainClassification); self.add(n, RDF.type, PROV.Entity)
        self.add(self.res, G2K.hasDomainClassification, n)
        self.add(n, G2K.classifiedResource, self.res)
        self.add(n, G2K.primaryDomain, DOM[d["primary_domain"]])
        for sd in d.get("secondary_domains") or []:
            if sd != d["primary_domain"]:
                self.add(n, G2K.secondaryDomain, DOM[sd])
        for sub in d.get("neuroscience_subdomains") or []:
            self.add(n, G2K.subdomain, DOM[f"neuroscience/{sub}"])
        self.add(n, G2K.isNeuroscience, lit(bool(d["is_neuroscience"])))
        self.add(n, G2K.classificationConfidence, lit(round(float(d.get("domain_confidence", 0.5)), 3), XSD.decimal))
        self.add(n, G2K.classificationMethod, lit(d["method"]))
        if d.get("domain_rationale"):
            self.add(n, G2K.classificationRationale, lit(d["domain_rationale"]))
        self.add(n, G2K.keywordScore, lit(int(d.get("keyword_score", 0)), XSD.integer))
        for q in d.get("domain_evidence") or []:
            self.add(n, G2K.evidenceQuote, lit(q))
        self.add(n, PROV.wasDerivedFrom, self.snap_node)
        self.add(n, PROV.generatedAtTime, lit((self.meta or {}).get("completed_at") or s.harvest_ended_at, XSD.dateTime))
        if self.meta:
            self.add(n, PROV.wasGeneratedBy, self.extraction)
            self.add(n, PROV.wasAttributedTo, self.conv.iri("agent", self.meta.get("model_served") or self.meta.get("model_requested")))
        else:
            self.add(n, PROV.wasGeneratedBy, self.harvest)
            self.add(n, PROV.wasAttributedTo, self.agent)
        # shortcut for simple queries
        self.add(self.res, G2K.domain, DOM[d["primary_domain"]])

    def _entities(self):
        rid = self.rec["record_id"]
        cls_act = self.iri("entity-classification-activity", rid)
        ents = self.grounding.get("entities") or []
        if not ents:
            return
        self.add(cls_act, RDF.type, NER.ClassificationActivity)
        self.add(cls_act, PROV.used, self.snap_node)
        if self.meta:
            self.add(cls_act, PROV.wasAssociatedWith, self.conv.iri("agent", self.meta.get("model_served") or self.meta.get("model_requested")))
            self.add(cls_act, PROV.wasInformedBy, self.extraction)
        for i, e in enumerate(ents):
            m = self.iri(rid, "entity-mention", i)
            self.add(m, RDF.type, NER.EntityMention)
            self.add(m, NER.evidenceText, lit(e["quote"] or e["text"]))
            self.add(m, RDFS.label, lit(e["text"]))
            self.add(m, PROV.hadPrimarySource, self.snap_node)
            cl = self.iri(rid, "entity-classification", i)
            self.add(cl, RDF.type, NER.EntityClassification)
            self.add(cl, NER.classifiedAsClass, NER[ENTITY_LABELS[e["label"]]])
            self.add(cl, NER.classificationLabelRaw, lit(e["label"], XSD.string))
            self.add(cl, NER.classificationConfidence, lit(round(float(e.get("confidence", 0.5)), 3), XSD.decimal))
            self.add(cl, PROV.wasGeneratedBy, cls_act)
            self.add(m, NER.hasClassification, cl)
            # one entity node per (label, normalised surface form), shared across repositories
            ent = self.conv.iri("entity", e["label"], norm_name(e["text"]))
            self.add(ent, RDF.type, NER[ENTITY_LABELS[e["label"]]])
            self.add(ent, RDFS.label, lit(e["text"]))
            self.add(ent, NER.normalizedEntityLabel, lit(e["text"]))
            self.add(ent, NER.hasMention, m)
            self.add(m, NER.refersToEntity, ent)
            self.add(self.res, G2K.hasEntity, ent)
            self.add(m, G2K.entityRole, G2K[f"entity-role/{e['role']}"])
            if e["role"] == "implemented_here":
                self.add(self.res, BKR.describedByMention, m)

    def _datasets(self):
        s = self.s
        rid = self.rec["record_id"]
        for h in s.dataset_hits:
            in_code = any(not l["path"].lower().endswith((".md", ".rst", ".txt")) for l in h["locations"])
            ds = self.conv.iri("resource", norm_name(h["name"]))
            self.add(ds, RDF.type, DCAT.Dataset); self.add(ds, RDF.type, BKR.Resource)
            self.add(ds, RDF.type, BKR.DigitalResource)
            self.add(ds, BKR.resourceName, lit(h["name"])); self.add(ds, DCT.title, lit(h["name"]))
            self.add(ds, BKR.extractedType, URIRef("https://brainkb.org/resource/extracted-type/dataset"))
            self.add(ds, G2K.datasetFamily, lit(h["family"]))
            if h.get("url"):
                self.add(ds, BKR.accessURL, lit(h["url"], XSD.anyURI))
            if h.get("identifier"):
                idn = self.conv.iri("dataset-identifier", h["key"])
                self.add(idn, RDF.type, ADMS.Identifier); self.add(idn, RDF.type, BKR.Identifier)
                self.add(idn, SKOS.notation, lit(h["identifier"]))
                self.add(idn, BKR.identifierValue, lit(h["identifier"]))
                if h.get("scheme"):
                    self.add(idn, BKR.identifierScheme, URIRef(f"https://brainkb.org/resource/identifier-type/{h['scheme']}"))
                self.add(ds, ADMS.identifier, idn); self.add(ds, BKR.primaryIdentifier, idn)
            rel = self.iri(rid, "dataset-relation", h["key"])
            self.add(rel, RDF.type, BKR.ResourceRelation)
            self.add(rel, BKR.relationType, URIRef(f"https://brainkb.org/resource/relation-type/{'Requires' if in_code else 'References'}"))
            self.add(rel, BKR.relatedResource, ds)
            self.add(rel, BKR.relationTypeInformation, lit(
                f"{'loaded or referenced in source code' if in_code else 'named in documentation files'} "
                f"(git2kg detector: {h['detector']})"))
            self.add(rel, G2K.usageRole, URIRef("https://brainkb.org/resource/usage-role/input_data"))
            self.add(rel, PROV.wasGeneratedBy, self.harvest)
            self.add(self.res, BKR.hasRelation, rel)
            self.add(self.res, BKR.mentions, ds)
            if in_code:
                self.add(self.res, G2K.usesDataset, ds)
            for j, loc in enumerate(h["locations"]):
                m = self.iri(rid, "dataset-mention", h["key"], j)
                self.add(m, RDF.type, NER.EntityMention)
                self.add(m, NER.evidenceText, lit(loc["text"]))
                f = _u(loc["permalink"].split("#")[0])
                self.add(f, RDF.type, NER.DocumentVersion); self.add(f, DCT.isPartOf, URIRef(f"{s.html_url}/commit/{s.head_sha}"))
                self.add(m, PROV.hadPrimarySource, f)
                place = self.iri(rid, "code-location", h["key"], j)
                self.add(place, RDF.type, PROV.Location)
                self.add(place, RDFS.label, lit(f"{loc['path']} {loc['location']}"))
                self.add(place, RDFS.seeAlso, _u(loc["permalink"]))
                self.add(m, PROV.atLocation, place)
                self.add(rel, BKR.evidencedByMention, m)

    def _dependencies(self):
        for d in self.s.dependencies:
            dep = self.conv.iri("required-resource", d["name"])   # the converter's node for it
            self.add(dep, RDF.type, BKR.Resource)   # a bare dependency: no scope to declare, so not typed SoftwareLibrary
            self.add(dep, G2K.packageEcosystem, lit(d["ecosystem"]))
            reg = {"pypi": f"https://pypi.org/project/{d['name']}/", "cran": f"https://cran.r-project.org/package={d['name']}",
                   "npm": f"https://www.npmjs.com/package/{d['name']}", "conda": f"https://anaconda.org/search?q={d['name']}"}.get(d["ecosystem"])
            if reg:
                self.add(dep, RDFS.seeAlso, _u(reg))
            self.add(self.res, BKR.hasDependency, dep)


def add_labels(g: Graph) -> int:
    """Give every typed IRI node in the combined graph an rdfs:label (viewer-friendly):
    from its own name-like property, else from its type and the resource it is about."""
    SDO = Namespace("https://schema.org/")
    about = (BKR.assessedResource, BKR.checkedResource, SOSA.hasFeatureOfInterest, BKR.versionOf,
             PROV.used, BKR.signalOf)
    n = 0
    for subj in set(g.subjects(RDF.type, None)):
        if not isinstance(subj, URIRef) or (subj, RDFS.label, None) in g:
            continue
        val = None
        for p in RepoGraphBuilder._LABEL_SOURCES:
            val = g.value(subj, p)
            if val is not None:
                break
        if val is None:
            t = g.value(subj, RDF.type)
            frag = re.sub(r"(?<!^)(?=[A-Z])", " ", re.split(r"[/#]", str(t))[-1]).lower() if t is not None else "node"
            target = next((o for p in about for o in g.objects(subj, p)), None)
            name = (g.value(target, RDFS.label) or g.value(target, SDO.name)) if target is not None else None
            if name is None:      # activity signals hang off a check
                chk = g.value(None, BKR.hasSignal, subj)
                tgt = next((o for p in about for o in g.objects(chk, p)), None) if chk is not None else None
                name = g.value(tgt, RDFS.label) if tgt is not None else None
            val = f"{frag}: {name}" if name else frag
        g.add((subj, RDFS.label, lit(str(val)[:200])))
        n += 1
    return n


def build(cfg, s, rec, reading, meta, domain, grounding, ols=None) -> Graph:
    return RepoGraphBuilder(cfg, s, rec, reading, meta, domain, grounding, ols).build()


TIME = Namespace("http://www.w3.org/2006/time#")


def observation_graph(cfg: dict, full_name: str, name: str, repo: dict, head: dict,
                      n_releases: int | None, weekly: list[dict], observed_at: str) -> Graph:
    """One dated set of observations of a repository (bkr:ResourceObservation, SOSA).

    Written at every refresh, changed or not, and appended to the repository's
    observations.ttl: the time series for temporal analysis (stars, forks, issues,
    pushes, size, archived flag, head commit and its date, release count) and the weekly
    commit totals of the last year (completed weeks only, one observation per week with
    an OWL-Time interval, so re-observing a week does not duplicate it)."""
    g = Graph()
    bind(g)
    g.bind("time", TIME)
    base = cfg["kg"]["instance_base"]
    ns = uuid.uuid5(uuid.NAMESPACE_URL, base)
    B = Namespace(base)

    def iri(*parts):
        return B[str(uuid.uuid5(ns, "/".join(bkr_convert.slug(p) for p in parts)))]

    res = resource_iri(cfg, full_name, name)
    agent = URIRef(f"{base}agent/git2kg/{__version__}")
    g.add((agent, RDF.type, PROV.SoftwareAgent)); g.add((agent, RDFS.label, lit(f"git2kg {__version__}")))
    act = iri("observation-run", full_name, observed_at)
    g.add((act, RDF.type, PROV.Activity))
    g.add((act, RDFS.label, lit(f"git2kg observation of {full_name} at {observed_at}")))
    g.add((act, PROV.startedAtTime, lit(observed_at, XSD.dateTime)))
    g.add((act, PROV.endedAtTime, lit(observed_at, XSD.dateTime)))
    g.add((act, PROV.wasAssociatedWith, agent)); g.add((act, PROV.used, res))
    src = URIRef(f"https://api.github.com/repos/{full_name}")
    commit = head.get("commit") or {}
    values = (("stars", repo.get("stargazers_count"), XSD.integer),
              ("forks", repo.get("forks_count"), XSD.integer),
              ("open_issues", repo.get("open_issues_count"), XSD.integer),
              ("watchers", repo.get("subscribers_count"), XSD.integer),
              ("size_kb", repo.get("size"), XSD.integer),
              ("pushed_at", repo.get("pushed_at"), XSD.dateTime),
              ("updated_at", repo.get("updated_at"), XSD.dateTime),
              ("archived", repo.get("archived"), XSD.boolean),
              ("head_commit", head.get("sha"), None),
              ("head_commit_date", (commit.get("committer") or {}).get("date"), XSD.dateTime),
              ("release_count", n_releases, XSD.integer))
    for prop, value, dt in values:
        if value is None:
            continue
        o = iri("observation", full_name, prop, observed_at)
        g.add((o, RDF.type, BKR.ResourceObservation)); g.add((o, RDF.type, SOSA.Observation))
        g.add((o, SOSA.hasFeatureOfInterest, res))
        g.add((o, SOSA.observedProperty, G2K[f"property/{prop}"]))
        g.add((o, BKR.observesResourceProperty, G2K[f"property/{prop}"]))
        g.add((o, BKR.observationValue, lit(value, dt)))
        g.add((o, SOSA.resultTime, lit(observed_at, XSD.dateTime)))
        g.add((o, BKR.observationSource, src))
        g.add((o, PROV.wasGeneratedBy, act))
    dt_now = observed_at[:10]
    import datetime as _dt
    for wk in weekly or []:
        start = _dt.datetime.fromtimestamp(int(wk["week"]), _dt.timezone.utc)
        end = start + _dt.timedelta(days=7)
        if end.date().isoformat() > dt_now:
            continue                      # the current week is not complete
        o = iri("observation", full_name, "commits_per_week", start.date().isoformat())
        g.add((o, RDF.type, BKR.ResourceObservation)); g.add((o, RDF.type, SOSA.Observation))
        g.add((o, SOSA.hasFeatureOfInterest, res))
        g.add((o, SOSA.observedProperty, G2K["property/commits_per_week"]))
        g.add((o, BKR.observesResourceProperty, G2K["property/commits_per_week"]))
        g.add((o, BKR.observationValue, lit(int(wk.get("total", 0)), XSD.integer)))
        g.add((o, SOSA.resultTime, lit(observed_at, XSD.dateTime)))
        iv = iri("interval", full_name, "week", start.date().isoformat())
        b, e = iri("instant", start.isoformat()), iri("instant", end.isoformat())
        g.add((iv, RDF.type, TIME.Interval)); g.add((iv, TIME.hasBeginning, b)); g.add((iv, TIME.hasEnd, e))
        g.add((b, RDF.type, TIME.Instant)); g.add((b, TIME.inXSDDateTimeStamp, lit(start.isoformat().replace("+00:00", "Z"), XSD.dateTimeStamp)))
        g.add((e, RDF.type, TIME.Instant)); g.add((e, TIME.inXSDDateTimeStamp, lit(end.isoformat().replace("+00:00", "Z"), XSD.dateTimeStamp)))
        g.add((o, SOSA.phenomenonTime, iv))
        g.add((o, BKR.observationSource, URIRef(f"https://api.github.com/repos/{full_name}/stats/commit_activity")))
        g.add((o, PROV.wasGeneratedBy, act))
    return g


def extension_ontology_path() -> Path:
    return SCHEMA_DIR / "github2kg_extension.ttl"
