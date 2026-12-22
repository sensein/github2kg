"""What the LLM is asked for: a *reading* of one repository.

The schema is deliberately small and strict (every property required, no additional
properties) so it works as structured output on Ollama, OpenAI-compatible servers and
Claude alike. github2kg turns a reading into a BKR extraction record (schema/
bkr-resource-extraction.schema.json) itself; identifiers, versions, licence, URLs,
owners, dependencies and code-level dataset use never come from the LLM.
"""
from __future__ import annotations

from github2kg.domains import NEURO_SUBDOMAINS, PRIMARY_DOMAINS

EXTRACTED_TYPES = ["tool", "software_library", "pipeline", "workflow", "model", "dataset",
                   "notebook", "schema", "ontology", "service", "protocol", "benchmark",
                   "archive", "taxonomy", "device", "publication"]

# Entity labels: Named Entity Ontology classes (https://brainkb.org/ner/), so the
# classifications land on the same classes structsense uses for papers.
ENTITY_LABELS = {
    "Species": "Species", "BrainRegion": "BrainRegion", "CellType": "CellType",
    "DevelopmentalStage": "DevelopmentalStage", "Disease": "Disease", "Gene": "Gene",
    "Chemical": "ChemicalEntity", "ExperimentalMethod": "ExperimentalMethod",
    "Assay": "Assay", "ImagingModality": "ImagingModality",
    "ElectrophysiologyModality": "ElectrophysiologyModality", "Behavior": "Behavior",
    "Instrument": "Instrument", "Dataset": "DatasetEntity", "Software": "SoftwareEntity",
    "Algorithm": "Algorithm", "ComputationalMethod": "ComputationalMethod",
    "DataFormat": "ScientificNamedEntity", "Organization": "Organization",
    "Publication": "PublicationEntity", "Other": "ScientificNamedEntity",
}
ENTITY_ROLES = ["studied_subject", "method_used", "input_data", "output_data",
                "dependency", "implemented_here", "related", "other"]


def _str():
    return {"type": "string"}


def _arr(items):
    return {"type": "array", "items": items}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


READING_SCHEMA = _obj({
    "is_research_code": {"type": "boolean"},
    "extracted_type": {"type": "string", "enum": EXTRACTED_TYPES},
    "description": _str(),
    "is_neuroscience": {"type": "boolean"},
    "primary_domain": {"type": "string", "enum": list(PRIMARY_DOMAINS)},
    "secondary_domains": _arr({"type": "string", "enum": list(PRIMARY_DOMAINS)}),
    "neuroscience_subdomains": _arr({"type": "string", "enum": list(NEURO_SUBDOMAINS)}),
    "domain_confidence": {"type": "number"},
    "domain_rationale": _str(),
    "domain_evidence": _arr(_str()),
    "entities": _arr(_obj({
        "text": _str(),
        "label": {"type": "string", "enum": list(ENTITY_LABELS)},
        "role": {"type": "string", "enum": ENTITY_ROLES},
        "confidence": {"type": "number"},
        "quote": _str(),
    })),
    "scope_statement": _str(),
    "scope_quote": _str(),
    "tasks": _arr(_obj({"label": _str(), "quote": _str()})),
    "inputs": _arr(_obj({"name": _str(), "format": _str(), "description": _str(), "quote": _str()})),
    "outputs": _arr(_obj({"name": _str(), "format": _str(), "description": _str(), "quote": _str()})),
    "limitations": _arr(_obj({"statement": _str(), "quote": _str()})),
    "not_stated": _arr({"type": "string", "enum": ["applicability", "inputs", "outputs", "limitations",
                                                   "species", "tasks", "description"]}),
})

PROMPT_VERSION = "github2kg-reading-1"

SYSTEM_PROMPT = f"""You read the documentation of one source-code repository and return a JSON
object that follows the given schema exactly. You are an information extractor for a
research knowledge graph, not a summariser: every claim must be supported by the text.

Rules
1. Use only the SOURCE TEXT. Never add facts from memory (no authors, papers, species,
   datasets or features the text does not state).
2. Every `quote` and every item of `domain_evidence` is copied VERBATIM from the source
   text: a contiguous span of 3-25 words, same spelling. Quotes that are not found in the
   text are discarded by the pipeline, together with what they support.
3. `description`: one to three sentences on what the code does, written from the text.
4. Domain: `primary_domain` is the field the code serves. `is_neuroscience` is true when
   the code is built for, or primarily applied to, nervous-system research (neurons,
   brains, neural recordings or images, behaviour in neuroscience experiments,
   neurological disease). Generic deep learning on "neural networks" is NOT neuroscience.
   `neuroscience_subdomains` (only when is_neuroscience) from: {", ".join(NEURO_SUBDOMAINS)}.
   `domain_confidence` in [0,1]. `domain_rationale`: one sentence.
5. `entities`: named things the text mentions, each classified with `label`:
   {", ".join(ENTITY_LABELS)}. `text` is the surface form exactly as written; `role` says
   how the repository relates to it ({", ".join(ENTITY_ROLES)}):
   e.g. a dataset it downloads -> input_data; a library it imports -> dependency; the
   species it was built for -> studied_subject; a method this repository implements ->
   implemented_here. Include species, brain regions, cell types, recording/imaging
   modalities, assays, diseases, datasets, file formats/standards (NWB, BIDS), tools.
   Skip badges, CI services, generic words ("data", "analysis").
6. `scope_statement`: what the code is stated to apply to (species, data types,
   recordings), in one sentence, with `scope_quote`; empty strings when not stated.
7. `tasks`: what it is for (e.g. "spike sorting", "motion correction"), label as written.
8. `inputs` / `outputs`: data it takes / produces, with formats when stated.
9. `limitations`: stated limitations, known issues or unsupported cases only.
10. `not_stated`: list the fields you looked for and the text does not state.
11. Empty arrays and empty strings are correct answers. Do not guess.
"""

USER_TEMPLATE = """SOURCE TEXT (repository snapshot at commit {sha})
<<<
{text}
>>>

Return the JSON object now."""
