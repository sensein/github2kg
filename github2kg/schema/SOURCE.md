# Copied schemas and ontologies

Copied unchanged from the structsense skill (structsense 0.12.0, commit 15a52a40,
2026-11-04, `agent_skills/skills/structsense`), so github2kg records match what structsense
produces from papers:

| file | from |
|---|---|
| bkr-resource-extraction.schema.json | schemas/ — the record contract github2kg validates every record against |
| resource-output.schema.json | schemas/ — the legacy structsense resource shape (reference) |
| brainkb_resource_ontology.owl | default_ontology/ — BKR standalone (type map, terms) |
| brainkb_resource_shapes.ttl | default_ontology/ — SHACL policy shapes (`github2kg validate`) |
| resource_kg_config.json | default_ontology/ — structsense's resource KG settings (reference) |
| named_entity_ontology.owl | default_ontology/ — NER classes for entity classifications |

`github2kg_extension.ttl` is github2kg's own: the few terms BKR/NER do not have (domain
classification, entity role, code-level dataset use, harvest provenance).

`../vendor/bkr_convert.py` and `../vendor/resource_activity.py` are structsense's converter
and activity checker, vendored with only path / agent-name changes (see their headers).
To update, copy the files again and run `pytest`.
