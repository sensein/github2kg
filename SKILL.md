---
name: github2kg
description: Scan GitHub for research code (neuroscience by default), read each repository with an LLM (Ollama, any OpenAI-compatible server, Claude, or the calling agent itself), classify its research domain and the entities it names, link the datasets its code uses and the packages it depends on, and keep a provenance-rich BrainKB Resource Ontology (BKR) knowledge graph in Turtle. Re-checks tracked repositories on a schedule (maintained or not, what changed) and records a dated time series for temporal analysis. Use when asked to find, catalogue, classify or monitor GitHub repositories, build a KG of research software, check whether research code is still maintained, or find which datasets and tools repositories use.
version: "0.1.0"
---

# github2kg

GitHub repositories -> BKR resource knowledge graph (`kg.ttl`, `kg.trig`), aligned with
structsense's resource schema (copied in `github2kg/schema/`), so repository records and
paper records join on the same resource, dataset and agent nodes.

## Setup (once)

```bash
pip install -e '/path/to/github2kg[all]'        # rdflib; [all] adds anthropic, pyshacl, jsonschema
export GITHUB_TOKEN=...                       # or GH_TOKEN / GITHUB_READ_TOKEN; strongly recommended: 5000 requests/hour instead of 60
```

Pick the reader with `--provider` (or `[llm]` in `github2kg.toml`):

| provider | what reads | needs |
|---|---|---|
| `ollama` (default) | a local model, e.g. `--model qwen3:14b` | `ollama serve`; set `llm.num_ctx` >= 16384 |
| `openai` | any OpenAI-compatible server (OpenAI, vLLM, LM Studio, llama.cpp, OpenRouter, Groq) | `--base-url`, key in `OPENAI_API_KEY` (or `llm.api_key_env`) |
| `anthropic` | Claude (`claude-opus-5-5` by default) | `ant auth login` or `ANTHROPIC_API_KEY` |
| `host` | **you, the calling agent** (no API key; see below) | nothing |
| `none` | no LLM: GitHub metadata + keyword heuristics | nothing |

## Commands

```bash
github2kg scan [--query "topic:nwb"] [--owner AllenInstitute] [--limit 20]   # discover + add neuroscience repos
github2kg add owner/repo [owner/repo ...]      # add specific repos by name or any GitHub link (no prefilter, kept whatever the domain)
github2kg refresh                              # re-extract repos whose default branch moved, activity-check all,
                                               # append dated observations; rebuild kg.ttl / kg.trig
github2kg watch --interval 24h                 # refresh forever (or cron: 0 3 * * * github2kg refresh)
github2kg status                               # tracked repos by domain / activity status
github2kg query queries/02_datasets_used_in_code.rq     # SPARQL (--history for kg.trig)
github2kg validate                             # SHACL gate with the BKR shapes; must exit 0
github2kg reread owner/repo --model other      # re-read the stored snapshot, no harvest (needs --keep-snapshots at harvest)
```

## Full scan (no limit)

```bash
scripts/full_scan.sh            # provider host by default; GITHUB2KG_PROVIDER=ollama ... to change
tail -f output/scan.log
```

Loads `GITHUB_READ_TOKEN` from `~/.zshrc` (github2kg also accepts `GITHUB_TOKEN` / `GH_TOKEN`),
runs every configured query up to GitHub's 1000 results each into `output/`, waits out rate
limits and rebuilds `output/kg.ttl` every 50 repositories. With an LLM provider it then validates;
in host mode it stops after the harvest, with bundles waiting for readings (see below). Either way
it writes `output/status.txt`, and re-running resumes.

The script passes `--keep-snapshots`, and that choice sticks to each repository until it is
harvested at a new commit without the option: a later `github2kg ingest`, or `github2kg prepare` of the
same commit, keeps the snapshot too. So another LLM's reading can be added
later without re-harvesting: `github2kg reread owner/repo --store output --provider anthropic`
(`reread` uses a provider; reading it yourself again means `github2kg prepare`, which harvests).
Elsewhere snapshots are deleted after processing unless you pass `--keep-snapshots` (or set
`store.keep_snapshots = true`); without one, `reread` stops and
`github2kg add owner/repo --force --keep-snapshots` harvests the repository again.

Kept snapshots accumulate, one per harvested commit, under `snapshots/<owner>__<repo>/<sha>/`
(about 100-150 KB each). `reread` reads the commit recorded in `state.json` (`head_sha`, or
`pending_sha` for a repository still waiting for its first host reading); older commit folders can
be deleted. It refuses while a newer commit is waiting for a host reading, so that reading is not
discarded, and it refuses in host mode, where it would replace the reading with keyword heuristics. Host
bundles (`host/<owner>__<repo>/`) are always removed once a repository is ingested, and a bundle
prepared for a new commit never keeps the reading written for an earlier one.

## Host mode: you are the LLM

When no provider is configured, or the user wants you to do the reading:

1. `github2kg prepare owner/repo` harvests the repository and writes a bundle to
   `kg_store/host/<owner>__<repo>/`: `system_prompt.md`, `user_prompt.md` (the snapshot
   text), `reading.schema.json`.
2. Read both prompts and write `reading.json` in that directory, valid against the schema.
   Follow the system prompt strictly: every `quote` and `domain_evidence` item is copied
   verbatim from the source text (3-25 words); entities use the surface form as written;
   nothing from memory. Unsupported quotes are dropped by the pipeline, with what they support.
3. `github2kg ingest owner/repo --reading kg_store/host/<owner>__<repo>/reading.json --reader-model <your model id>`
   The graph records you (the model id you give) as the reading agent.

For many repositories, prepare them all, then write the readings one by one.

## What the graph holds per repository

- **Resource** (BKR class from `extracted_type`, e.g. `schema:SoftwareApplication`), keyed on
  `github.com/owner/repo`: name, description, URL, licence (SPDX IRI), owner, CITATION.cff
  authors, releases (`bkr:ResourceVersion` chain with dates), install commands, DOIs/RRIDs
  in the text, declared scope (species, brain regions, cell types, assays, modalities,
  conditions, tasks; OLS-mapped when an exact match exists), inputs/outputs, limitations.
- **Domain**: `g2k:DomainClassification` (primary/secondary domain, neuroscience
  sub-domains, confidence, rationale, verbatim evidence, method, model agent, time).
- **Entities** the README names, classified into Named Entity Ontology classes
  (`ner:EntityMention` -> `ner:EntityClassification`), with role and quote.
- **Datasets used in code**: `bkr:ResourceRelation` with `relation-type/Requires` (loaded in
  code) or `References` (named in docs), each anchored by the code line and its permalink
  at the commit. Shortcut: `g2k:usesDataset`.
- **Dependencies** from manifests: `bkr:hasRequirement` + `bkr:hasDependency`.
- **Activity** (append-only): `bkr:ActivityCheck` / `bkr:ActivityAssessment`
  (active / stale / inactive / archived / deprecated / unavailable) from GitHub and the
  package registries, NIDM-style provenance (structsense's checker, vendored).
- **Time series** (append-only, every refresh): `bkr:ResourceObservation` (SOSA) for
  stars, forks, issues, watchers, size, last push, head commit and date, release count,
  and weekly commit totals (OWL-Time intervals). `kg.trig` keeps every superseded snapshot
  as a named graph with its commit and time.
- **Provenance** of every statement: harvest activity, each GitHub API response used
  (URL, time, status), the snapshot text (sha256; the text itself under `snapshots/` with `--keep-snapshots`), the commit,
  the extraction run (pipeline + model agent, digest, prompt sha256, tokens), grounding
  removals.

## Rules when you act on results

- Never add identifiers, licences, datasets or species the repository does not state.
- A source-silence finding from `validate` (no licence, no stated scope) is a fact about the
  repository, not a graph defect: report it, do not fill it in.
- Rate limited (no `GITHUB_TOKEN`): nothing partial is recorded; say which repos to re-check.
