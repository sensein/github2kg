# github2kg

Scan GitHub for neuroscience research code and keep a knowledge graph of it in Turtle,
in the BrainKB Resource Ontology (BKR): the same schema structsense uses for resources
extracted from papers (copied in [github2kg/schema/](github2kg/schema/)), so repository records
and paper records share resource, dataset and agent nodes.

For each repository, github2kg:

1. **Finds** it: GitHub search over neuroscience topics and keywords, an org's or user's
   repositories, or names you give.
2. **Harvests** it at one commit: metadata, README, CITATION.cff, codemeta.json, releases,
   contributors, dependency manifests, and a scan of the source files for datasets the
   code loads (DANDI, OpenNeuro, GEO, Zenodo, figshare, OSF, Hugging Face, nilearn and
   MNE fetchers, AllenSDK caches, IBL, neuPrint, CAVE, HCP, NeuroMorpho, BossDB, EBRAINS,
   Kaggle).
3. **Reads** it with an LLM: description, type, research domain and neuroscience
   sub-domains, the entities it names classified into Named Entity Ontology classes
   (species, brain regions, cell types, modalities, assays, diseases, datasets, tools,
   formats), scope, tasks, inputs and outputs, and limitations. Every claim must quote
   the text, and quotes that are not found are dropped.
4. **Builds** the BKR record and graph (structsense's converter, vendored), adding full
   provenance, code-level dataset links, dependency links and OLS mappings.
5. **Re-checks** it periodically. It records whether the repo is still maintained, using
   structsense's activity checker (GitHub plus PyPI, CRAN, Bioconductor, npm and conda). It
   re-extracts the repo when the code changed and appends dated observations, which builds
   up a time series.

## Install

```bash
python -m venv .venv && .venv/bin/pip install -e '.[all]'     # or '.' for rdflib only
export GITHUB_TOKEN=ghp_...     # or GH_TOKEN / GITHUB_READ_TOKEN; 5000 requests/hour, without one GitHub allows 60
```

## Use

```bash
cp github2kg.example.toml github2kg.toml            # optional; every key has a default

# local model through Ollama
github2kg scan --provider ollama --model qwen3:14b --limit 25
# any OpenAI-compatible server (vLLM, LM Studio, llama.cpp, OpenRouter, Groq, OpenAI)
github2kg add MouseLand/suite2p --provider openai --base-url http://localhost:8000/v1 --model Qwen/Qwen3-14B
# Claude (ant auth login   # or set ANTHROPIC_API_KEY)
github2kg add flatironinstitute/CaImAn --provider anthropic
# no LLM: metadata + keyword heuristics
github2kg scan --provider none

github2kg refresh                  # changed repos re-read, all activity-checked, observations appended
github2kg watch --interval 24h     # or cron:  0 3 * * *  cd /path && .venv/bin/github2kg refresh
github2kg status
github2kg validate                 # SHACL gate with the BKR shapes
github2kg query queries/07_weekly_commits.rq
```

As a skill for Claude Code or another agent, see [SKILL.md](SKILL.md). With
`--provider host`, the calling agent does the reading (`github2kg prepare`, then
`github2kg ingest`), so no API key is needed.

### Renamed from git2kg

The package, command, config file (`github2kg.toml`) and environment variables
(`GITHUB2KG_CONFIG`, `GITHUB2KG_PROVIDER`) were called `git2kg` / `GIT2KG_*` before. To move
over, run `pip uninstall git2kg`, install again, and rename your `git2kg.toml`.

Identifiers inside the graphs changed too: the namespace is now
`https://brainkb.org/github2kg/` (was `https://brainkb.org/git2kg/`), and the agent IRIs and
prompt version follow. Do not run the new version on a store made by `git2kg`: old and new
records would not join. Start a new store, or convert the old one first if you need its
dated history, which a new scan cannot recreate.

## Output

The store directory (`kg_store/` by default) is plain files you can commit:

| file | content |
|---|---|
| `kg.ttl` | current snapshot of every repository + all activity checks + all observations |
| `kg.trig` | the same as named graphs, plus every superseded snapshot, each annotated with commit and time |
| `repos/<owner>__<repo>/` | `extraction.ttl`, `activity.ttl`, `observations.ttl`, `history/<sha>.ttl`, the record, reading, LLM metadata and grounding report |
| `snapshots/<owner>__<repo>/<sha>/source.txt` | the exact text the LLM read (its sha256 is in the graph); kept only with `--keep-snapshots` (`store.keep_snapshots = true`), which `github2kg reread` needs |
| `runs/*.json` | one report per command |

### Provenance

Every statement can be traced back to its source:

- The harvest is a `prov:Activity` associated with the versioned `github2kg` agent. It
  used each GitHub API response (URL, time, HTTP status) and generated the snapshot text
  (`ner:DocumentVersion` with sha256). The snapshot text is derived from the README and
  the commit (`ner:CodeVersion`).
- The extraction is a `bkr:AutomatedExtraction` that used the snapshot text. It is
  associated with the pipeline agent and the model agent (provider, served model, Ollama
  digest, parameter size, quantization), plus the prompt version, prompt sha256,
  temperature, endpoint and token counts.
- The record is a `dcat:CatalogRecord`. Each field's evidence is a `bkr:ResourceAssertion`
  linked to an `ner:EntityMention` of the verbatim quote. Fields looked for and not found
  are listed as `bkr:notFoundField`, and values the grounding dropped as `g2k:groundingRemoval`.
- The domain classification carries its method, agent, time, confidence, rationale and
  quotes.
- Each dataset link carries the code line, the file at the commit, and a permalink.
- Activity checks follow structsense's NIDM-style model (run, check, signal, assessment).

### Temporal analysis

Several things accumulate over time:

- Activity assessments, giving status transitions.
- Observations recorded at each refresh: stars, forks, issues, watchers, size, last push,
  head commit and its date, and release count.
- Weekly commit totals: one observation per completed week, with an OWL-Time interval.
- Releases with their dates.
- In `kg.trig`, every past snapshot of a repository, so you can see how its description,
  scope or domain changed.

See [queries/](queries/) for examples (05 to 09).

### Extending

- Search queries: `[github] queries` in `github2kg.toml`.
- Domain taxonomy and keywords: [github2kg/domains.py](github2kg/domains.py).
- Dataset detectors: [github2kg/code_scan.py](github2kg/code_scan.py).
- LLM prompt and reading schema: [github2kg/llm/reading.py](github2kg/llm/reading.py).

## Tests

```bash
.venv/bin/python -m pytest -q
```

The tests run offline. They push a fixture repository through grounding, BKR schema
validation, graph building, the time series and the SHACL gate.
