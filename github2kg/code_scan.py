"""Find datasets the repository's code actually uses.

Deterministic detectors over the source files at the scanned commit: archive
identifiers (DANDI, OpenNeuro, GEO, Zenodo, figshare, OSF, BossDB, EBRAINS), loader
calls (Hugging Face `load_dataset`, nilearn / MNE / torchvision / sklearn fetchers,
AllenSDK caches, IBL ONE, neuPrint, CAVE/MICrONS) and download commands. Every hit
keeps the file, line, the line's text and a permalink at the commit, so each dataset
link in the graph is anchored to the exact code that uses it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

CODE_EXTENSIONS = {
    ".py", ".ipynb", ".m", ".r", ".R", ".rmd", ".Rmd", ".jl", ".js", ".ts", ".sh", ".bash",
    ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".smk", ".nf", ".wdl", ".cwl",
    ".md", ".rst", ".txt", ".c", ".cpp", ".java", ".scala", ".go", ".rs", ".mat_config",
}
SPECIAL_NAMES = {"Snakefile", "Makefile", "Dockerfile", "Justfile"}
SKIP_DIRS = {"node_modules", ".git", "site-packages", "dist", "build", "vendor", "third_party",
             "__pycache__", ".tox", ".venv", "venv", "env", ".eggs", "_build", "docs/_build"}


@dataclass
class DatasetHit:
    key: str                     # identity, e.g. "dandi:000123"
    name: str                    # display / resource name
    family: str                  # archive or loader family
    detector: str
    identifier: Optional[str] = None
    scheme: Optional[str] = None     # BKR identifier scheme (DOI, URL, accession)
    url: Optional[str] = None        # landing page
    locations: list[dict] = field(default_factory=list)  # {path, line, text, permalink}


Det = tuple[str, re.Pattern, Callable[[re.Match, str], Optional[dict]], Optional[re.Pattern]]


def _d(family, name, ident=None, scheme=None, url=None, key=None):
    return {"family": family, "name": name, "identifier": ident, "scheme": scheme, "url": url,
            "key": (key or f"{family}:{ident or name}").lower()}


ALLEN_CACHES = {
    "BrainObservatoryCache": "Allen Brain Observatory (Visual Coding 2P)",
    "EcephysProjectCache": "Allen Brain Observatory Visual Coding Neuropixels",
    "VisualBehaviorNeuropixelsProjectCache": "Allen Visual Behavior Neuropixels",
    "VisualBehaviorOphysProjectCache": "Allen Visual Behavior 2P",
    "MouseConnectivityCache": "Allen Mouse Brain Connectivity Atlas",
    "CellTypesCache": "Allen Cell Types Database",
    "ReferenceSpaceCache": "Allen Mouse Brain Common Coordinate Framework (CCF)",
    "MouseBrainAtlas": "Allen Mouse Brain Atlas",
}
MNE_SKIP = {"utils", "fetch_dataset", "has_dataset", "_fetch", "config", "sample.data_path"}

DETECTORS: list[Det] = [
    ("dandi-url", re.compile(r"dandiarchive\.org/dandiset/(\d{6})"),
     lambda m, f: _d("dandi", f"DANDI:{m.group(1)}", f"DANDI:{m.group(1)}", "accession", f"https://dandiarchive.org/dandiset/{m.group(1)}"), None),
    ("dandi-id", re.compile(r"\bDANDI:(\d{6})\b"),
     lambda m, f: _d("dandi", f"DANDI:{m.group(1)}", f"DANDI:{m.group(1)}", "accession", f"https://dandiarchive.org/dandiset/{m.group(1)}"), None),
    ("dandi-api", re.compile(r"""(?:dandiset_id|get_dandiset|DandiAPIClient[^\n]*)\(?\s*=?\s*["'](\d{6})["']"""),
     lambda m, f: _d("dandi", f"DANDI:{m.group(1)}", f"DANDI:{m.group(1)}", "accession", f"https://dandiarchive.org/dandiset/{m.group(1)}"), None),
    ("openneuro", re.compile(r"\b(ds\d{6})\b"),
     lambda m, f: _d("openneuro", f"OpenNeuro {m.group(1)}", m.group(1), "accession", f"https://openneuro.org/datasets/{m.group(1)}"),
     re.compile(r"openneuro", re.I)),
    ("geo", re.compile(r"\b(GSE\d{3,8})\b"),
     lambda m, f: _d("geo", f"GEO {m.group(1)}", m.group(1), "accession", f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={m.group(1)}"), None),
    ("zenodo-doi", re.compile(r"\b10\.5281/zenodo\.(\d+)\b"),
     lambda m, f: _d("zenodo", f"Zenodo record {m.group(1)}", f"10.5281/zenodo.{m.group(1)}", "DOI", f"https://doi.org/10.5281/zenodo.{m.group(1)}", key=f"zenodo:{m.group(1)}"), None),
    ("zenodo-url", re.compile(r"zenodo\.org/records?/(\d+)"),
     lambda m, f: _d("zenodo", f"Zenodo record {m.group(1)}", f"10.5281/zenodo.{m.group(1)}", "DOI", f"https://doi.org/10.5281/zenodo.{m.group(1)}", key=f"zenodo:{m.group(1)}"), None),
    ("figshare", re.compile(r"(?:figshare\.com/(?:articles/[^\s\"')]*/|ndownloader/files/)|figshare\.com/s/)(\d+|[0-9a-f]{20})"),
     lambda m, f: _d("figshare", f"figshare {m.group(1)}", m.group(1), "accession", f"https://figshare.com/articles/{m.group(1)}"), None),
    ("osf", re.compile(r"\bosf\.io/([a-z0-9]{5})\b"),
     lambda m, f: _d("osf", f"OSF {m.group(1)}", m.group(1), "accession", f"https://osf.io/{m.group(1)}"), None),
    ("huggingface", re.compile(r"""load_dataset\(\s*["']([A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)?)["']"""),
     lambda m, f: _d("huggingface", f"Hugging Face dataset {m.group(1)}", m.group(1), "URL", f"https://huggingface.co/datasets/{m.group(1)}"), None),
    ("nilearn", re.compile(r"\bdatasets\.(fetch_[a-z0-9_]+)\s*\("),
     lambda m, f: _d("nilearn", f"nilearn.datasets.{m.group(1)}", f"nilearn.datasets.{m.group(1)}", None, "https://nilearn.github.io/stable/modules/datasets.html"),
     re.compile(r"nilearn")),
    ("mne", re.compile(r"\bmne\.datasets\.([a-z0-9_]+)"),
     lambda m, f: None if m.group(1) in MNE_SKIP else _d("mne", f"mne.datasets.{m.group(1)}", f"mne.datasets.{m.group(1)}", None, "https://mne.tools/stable/documentation/datasets.html"), None),
    ("torchvision", re.compile(r"\btorchvision\.datasets\.([A-Z][A-Za-z0-9]+)"),
     lambda m, f: _d("torchvision", f"torchvision.datasets.{m.group(1)}", f"torchvision.datasets.{m.group(1)}", None, None), None),
    ("sklearn", re.compile(r"\bsklearn\.datasets\b[^\n]*?\b((?:load|fetch)_[a-z0-9_]+)"),
     lambda m, f: _d("sklearn", f"sklearn.datasets.{m.group(1)}", f"sklearn.datasets.{m.group(1)}", None, None), None),
    ("allensdk", re.compile(r"\b(" + "|".join(ALLEN_CACHES) + r")\b"),
     lambda m, f: _d("allen", ALLEN_CACHES[m.group(1)], None, None, "https://portal.brain-map.org/", key=f"allen:{m.group(1)}"), None),
    ("ibl", re.compile(r"openalyx\.internationalbrainlab\.org"),
     lambda m, f: _d("ibl", "International Brain Laboratory public data (OpenAlyx)", None, None, "https://openalyx.internationalbrainlab.org", key="ibl:openalyx"), None),
    ("neuprint", re.compile(r"neuprint\.janelia\.org|dataset\s*=\s*[\"'](hemibrain:v[0-9.]+)[\"']"),
     lambda m, f: _d("neuprint", f"neuPrint {m.group(1)}" if m.lastindex else "neuPrint (Janelia connectomes)", m.group(1) if m.lastindex else None, None, "https://neuprint.janelia.org", key=f"neuprint:{(m.group(1) if m.lastindex else 'neuprint')}"), None),
    ("microns", re.compile(r"""CAVEclient\(\s*["']([a-z0-9_]+)["']"""),
     lambda m, f: _d("cave", f"CAVE datastack {m.group(1)}", m.group(1), None, "https://www.microns-explorer.org" if "minnie" in m.group(1) else None), None),
    ("hcp", re.compile(r"(?:db\.)?humanconnectome\.org|ConnectomeDB|hcp-openaccess", re.I),
     lambda m, f: _d("hcp", "Human Connectome Project", None, None, "https://www.humanconnectome.org", key="hcp:hcp"), None),
    ("neuromorpho", re.compile(r"neuromorpho\.org"),
     lambda m, f: _d("neuromorpho", "NeuroMorpho.Org", None, None, "https://neuromorpho.org", key="neuromorpho:neuromorpho"), None),
    ("bossdb", re.compile(r"\bbossdb://([A-Za-z0-9_\-]+)"),
     lambda m, f: _d("bossdb", f"BossDB {m.group(1)}", m.group(1), None, "https://bossdb.org"), None),
    ("ebrains", re.compile(r"(?:search\.kg\.ebrains\.eu/instances/|data-proxy\.ebrains\.eu/api/v1/buckets/)([A-Za-z0-9\-]+)"),
     lambda m, f: _d("ebrains", f"EBRAINS {m.group(1)}", m.group(1), None, f"https://search.kg.ebrains.eu/instances/{m.group(1)}"), None),
    ("kaggle", re.compile(r"kaggle\s+datasets\s+download\s+(?:-d\s+)?([A-Za-z0-9_\-]+/[A-Za-z0-9_\-]+)"),
     lambda m, f: _d("kaggle", f"Kaggle dataset {m.group(1)}", m.group(1), "URL", f"https://www.kaggle.com/datasets/{m.group(1)}"), None),
]


def is_scannable(path: str, size: int, max_bytes: int) -> bool:
    parts = path.split("/")
    if any(p in SKIP_DIRS for p in parts[:-1]):
        return False
    name = parts[-1]
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    return size <= max_bytes and (ext in CODE_EXTENSIONS or name in SPECIAL_NAMES)


def select_files(tree: dict, max_files: int, max_bytes: int) -> list[str]:
    blobs = [t for t in tree.get("tree", []) if t.get("type") == "blob"
             and is_scannable(t["path"], int(t.get("size") or 0), max_bytes)]
    # code first (shallow paths first), docs last
    def rank(t):
        p = t["path"]
        doc = p.lower().endswith((".md", ".rst", ".txt"))
        return (doc, p.count("/"), p)
    return [t["path"] for t in sorted(blobs, key=rank)[:max_files]]


def _notebook_lines(text: str) -> Iterable[tuple[str, str]]:
    """(location, line) for code and markdown cells of a notebook."""
    try:
        nb = json.loads(text)
    except ValueError:
        yield from ((f"L{i}", l) for i, l in enumerate(text.splitlines(), 1))
        return
    for ci, cell in enumerate(nb.get("cells") or []):
        src = cell.get("source") or []
        src = src if isinstance(src, list) else str(src).splitlines()
        for li, line in enumerate("".join(src).splitlines(), 1):
            yield f"cell{ci + 1}:L{li}", line


def scan_text(path: str, text: str, permalink_base: str) -> list[tuple[dict, dict]]:
    """[(dataset dict, location)] for one file."""
    out = []
    lines = _notebook_lines(text) if path.endswith(".ipynb") else (
        (f"L{i}", l) for i, l in enumerate(text.splitlines(), 1))
    for loc, line in lines:
        if len(line) > 2000:
            line = line[:2000]
        for det_id, pat, build, needs in DETECTORS:
            if needs is not None and not needs.search(text):
                continue
            for m in pat.finditer(line):
                d = build(m, text)
                if not d:
                    continue
                d["detector"] = det_id
                anchor = f"#{loc}" if loc.startswith("L") else ""
                out.append((d, {"path": path, "location": loc, "text": line.strip()[:300],
                                "permalink": f"{permalink_base}/{path}{anchor}"}))
    return out


def merge_hits(found: Iterable[tuple[dict, dict]], max_locations: int) -> list[DatasetHit]:
    by_key: dict[str, DatasetHit] = {}
    for d, loc in found:
        h = by_key.get(d["key"])
        if h is None:
            h = by_key[d["key"]] = DatasetHit(key=d["key"], name=d["name"], family=d["family"],
                                              detector=d["detector"], identifier=d["identifier"],
                                              scheme=d["scheme"], url=d["url"])
        if len(h.locations) < max_locations and loc not in h.locations:
            h.locations.append(loc)
    return sorted(by_key.values(), key=lambda h: h.key)
