"""Declared software dependencies, read from the repository's manifests.

requirements*.txt, pyproject.toml (PEP 621 + Poetry), setup.cfg, setup.py
(install_requires literal), environment.yml, R DESCRIPTION, package.json, Julia
Project.toml. Each dependency keeps the manifest file and line it was read from.
"""
from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from typing import Optional

MANIFESTS = ("requirements.txt", "requirements-dev.txt", "requirements/base.txt", "pyproject.toml",
             "setup.cfg", "setup.py", "environment.yml", "environment.yaml", "DESCRIPTION",
             "package.json", "Project.toml")


@dataclass
class Dependency:
    ecosystem: str          # pypi | conda | cran | npm | julia
    name: str
    spec: str               # version spec as written
    manifest: str
    line: Optional[int]
    minimum_version: Optional[str] = None


_REQ = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._\-]*)(\[[^\]]*\])?\s*(.*?)\s*(?:;.*)?$")


def _min_version(spec: str) -> Optional[str]:
    m = re.search(r"(?:>=|==|~=|\^|>)\s*v?([0-9][0-9A-Za-z.\-+]*)", spec or "")
    return m.group(1) if m else None


def _line_of(text: str, needle: str) -> Optional[int]:
    for i, l in enumerate(text.splitlines(), 1):
        if needle in l:
            return i
    return None


def _pep508(item: str, eco: str, manifest: str, text: str) -> Optional[Dependency]:
    item = item.strip()
    if not item or item.startswith(("#", "-", "git+", "http")):
        return None
    m = _REQ.match(item)
    if not m:
        return None
    name, spec = m.group(1), (m.group(3) or "").strip()
    return Dependency(eco, name, spec, manifest, _line_of(text, item.split(";")[0].strip()), _min_version(spec))


def parse_manifest(path: str, text: str) -> list[Dependency]:
    base = path.rsplit("/", 1)[-1]
    out: list[Dependency] = []
    try:
        if base.startswith("requirements") and base.endswith(".txt"):
            for line in text.splitlines():
                d = _pep508(line.split("#")[0], "pypi", path, text)
                if d:
                    out.append(d)
        elif base == "pyproject.toml":
            data = tomllib.loads(text)
            proj = data.get("project") or {}
            items = list(proj.get("dependencies") or [])
            for extra in (proj.get("optional-dependencies") or {}).values():
                items += list(extra)
            for it in items:
                d = _pep508(it, "pypi", path, text)
                if d:
                    out.append(d)
            poetry = ((data.get("tool") or {}).get("poetry") or {}).get("dependencies") or {}
            for name, spec in poetry.items():
                if name.lower() == "python":
                    continue
                spec_s = spec if isinstance(spec, str) else (spec.get("version", "") if isinstance(spec, dict) else "")
                out.append(Dependency("pypi", name, spec_s, path, _line_of(text, name), _min_version(spec_s)))
        elif base == "setup.cfg":
            m = re.search(r"install_requires\s*=\s*\n((?:[ \t]+.+\n?)+)", text)
            for line in (m.group(1).splitlines() if m else []):
                d = _pep508(line, "pypi", path, text)
                if d:
                    out.append(d)
        elif base == "setup.py":
            m = re.search(r"install_requires\s*=\s*\[(.*?)\]", text, re.S)
            for item in re.findall(r"""["']([^"']+)["']""", m.group(1) if m else ""):
                d = _pep508(item, "pypi", path, text)
                if d:
                    out.append(d)
        elif base in ("environment.yml", "environment.yaml"):
            in_pip = False
            for line in text.splitlines():
                s = line.strip()
                if s.startswith("- pip:"):
                    in_pip = True
                    continue
                m = re.match(r"^-\s+([A-Za-z0-9][A-Za-z0-9._\-]*)\s*([=<>!~].*)?$", s)
                if m and m.group(1) not in ("pip", "python"):
                    eco = "pypi" if in_pip and line.startswith(" " * 4) else "conda"
                    spec = (m.group(2) or "").strip()
                    out.append(Dependency(eco, m.group(1), spec, path, _line_of(text, s), _min_version(spec.replace("=", ">=", 1) if spec.startswith("=") and not spec.startswith("==") else spec)))
        elif base == "DESCRIPTION":
            for field in ("Depends", "Imports", "LinkingTo"):
                m = re.search(rf"^{field}:\s*((?:.+\n?)(?:[ \t]+.+\n?)*)", text, re.M)
                for item in (m.group(1).replace("\n", " ").split(",") if m else []):
                    mm = re.match(r"\s*([A-Za-z][A-Za-z0-9.]*)\s*(\(.*\))?", item)
                    if mm and mm.group(1) != "R":
                        spec = (mm.group(2) or "").strip("() ")
                        out.append(Dependency("cran", mm.group(1), spec, path, _line_of(text, mm.group(1)), _min_version(spec)))
        elif base == "package.json":
            data = json.loads(text)
            for sect in ("dependencies", "peerDependencies"):
                for name, spec in (data.get(sect) or {}).items():
                    out.append(Dependency("npm", name, str(spec), path, _line_of(text, f'"{name}"'), _min_version(str(spec))))
        elif base == "Project.toml":
            for name in (tomllib.loads(text).get("deps") or {}):
                out.append(Dependency("julia", name, "", path, _line_of(text, name)))
    except (ValueError, tomllib.TOMLDecodeError, AttributeError, TypeError):
        return out
    return out


def dedupe(deps: list[Dependency], limit: int) -> list[Dependency]:
    seen, out = set(), []
    for d in deps:
        k = (d.ecosystem, d.name.lower().replace("_", "-"))
        if k not in seen:
            seen.add(k)
            out.append(d)
    return out[:limit]
