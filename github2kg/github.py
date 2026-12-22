"""Minimal GitHub REST client (stdlib only) that logs every request for provenance.

Unauthenticated, GitHub allows 60 core requests and 10 searches per hour; set
GITHUB_TOKEN (or GH_TOKEN, GITHUB_READ_TOKEN) for 5000/hour. File contents are read from
raw.githubusercontent.com at a pinned commit, which does not use the API quota.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from github2kg import __version__

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"


_OWNER = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
# first path segments of github.com that serve site pages, not owners' repositories
# (on github.com these paths show the site page even where an account of that name exists)
_RESERVED = {"about", "account", "advisories", "apps", "codespaces", "collections", "contact",
             "copilot", "customer-stories", "dashboard", "education", "enterprise", "enterprises",
             "events", "explore", "features", "issues", "join", "login", "logout", "marketplace",
             "new", "notifications", "organizations", "orgs", "pricing", "pulls", "readme",
             "resources", "search", "security", "settings", "site", "solutions", "sponsors",
             "stars", "topics", "trending", "user-attachments", "users"}


def parse_repo(text: str) -> str:
    """Return ``owner/repo`` from a repository name or any GitHub link to it.

    Accepts:

    - ``owner/repo``;
    - http(s) links, with or without scheme or ``www.``, including deep links
      (``/tree/main/src``, ``/blob/...``, ``/issues/3``, ``/wiki/Page``), query and fragment;
    - clone URLs: ``git@github.com:owner/repo.git`` (any SSH user), ``ssh://``, ``git://``
      and pip-style ``git+https://`` / ``git+ssh://``, with an ``@ref`` suffix
      (``git+https://github.com/owner/repo.git@v1.2#egg=repo``);
    - wiki links: ``owner/repo.wiki.git`` and ``raw.githubusercontent.com/wiki/owner/repo/...``;
    - ``api.github.com/repos/owner/repo/...`` and ``raw.githubusercontent.com/owner/repo/...``.

    Repeated ``.git`` suffixes are stripped. Raises ValueError for other hosts, gists,
    github.com site pages (``/orgs/...``, ``/topics/...``, ``/user-attachments/...``, ...)
    and names that break GitHub's owner/repo rules.
    """
    s = text.strip()
    t = re.sub(r"[?#].*$", "", s)
    t = re.sub(r"^[^@/:\s]+@github\.com:", "github.com/", t, flags=re.I)  # scp-style SSH
    t = re.sub(r"^(?:[a-z][a-z0-9+.-]*://)?(?:[^@/]+@)?", "", t, flags=re.I)  # scheme and user@
    raw_host, _, path = t.partition("/")
    host = raw_host.lower().split(":")[0]
    parts = [p for p in path.split("/") if p]
    if host in ("github.com", "www.github.com"):
        pass
    elif host == "api.github.com":
        if not parts or parts[0] != "repos":
            raise ValueError(f"not a repository link: {text!r}")
        parts = parts[1:]
    elif host == "raw.githubusercontent.com":
        if parts and parts[0] == "wiki":  # raw.githubusercontent.com/wiki/owner/repo/Page.md
            parts = parts[1:]
    elif "." not in host and len(parts) == 1 and "://" not in s and "@" not in s:
        parts = [raw_host, parts[0]]  # bare owner/repo
    else:
        raise ValueError(f"not a GitHub repository: {text!r}")
    if host != "api.github.com" and parts and parts[0].lower() in _RESERVED:
        raise ValueError(f"not a repository link: {text!r}")
    if len(parts) < 2:
        raise ValueError(f"no owner/repo in {text!r}")
    owner, repo = parts[0], parts[1]
    if "@" in repo:  # pip-style ref: repo.git@v1.2 (user@ before the host was removed above)
        repo = repo.split("@", 1)[0]
    while repo.lower().endswith(".git"):
        repo = repo[:-4]
    if repo.lower().endswith(".wiki"):  # GitHub does not allow repository names ending in .wiki
        repo = repo[:-5]
    if not _OWNER.match(owner) or not _REPO.match(repo) or repo in (".", ".."):
        raise ValueError(f"not a valid owner/repo in {text!r}")
    return f"{owner}/{repo}"


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class GitHubError(Exception):
    def __init__(self, msg: str, status: Optional[int] = None):
        super().__init__(msg)
        self.status = status


@dataclass
class CallLog:
    """One HTTP request made while harvesting: what, when, answer status."""
    url: str
    requested_at: str
    status: int
    etag: Optional[str] = None


@dataclass
class GitHub:
    token: Optional[str] = None
    timeout: int = 30
    max_wait_seconds: int = 3700      # wait out a rate limit if it resets within this (GitHub resets hourly)
    log: list[CallLog] = field(default_factory=list)

    # ------------------------------------------------------------------ http
    def _request(self, url: str, accept: str = "application/vnd.github+json", raw: bool = False) -> Any:
        headers = {"Accept": accept, "User-Agent": f"github2kg/{__version__}",
                   "X-GitHub-Api-Version": "2022-11-28"}
        if self.token and url.startswith(API):
            headers["Authorization"] = f"Bearer {self.token}"
        for attempt in range(3):
            at = now_iso()
            try:
                with urlopen(Request(url, headers=headers), timeout=self.timeout) as r:
                    body = r.read()
                    self.log.append(CallLog(url, at, r.status, r.headers.get("ETag")))
                    if raw:
                        return body.decode("utf-8", errors="replace")
                    return json.loads(body) if body else None
            except HTTPError as e:
                self.log.append(CallLog(url, at, e.code))
                remaining = e.headers.get("X-RateLimit-Remaining")
                if e.code in (403, 429) and (remaining == "0" or e.headers.get("Retry-After")):
                    reset = e.headers.get("Retry-After")
                    wait = int(reset) if reset else max(0, int(e.headers.get("X-RateLimit-Reset", "0")) - int(time.time())) + 2
                    if wait <= self.max_wait_seconds and attempt < 2:
                        time.sleep(wait)
                        continue
                    raise GitHubError(f"GitHub rate limit reached (resets in {wait}s); set GITHUB_TOKEN", e.code)
                if e.code >= 500 and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise GitHubError(f"{url}: HTTP {e.code}", e.code) from None
            except (URLError, TimeoutError, OSError) as e:
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise GitHubError(f"{url}: {getattr(e, 'reason', e)}") from None
        raise GitHubError(f"{url}: gave up")

    def get(self, path: str, **params) -> Any:
        q = f"?{urlencode(params)}" if params else ""
        return self._request(f"{API}{path}{q}")

    # ------------------------------------------------------------- discovery
    def search_repositories(self, query: str, max_results: int = 100, sort: str = "stars") -> Iterator[dict]:
        per_page = min(100, max_results)
        seen = 0
        page = 1
        while seen < max_results and page <= 10:
            data = self.get("/search/repositories", q=query, sort=sort, order="desc",
                            per_page=per_page, page=page)
            items = data.get("items") or []
            for it in items:
                yield it
                seen += 1
                if seen >= max_results:
                    return
            if len(items) < per_page:
                return
            page += 1
            time.sleep(2.1 if not self.token else 0.3)   # search: 10/min unauthenticated

    def owner_repositories(self, owner: str, max_results: int = 1000) -> Iterator[dict]:
        kind = "orgs"
        try:
            self.get(f"/orgs/{quote(owner)}")
        except GitHubError as e:
            if e.status != 404:
                raise
            kind = "users"
        page, seen = 1, 0
        while seen < max_results:
            items = self.get(f"/{kind}/{quote(owner)}/repos", per_page=100, page=page, type="public") or []
            for it in items:
                yield it
                seen += 1
            if len(items) < 100:
                return
            page += 1

    # --------------------------------------------------------------- reading
    def repo(self, full_name: str) -> dict:
        return self.get(f"/repos/{full_name}")

    def commit(self, full_name: str, ref: str) -> dict:
        return self.get(f"/repos/{full_name}/commits/{quote(ref, safe='')}")

    def readme(self, full_name: str, ref: str) -> Optional[dict]:
        try:
            d = self.get(f"/repos/{full_name}/readme", ref=ref)
        except GitHubError as e:
            if e.status == 404:
                return None
            raise
        text = base64.b64decode(d.get("content") or "").decode("utf-8", errors="replace")
        return {"path": d.get("path"), "sha": d.get("sha"), "text": text, "api_url": d.get("url")}

    def releases(self, full_name: str, n: int = 30) -> list[dict]:
        try:
            return self.get(f"/repos/{full_name}/releases", per_page=min(n, 100)) or []
        except GitHubError as e:
            if e.status == 404:
                return []
            raise

    def tags(self, full_name: str, n: int = 30) -> list[dict]:
        try:
            return self.get(f"/repos/{full_name}/tags", per_page=min(n, 100)) or []
        except GitHubError:
            return []

    def contributors(self, full_name: str, n: int = 10) -> list[dict]:
        try:
            return self.get(f"/repos/{full_name}/contributors", per_page=n) or []
        except GitHubError:
            return []

    def languages(self, full_name: str) -> dict:
        try:
            return self.get(f"/repos/{full_name}/languages") or {}
        except GitHubError:
            return {}

    def tree(self, full_name: str, sha: str) -> dict:
        return self.get(f"/repos/{full_name}/git/trees/{sha}", recursive="1")

    def raw_file(self, full_name: str, sha: str, path: str) -> Optional[str]:
        url = f"{RAW}/{full_name}/{sha}/{quote(path)}"
        try:
            return self._request(url, accept="*/*", raw=True)
        except GitHubError as e:
            if e.status == 404:
                return None
            raise

    def commit_activity(self, full_name: str) -> list[dict]:
        """Weekly commit totals for the last 52 weeks. GitHub computes this lazily and
        answers 202 while it computes; retried with back-off, then given up (an empty
        list: the next refresh fills the missing weeks, observations are per week)."""
        url = f"{API}/repos/{full_name}/stats/commit_activity"
        for wait in (3, 6, 12, 0):
            try:
                d = self._request(url)
            except GitHubError:
                return []
            if isinstance(d, list) and d:
                return d
            time.sleep(wait)
        return []

    def rate_limit(self) -> dict:
        return self.get("/rate_limit")
