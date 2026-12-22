"""LLM providers. Each returns (reading dict, meta dict) for a system + user prompt.

meta records what produced the reading, for provenance: provider, model as requested,
model as served (and its digest / version when the server reports one), endpoint,
request time, token usage, prompt sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from github2kg import __version__
from github2kg.github import now_iso

DEFAULT_MODELS = {
    "ollama": "llama3.1:8b",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-opus-5-5",
}
DEFAULT_URLS = {
    "ollama": "http://localhost:11434",
    "openai": "https://api.openai.com/v1",
}


class LLMError(Exception):
    pass


class HostModeRequired(Exception):
    """provider=host: the calling agent (e.g. Claude Code with the github2kg skill) reads
    the prepared bundle and writes the reading JSON; see `github2kg prepare` / `ingest`."""


def _post_json(url: str, body: dict, headers: dict, timeout: int) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json",
                                           "User-Agent": f"github2kg/{__version__}", **headers})
    try:
        with urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:500]
        raise LLMError(f"{url}: HTTP {e.code}: {detail}") from None
    except URLError as e:
        raise LLMError(f"{url}: {e.reason}") from None
    except (TimeoutError, OSError) as e:
        raise LLMError(f"{url}: {e or 'timed out'} (raise llm.timeout, or use a smaller model / llm.max_source_chars)") from None


def _get_json(url: str, timeout: int) -> Any:
    try:
        with urlopen(Request(url, headers={"User-Agent": f"github2kg/{__version__}"}), timeout=timeout) as r:
            return json.loads(r.read())
    except (HTTPError, URLError, ValueError, OSError):
        return None


def parse_json_text(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise LLMError("model returned no JSON object")
    return json.loads(text[start:end + 1])


class Provider:
    name = "base"

    def __init__(self, cfg: dict):
        c = cfg["llm"]
        self.cfg = c
        self.model = c.get("model") or DEFAULT_MODELS.get(self.name, "")
        self.base_url = (c.get("base_url") or DEFAULT_URLS.get(self.name, "")).rstrip("/")
        self.timeout = int(c.get("timeout", 600))
        self.temperature = float(c.get("temperature", 0.0))

    def api_key(self, default_envs: list[str]) -> Optional[str]:
        envs = [self.cfg["api_key_env"]] if self.cfg.get("api_key_env") else default_envs
        for e in envs:
            if os.environ.get(e):
                return os.environ[e]
        return None

    def complete(self, system: str, user: str, schema: dict) -> tuple[dict, dict]:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"provider": self.name, "model": self.model, "base_url": self.base_url}

    def _meta(self, system: str, user: str, **kw) -> dict:
        return {"provider": self.name, "model_requested": self.model, "endpoint": self.base_url,
                "requested_at": kw.pop("requested_at"), "completed_at": now_iso(),
                "prompt_sha256": hashlib.sha256((system + "\n\x1e\n" + user).encode()).hexdigest(),
                "temperature": self.temperature, **kw}


class Ollama(Provider):
    """Ollama /api/chat with `format` set to the JSON schema (structured outputs)."""
    name = "ollama"

    def model_info(self) -> dict:
        info = {}
        tags = _get_json(f"{self.base_url}/api/tags", 10) or {}
        for m in tags.get("models") or []:
            if m.get("name") == self.model or m.get("model") == self.model:
                info["model_digest"] = m.get("digest")
                info["model_modified_at"] = m.get("modified_at")
                d = m.get("details") or {}
                info["model_family"] = d.get("family")
                info["model_parameter_size"] = d.get("parameter_size")
                info["model_quantization"] = d.get("quantization_level")
        return info

    def complete(self, system, user, schema):
        at = now_iso()
        body = {"model": self.model, "stream": False, "format": schema,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": self.temperature, "num_ctx": int(self.cfg.get("num_ctx", 32768)),
                            "num_predict": int(self.cfg.get("max_output_tokens", 6000))}}
        r = _post_json(f"{self.base_url}/api/chat", body, {}, self.timeout)
        content = (r.get("message") or {}).get("content") or ""
        meta = self._meta(system, user, requested_at=at, model_served=r.get("model"),
                          usage={"input_tokens": r.get("prompt_eval_count"), "output_tokens": r.get("eval_count")},
                          done_reason=r.get("done_reason"), **self.model_info())
        if r.get("done_reason") == "length":
            raise LLMError("ollama stopped at the length limit (llm.max_output_tokens / llm.num_ctx); "
                           "small models can loop inside JSON: try a larger model")
        return parse_json_text(content), meta


class OpenAICompatible(Provider):
    """POST {base_url}/chat/completions: OpenAI, vLLM, LM Studio, llama.cpp server,
    OpenRouter, Groq, Together, ... Uses json_schema structured output and falls back
    to json_object mode for servers that do not support schemas."""
    name = "openai"

    def complete(self, system, user, schema):
        at = now_iso()
        key = self.api_key(["OPENAI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY"])
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        base = {"model": self.model, "temperature": self.temperature,
                "max_tokens": int(self.cfg.get("max_output_tokens", 6000)),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        try:
            r = _post_json(f"{self.base_url}/chat/completions",
                           {**base, "response_format": {"type": "json_schema", "json_schema": {
                               "name": "repository_reading", "strict": True, "schema": schema}}},
                           headers, self.timeout)
            mode = "json_schema"
        except LLMError as e:
            if "HTTP 400" not in str(e) and "HTTP 422" not in str(e):
                raise
            base["messages"][0]["content"] = system + "\n\nJSON schema:\n" + json.dumps(schema)
            r = _post_json(f"{self.base_url}/chat/completions",
                           {**base, "response_format": {"type": "json_object"}}, headers, self.timeout)
            mode = "json_object"
        choice = (r.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            raise LLMError("the model stopped at its output limit")
        content = (choice.get("message") or {}).get("content") or ""
        u = r.get("usage") or {}
        meta = self._meta(system, user, requested_at=at, model_served=r.get("model"),
                          system_fingerprint=r.get("system_fingerprint"), response_id=r.get("id"),
                          structured_output_mode=mode,
                          usage={"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")})
        return parse_json_text(content), meta


# Models that accept server-side refusal fallbacks with the "default" routing.
_FALLBACK_DEFAULT = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}


class Anthropic(Provider):
    """Claude through the official `anthropic` SDK, with structured outputs
    (output_config.format) so the reply is JSON that matches the schema."""
    name = "anthropic"

    def complete(self, system, user, schema):
        try:
            import anthropic
        except ImportError:
            raise LLMError("provider=anthropic needs the SDK: pip install 'github2kg[anthropic]'") from None
        at = now_iso()
        client = anthropic.Anthropic(base_url=self.cfg.get("base_url") or None, timeout=self.timeout)
        params = dict(model=self.model, max_tokens=16000, system=system,
                      messages=[{"role": "user", "content": user}],
                      output_config={"effort": self.cfg.get("effort", "medium"),
                                     "format": {"type": "json_schema", "schema": schema}})
        try:
            if self.model in _FALLBACK_DEFAULT:
                resp = client.beta.messages.create(**params, betas=["server-side-fallback-2026-07-01"],
                                                   fallbacks="default")
            else:
                resp = client.messages.create(**params)
        except anthropic.RateLimitError as e:
            raise LLMError(f"Claude rate limit: {e}") from None
        except anthropic.APIStatusError as e:
            raise LLMError(f"Claude API error {e.status_code}: {e.message}") from None
        except anthropic.APIConnectionError as e:
            raise LLMError(f"cannot reach the Claude API: {e}") from None
        if resp.stop_reason == "refusal":
            raise LLMError("Claude declined this request (stop_reason=refusal)")
        if resp.stop_reason == "max_tokens":
            raise LLMError("Claude stopped at max_tokens")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        u = resp.usage
        meta = self._meta(system, user, requested_at=at, model_served=resp.model, response_id=resp.id,
                          endpoint=str(client.base_url),
                          usage={"input_tokens": getattr(u, "input_tokens", None),
                                 "output_tokens": getattr(u, "output_tokens", None)})
        meta["endpoint"] = str(client.base_url)
        return json.loads(text), meta


class Host(Provider):
    name = "host"

    def complete(self, system, user, schema):
        raise HostModeRequired()


class NoLLM(Provider):
    name = "none"

    def complete(self, system, user, schema):
        raise HostModeRequired()


PROVIDERS = {"ollama": Ollama, "openai": OpenAICompatible, "anthropic": Anthropic,
             "claude": Anthropic, "host": Host, "none": NoLLM}


def get_provider(cfg: dict) -> Provider:
    name = (cfg["llm"].get("provider") or "ollama").lower()
    if name not in PROVIDERS:
        raise LLMError(f"unknown llm.provider {name!r}; choose one of {', '.join(PROVIDERS)}")
    return PROVIDERS[name](cfg)


def read_with_retries(provider: Provider, system: str, user: str, schema: dict, validate, retries: int = 1):
    """Ask, validate, and re-ask once with the validation errors."""
    last_err = None
    msg = user
    for attempt in range(retries + 1):
        try:
            reading, meta = provider.complete(system, msg, schema)
        except (LLMError, ValueError) as e:
            last_err = str(e)
            if attempt < retries:
                time.sleep(2)
                continue
            raise LLMError(last_err) from None
        errors = validate(reading)
        if not errors:
            meta["attempts"] = attempt + 1
            return reading, meta
        last_err = "; ".join(errors[:10])
        msg = user + "\n\nYour previous answer did not match the schema: " + last_err + "\nReturn a corrected JSON object."
    raise LLMError(f"reading did not validate after {retries + 1} attempts: {last_err}")
