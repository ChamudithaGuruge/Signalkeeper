"""Thin client for an on-prem, OpenAI-compatible LLM (vLLM / Ollama / TGI).

If SK_LLM_BASE_URL is not set, or the call fails, every caller falls back to
deterministic rules, so the workflow never blocks on the LLM.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from .config import SETTINGS

log = logging.getLogger(__name__)
_client = None


def available() -> bool:
    return bool(SETTINGS.llm_base_url)


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI  # openai>=1.0 talks to any OpenAI-compatible server

        _client = OpenAI(base_url=SETTINGS.llm_base_url, api_key=SETTINGS.llm_api_key,
                         timeout=SETTINGS.llm_timeout_s)
    return _client


def chat(system: str, user: str, temperature: float = 0.0, max_tokens: int = 1500) -> Optional[str]:
    if not available():
        return None
    try:
        resp = _get_client().chat.completions.create(
            model=SETTINGS.llm_model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content
    except Exception as exc:  # network down, model not loaded, etc.
        log.warning("LLM call failed, using rule fallback: %s", exc)
        return None


_JSON_RE = re.compile(r"(\[.*\]|\{.*\})", re.S)


def chat_json(system: str, user: str) -> Optional[Any]:
    """Ask for JSON and parse it robustly (strips ``` fences / chatter)."""
    raw = chat(system + "\nReturn ONLY valid JSON. No prose, no markdown.", user)
    if raw is None:
        return None
    m = _JSON_RE.search(raw)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        log.warning("LLM returned invalid JSON: %s", raw[:300])
        return None
