"""Shared LLM helper used by the news-analysis tools.

We reuse the same Hugging Face Inference model that powers the main CodeAgent
so these tools don't need their own credentials or model config. The client
is constructed lazily on first use to avoid paying the setup cost at import
time (important because this module is imported indirectly by `app.py` at
startup).
"""

from __future__ import annotations

import json
import re
from typing import Any

from smolagents import HfApiModel


# Module-level singleton so repeated tool calls reuse one client/session
# instead of rebuilding an HTTP client per call.
_MODEL: HfApiModel | None = None


def get_model() -> HfApiModel:
    """Return a lazily-constructed HfApiModel.

    Config mirrors `app.py` but with a lower temperature — these tools do
    structured extraction/reduction where we want deterministic JSON, not
    creative prose.
    """
    global _MODEL
    if _MODEL is None:
        _MODEL = HfApiModel(
            model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
            max_tokens=2048,
            temperature=0.1,            # low temp = stable, parseable JSON
            custom_role_conversions=None,
        )
    return _MODEL


def chat(prompt: str, system: str | None = None) -> str:
    """Send a single-turn prompt to the shared model and return the raw text.

    smolagents' models accept a list of role/content message dicts and
    return a ChatMessage-like object with a `.content` attribute.
    """
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = get_model()(messages)
    # Defensive: some backends return a plain string instead of a message obj.
    return getattr(response, "content", str(response))


def extract_json(text: str) -> Any:
    """Best-effort JSON extraction from an LLM response.

    LLMs often wrap JSON in ```json fences or add leading/trailing prose.
    Strategy:
      1. Strip a ```json ... ``` (or plain ``` ... ```) fence if present.
      2. Try a direct `json.loads`.
      3. Fall back to grabbing the first balanced `{...}` or `[...]` block
         via regex and parsing that.
    Returns None if nothing parses — callers should handle that gracefully.
    """
    text = text.strip()

    # (1) Strip code fences — common wrapper when models "helpfully" format output.
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    # (2) Direct parse — fast path when the model behaved.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # (3) Regex fallback — grab the first {...} or [...] blob.
    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    return None
