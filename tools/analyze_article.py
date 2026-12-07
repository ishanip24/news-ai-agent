"""`analyze_article` — the "Deep Read" tool.

Given a URL, this does two things the stock `get_news_articles` tool can't:

1. **Clean extraction.** We use `trafilatura`, a modern boilerplate-removal
   library, to pull just the article body + metadata (author, date, etc.)
   out of the raw HTML. This is *much* cleaner than a generic `requests` +
   markdownify pass, which drags in nav bars, cookie banners, related-articles
   rails, and footers that confuse the LLM.

2. **Structured LLM extraction.** We hand the clean text to the same LLM the
   agent uses and ask for a typed brief — TL;DR, key claims, named entities,
   quoted sources, tone, and reading time — returned as JSON. Downstream the
   agent gets a ready-to-reason-over object instead of a wall of prose.

If the LLM extraction step fails for any reason (network hiccup, bad JSON,
model timeout) we gracefully fall back to returning just the deterministic
fields so the agent still gets *something* useful.
"""

from __future__ import annotations

import json as _json
from typing import Any

from smolagents import tool

from tools._llm import chat, extract_json


# Prompt kept out of the function body so it's easy to tweak without touching
# control flow. The explicit schema dramatically improves the odds that the
# model returns parseable JSON on the first try.
_EXTRACTION_PROMPT = """You are an information-extraction system for news articles.

Given the article text below, return a SINGLE JSON object (no prose, no code
fences) with exactly these keys:

{{
  "tldr": string,                          // 2-3 sentence plain-English summary
  "key_claims": [string, ...],             // 3-7 concrete factual claims from the article
  "entities": {{
      "people": [string, ...],
      "orgs":   [string, ...],
      "places": [string, ...]
  }},
  "quotes": [ {{"speaker": string, "text": string}}, ... ],  // direct quotes only
  "tone":  "neutral" | "opinion" | "analysis" | "promotional",
  "reading_time_min": integer              // rough estimate, round up
}}

Rules:
- Only include facts/entities/quotes actually present in the text.
- If a field has no content, use an empty list or empty string, never null.
- Do NOT include any text outside the JSON object.

ARTICLE:
\"\"\"
{article}
\"\"\"
"""


def _fetch_clean_article(url: str) -> dict[str, Any] | None:
    """Download `url` and return cleaned article text + metadata, or None.

    `trafilatura.fetch_url` handles User-Agent, redirects, and basic retries.
    `extract(..., output_format="json", with_metadata=True)` returns the
    article body plus title/author/date/sitename in one shot.
    """
    try:
        # Imported lazily so the dep isn't required at package import time.
        import trafilatura
    except ImportError as e:
        raise ImportError(
            "`analyze_article` requires `trafilatura`. "
            "Install with: pip install trafilatura"
        ) from e

    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return None

    raw = trafilatura.extract(
        downloaded,
        output_format="json",
        with_metadata=True,
        include_comments=False,     # user comments are noise for news analysis
        include_tables=False,
        favor_precision=True,       # prefer dropping ambiguous content over keeping junk
    )
    if not raw:
        return None

    try:
        return _json.loads(raw)
    except Exception:
        return None


def _analyze_article_impl(url: str) -> dict:
    """Core implementation — kept as a plain function so other tools (e.g.
    `compare_coverage`) can call it directly without going through the
    smolagents Tool wrapper."""

    # ---- Stage 1: deterministic fetch + clean extraction --------------------
    article = _fetch_clean_article(url)
    if not article:
        return {"url": url, "error": "Could not fetch or extract article content."}

    text: str = (article.get("text") or "").strip()
    if not text:
        return {"url": url, "error": "Article body was empty after extraction."}

    # Keep the prompt within model context. ~8k chars ≈ 1.5–2k tokens, leaving
    # ample room for the schema + response. Truncation beats OOM/timeouts.
    trimmed = text[:8000]

    # Deterministic fields — trusted metadata we got from trafilatura.
    base: dict[str, Any] = {
        "url": url,
        "title": article.get("title") or "",
        "author": article.get("author") or "",
        "published": article.get("date") or "",
        "source": article.get("sitename") or "",
        "word_count": len(text.split()),
    }

    # ---- Stage 2: LLM structured extraction ---------------------------------
    try:
        raw = chat(_EXTRACTION_PROMPT.format(article=trimmed))
        parsed = extract_json(raw)
    except Exception as e:
        # Network/model failure — still return the deterministic bits.
        return {**base, "error": f"LLM extraction failed: {e}"}

    if not isinstance(parsed, dict):
        return {**base, "error": "LLM did not return a JSON object."}

    # Merge: LLM fields first, deterministic fields second so trusted
    # metadata (url, title, author, date, source) always wins any conflict.
    return {**parsed, **base}


@tool
def analyze_article(url: str) -> dict:
    """Read a news article at `url` and return a structured brief.

    Fetches the page, strips boilerplate, and uses an LLM to extract a
    summary, key factual claims, named entities (people/orgs/places),
    direct quotes, overall tone, and estimated reading time.

    Prefer this over `visit_webpage` whenever the goal is to understand or
    reason about a news article — the output is structured and much shorter
    than raw markdown.

    Args:
        url: Direct URL to a news article (not a listing page or homepage).

    Returns:
        A dict with keys: url, title, author, published, source, word_count,
        tldr, key_claims, entities, quotes, tone, reading_time_min.
        On failure the dict contains an `error` key describing what went wrong.
    """
    return _analyze_article_impl(url)
