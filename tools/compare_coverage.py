"""`compare_coverage` — multi-source consensus & contradiction detector.

This is the news-native superpower: given a topic, fan out across multiple
sources (and optionally multiple regions), deep-read each article, then
cluster the extracted claims into what sources agree on, what only one
source says, and where they directly contradict each other.

Workflow:
  1. For each requested region, search DDG News for the topic to get a set
     of candidate articles.
  2. Run `analyze_article` on each URL to get structured claims per source.
     This is the expensive step; we cap it with `sources_per_region` and
     run sequentially (DDG and HF both rate-limit aggressively in parallel).
  3. Hand the pooled, source-tagged claims to the LLM and ask it to cluster
     them into:
       - agreed_facts    : claims corroborated by >= 2 sources
       - single_source   : claims only one source makes (not necessarily
                           wrong — just un-corroborated)
       - contradictions  : claims where sources disagree on fact/number/
                           attribution (shown side by side)
  4. Return the structured report with per-claim citations back to the
     original URLs so the agent can cite its work.
"""

from __future__ import annotations

from typing import Any

from duckduckgo_search import DDGS
from smolagents import tool

from tools._llm import chat, extract_json
# Import the plain impl, not the @tool-wrapped version, so we can call it
# like a normal function from inside another tool.
from tools.analyze_article import _analyze_article_impl


# We pass a compact, numbered representation of every claim to the model.
# Numbering makes it cheap for the model to reference specific claims when
# building clusters, and cheap for us to map them back to URLs.
_CONSENSUS_PROMPT = """You are a news-analysis assistant. Below is a list of
factual claims extracted from multiple news articles about the same topic.
Each claim is tagged with [S<id>] indicating its source article.

Cluster the claims and return a SINGLE JSON object (no prose, no code fences):

{{
  "agreed_facts": [
      {{"claim": string, "sources": [int, ...]}}   // >= 2 distinct source ids
  ],
  "single_source": [
      {{"claim": string, "source": int}}           // exactly 1 source id
  ],
  "contradictions": [
      {{
        "topic": string,                           // what the dispute is about
        "versions": [
            {{"claim": string, "source": int}}, ...
        ]
      }}
  ],
  "regional_framing": string                       // 1-2 sentence note on
                                                   // whether sources from
                                                   // different regions frame
                                                   // the story differently
}}

Rules:
- Merge semantically equivalent claims (same fact, different wording) into one.
- Only put claims in `contradictions` if sources genuinely disagree, not just
  cover different angles.
- Use the integer source ids from the [S<id>] tags, never invent new ones.

CLAIMS:
{claims_block}

SOURCES:
{sources_block}
"""


def _ddg_news(topic: str, region: str, max_results: int) -> list[dict[str, str]]:
    """Thin wrapper around DDGS().news with defensive defaults.

    We swallow exceptions here because DDG occasionally rate-limits or
    returns transient errors; an empty list lets the caller continue with
    whatever other regions did succeed.
    """
    try:
        return list(
            DDGS().news(
                keywords=topic,
                region=region,
                safesearch="moderate",
                timelimit="w",            # last week — fresh but wide enough to find corroboration
                max_results=max_results,
            )
        )
    except Exception:
        return []


@tool
def compare_coverage(
    topic: str,
    regions: list[str] | None = None,
    sources_per_region: int = 3,
) -> dict:
    """Pull coverage of a topic from multiple sources/regions and report
    what they agree on, what only one source says, and where they contradict
    each other.

    Use this when the user asks things like:
      - "What's the consensus on X?"
      - "Compare how US vs UK press are covering Y."
      - "Is this claim corroborated across sources?"

    Args:
        topic: Search query describing the event or subject.
        regions: DDG region codes (e.g. ["us-en", "uk-en"]). Defaults to ["us-en"].
        sources_per_region: How many articles to analyze per region. Keep
            small (2-4) — each one triggers a full `analyze_article` call,
            which fetches the page and runs an LLM extraction.

    Returns:
        A dict with keys: topic, regions, sources, agreed_facts,
        single_source, contradictions, regional_framing, errors.
    """
    regions = regions or ["us-en"]

    # ---- Stage 1: gather candidate articles across regions ------------------
    candidates: list[dict[str, str]] = []
    for region in regions:
        for hit in _ddg_news(topic, region, sources_per_region):
            candidates.append({
                "url": hit.get("url", ""),
                "title": hit.get("title", ""),
                "region": region,
            })

    # De-dup by URL in case the same article shows up in multiple regions
    # (common for wire stories like AP/Reuters republished worldwide).
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for c in candidates:
        if c["url"] and c["url"] not in seen:
            seen.add(c["url"])
            unique.append(c)

    if not unique:
        return {"topic": topic, "regions": regions, "error": "No articles found."}

    # ---- Stage 2: deep-read each article (slow step) ------------------------
    sources: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    all_claims: list[tuple[int, str]] = []  # (source_id, claim_text)

    for sid, cand in enumerate(unique):
        brief = _analyze_article_impl(cand["url"])
        if brief.get("error") and not brief.get("key_claims"):
            # Extraction totally failed — record it and move on.
            errors.append({"url": cand["url"], "error": brief["error"]})
            continue

        sources.append({
            "id": sid,
            "url": cand["url"],
            "title": brief.get("title") or cand["title"],
            "source": brief.get("source", ""),
            "region": cand["region"],
            "tldr": brief.get("tldr", ""),
        })
        for claim in brief.get("key_claims") or []:
            all_claims.append((sid, claim))

    if not all_claims:
        return {
            "topic": topic,
            "regions": regions,
            "sources": sources,
            "errors": errors,
            "error": "No claims could be extracted from any source.",
        }

    # ---- Stage 3: LLM reduce → consensus / contradiction clusters -----------
    # Build the two blocks the prompt expects. Keeping sources separate from
    # claims gives the model context about *who* is saying what (region,
    # outlet) which improves the regional_framing summary.
    claims_block = "\n".join(f"[S{sid}] {claim}" for sid, claim in all_claims)
    sources_block = "\n".join(
        f"S{s['id']} ({s['region']}, {s['source'] or 'unknown'}): {s['title']}"
        for s in sources
    )

    try:
        raw = chat(_CONSENSUS_PROMPT.format(
            claims_block=claims_block,
            sources_block=sources_block,
        ))
        report = extract_json(raw) or {}
    except Exception as e:
        report = {"error": f"LLM reduce failed: {e}"}

    # ---- Stage 4: assemble final report with source metadata ----------------
    # Returning `sources` alongside the clusters lets the agent cite real URLs
    # when it quotes a claim (e.g. "S2 reports X — source: nytimes.com/...").
    return {
        "topic": topic,
        "regions": regions,
        "sources": sources,
        "agreed_facts": report.get("agreed_facts", []),
        "single_source": report.get("single_source", []),
        "contradictions": report.get("contradictions", []),
        "regional_framing": report.get("regional_framing", ""),
        "errors": errors,
    }
