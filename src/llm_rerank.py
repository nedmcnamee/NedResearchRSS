"""Optional second-stage LLM rerank for shortlisted papers.

Returns (scored_papers, llm_warning) where llm_warning is None on success or
a human-readable string if LLM reranking was skipped/aborted (e.g. no credits).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
KB_PATH = REPO_ROOT / "data" / "knowledgebase.md"
RATINGS_PATH = REPO_ROOT / "data" / "ratings.json"


class FatalAPIError(Exception):
    """Raised on non-retryable billing/auth errors to abort remaining batches."""


def _is_credit_or_auth_error(exc: Exception) -> str | None:
    """Return a short user-facing reason if exc is a credit/billing/auth error."""
    msg = str(exc).lower()
    if "credit balance is too low" in msg or "insufficient" in msg or "billing" in msg:
        return "Anthropic credit balance too low — showing Stage-1 scores."
    if "invalid x-api-key" in msg or "authentication" in msg or "401" in msg:
        return "Anthropic API key invalid — showing Stage-1 scores."
    return None


def load_knowledgebase() -> tuple[str | None, str | None]:
    if not KB_PATH.exists():
        return None, None
    try:
        text = KB_PATH.read_text(encoding="utf-8")
    except OSError:
        return None, None
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text.strip(), digest[:16]


def load_ratings() -> tuple[dict[str, dict], str | None]:
    if not RATINGS_PATH.exists():
        return {}, None
    try:
        with open(RATINGS_PATH) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}, None
    ratings = data.get("ratings") or {}
    if not ratings:
        return {}, None
    digest = hashlib.sha256(
        json.dumps(sorted(ratings.items()), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return ratings, digest[:16]


def build_calibration_section(ratings: dict[str, dict], max_per_group: int = 25) -> str:
    high: list[tuple[str, int, str]] = []
    low: list[tuple[str, int, str]] = []
    for pid, info in ratings.items():
        score = info.get("score", 0)
        title = info.get("title") or pid
        rated_at = info.get("rated_at", "")
        if score >= 4:
            high.append((title, score, rated_at))
        elif 1 <= score <= 2:
            low.append((title, score, rated_at))
    if not high and not low:
        return ""
    high.sort(key=lambda x: x[2], reverse=True)
    low.sort(key=lambda x: x[2], reverse=True)
    high = high[:max_per_group]
    low = low[:max_per_group]

    lines = ["\n--- CALIBRATION FROM RESEARCHER RATINGS ---"]
    if high:
        lines.append("Papers the researcher rated highly (score similar papers higher):")
        for title, s, _ in high:
            lines.append(f'- "{title}" ({s}\u2605)')
    if low:
        lines.append("Papers the researcher rated poorly (score similar papers lower):")
        for title, s, _ in low:
            lines.append(f'- "{title}" ({s}\u2605)')
    lines.append("--- END CALIBRATION ---")
    return "\n".join(lines)


# ---------- cache I/O ----------


def _load_cache(
    cache_path: Path, model: str, kb_hash: str | None, ratings_hash: str | None
) -> dict[str, dict]:
    if not cache_path.exists():
        return {}
    try:
        with open(cache_path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    for key, current in [("model", model), ("kb_hash", kb_hash), ("ratings_hash", ratings_hash)]:
        if data.get(key) != current:
            print(f"  llm_rerank: cached {key}={data.get(key)!r} != {current!r} — resetting cache")
            return {}
    return dict(data.get("entries") or {})


def _save_cache(
    cache_path: Path,
    model: str,
    kb_hash: str | None,
    ratings_hash: str | None,
    entries: dict[str, dict],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "kb_hash": kb_hash,
        "ratings_hash": ratings_hash,
        "entries": entries,
    }
    with open(cache_path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


# ---------- prompt + batch parsing ----------


_SYSTEM_PROMPT_TEMPLATE = (
    "You are filtering academic papers for a researcher. For EACH paper provided, "
    "score it from 0 (irrelevant) to 100 (must-read) based on how well it matches "
    "the researcher's active work, methods, and interests below. Prioritise direct "
    "overlap with their listed core research areas and active projects over generic "
    "topical similarity. Give a single concise sentence justifying each score. "
    "Respond ONLY as a JSON array of objects, one per input paper, with keys: "
    "'idx' (integer matching the input index), 'score' (integer 0-100), and "
    "'reason' (string). No prose outside the JSON array.\n\n"
    "--- RESEARCHER PROFILE ---\n"
    "{profile}\n"
    "--- END PROFILE ---"
)


def _build_system_prompt(profile: str, calibration: str = "") -> str:
    prompt = _SYSTEM_PROMPT_TEMPLATE.format(profile=profile.strip())
    if calibration:
        prompt += "\n\n" + calibration.strip()
    return prompt


def _build_batch_prompt(batch: list[dict]) -> str:
    parts = []
    for idx, paper in enumerate(batch):
        abstract = (paper.get("abstract") or "").strip()
        if len(abstract) > 1200:
            abstract = abstract[:1200].rstrip() + "…"
        parts.append(
            f"[{idx}] Title: {paper.get('title', '').strip()}\n"
            f"Abstract: {abstract or '(no abstract)'}"
        )
    return "\n\n".join(parts) + "\n\nRespond with a JSON array only."


def _parse_batch_response(text: str, batch: list[dict]) -> dict[str, dict]:
    if not text:
        return {}
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].lstrip()
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        arr = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    if not isinstance(arr, list):
        return {}

    out: dict[str, dict] = {}
    for item in arr:
        if not isinstance(item, dict):
            continue
        idx = item.get("idx")
        score = item.get("score")
        reason = item.get("reason")
        if (
            isinstance(idx, int)
            and 0 <= idx < len(batch)
            and isinstance(score, (int, float))
            and isinstance(reason, str)
        ):
            pid = batch[idx]["id"]
            out[pid] = {
                "score": max(0, min(100, int(round(score)))),
                "reason": reason.strip(),
            }
    return out


# ---------- async batch dispatch ----------


async def _score_batch(
    client,
    model: str,
    system_blocks: list[dict],
    batch: list[dict],
) -> dict[str, dict]:
    user_prompt = _build_batch_prompt(batch)
    try:
        msg = await client.messages.create(
            model=model,
            max_tokens=160 * len(batch),
            system=system_blocks,
            messages=[{"role": "user", "content": user_prompt}],
        )
    except Exception as e:
        fatal_msg = _is_credit_or_auth_error(e)
        if fatal_msg:
            raise FatalAPIError(fatal_msg) from e
        print(f"  llm_rerank: batch API error: {e}", file=sys.stderr)
        return {}
    text_blocks = [b.text for b in msg.content if getattr(b, "type", None) == "text"]
    return _parse_batch_response("".join(text_blocks), batch)


async def _score_many(
    papers_to_score: list[dict],
    model: str,
    system_prompt: str,
    max_concurrent: int,
    batch_size: int,
) -> tuple[dict[str, dict], str | None]:
    from anthropic import AsyncAnthropic

    client = AsyncAnthropic()
    # Ephemeral prompt caching on the KB + calibration system prompt (~90% input savings)
    system_blocks = [
        {
            "type": "text",
            "text": system_prompt,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    batches = [
        papers_to_score[i : i + batch_size]
        for i in range(0, len(papers_to_score), batch_size)
    ]

    results: dict[str, dict] = {}
    abort_reason: str | None = None
    sem = asyncio.Semaphore(max_concurrent)

    # Warm the prompt cache with batch 0 first (also fails fast if out of credits)
    if batches:
        try:
            first = await _score_batch(client, model, system_blocks, batches[0])
            now_iso = datetime.now(timezone.utc).isoformat()
            for pid, parsed in first.items():
                parsed["model"] = model
                parsed["scored_at"] = now_iso
                results[pid] = parsed
        except FatalAPIError as e:
            return results, str(e)

    async def worker(batch: list[dict]) -> None:
        nonlocal abort_reason
        if abort_reason is not None:
            return
        async with sem:
            if abort_reason is not None:
                return
            try:
                parsed_map = await _score_batch(client, model, system_blocks, batch)
            except FatalAPIError as e:
                abort_reason = str(e)
                return
            now_iso = datetime.now(timezone.utc).isoformat()
            for pid, parsed in parsed_map.items():
                parsed["model"] = model
                parsed["scored_at"] = now_iso
                results[pid] = parsed

    if len(batches) > 1:
        await asyncio.gather(*(worker(b) for b in batches[1:]))

    return results, abort_reason


# ---------- public entrypoint ----------


def rerank(scored: list[dict], config: dict) -> tuple[list[dict], str | None]:
    """Stage 2: re-score shortlisted papers with Claude.

    Returns (scored_papers, llm_warning). If credits are exhausted or the key
    is missing, gracefully falls back to Stage-1 scores and returns a warning.
    """
    rcfg = (config.get("scoring") or {}).get("llm_rerank") or {}
    if not rcfg.get("enabled"):
        print("  llm_rerank: disabled in config; skipping")
        return scored, None

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        warn = "ANTHROPIC_API_KEY not set — showing Stage-1 scores."
        print(f"::warning::{warn}", file=sys.stderr)
        return scored, warn

    model = rcfg.get("model", "claude-haiku-4-5")
    threshold = float(rcfg.get("apply_to_min_score", 18))
    max_candidates = int(rcfg.get("max_candidates", 180))
    batch_size = max(1, int(rcfg.get("batch_size", 10)))
    blend_w = float(rcfg.get("blend_weight", 0.5))
    cache_path = REPO_ROOT / rcfg.get("cache_path", "data/llm_cache.json")
    max_concurrent = int(rcfg.get("max_concurrent", 2))

    kb_text, kb_hash = load_knowledgebase()
    if kb_text:
        profile = kb_text
        print(f"  llm_rerank: using knowledgebase.md ({len(kb_text)} chars, hash={kb_hash})")
    else:
        profile = (
            rcfg.get("profile_brief")
            or ", ".join((config.get("research_profile") or {}).get("tier1_keywords") or [])
        )
        print("  llm_rerank: no data/knowledgebase.md found; using profile_brief")

    ratings, ratings_hash = load_ratings()
    calibration = build_calibration_section(ratings) if ratings else ""
    system_prompt = _build_system_prompt(profile, calibration)

    cache = _load_cache(cache_path, model, kb_hash, ratings_hash)

    # Pre-filter: floor + top-K by source-weighted Stage-1 score
    eligible = [p for p in scored if p.get("final_score", 0) >= threshold]
    eligible.sort(
        key=lambda p: p.get("final_score", 0) * float(p.get("source_weight", 1.0)),
        reverse=True,
    )
    shortlisted = eligible[:max_candidates]
    if not shortlisted:
        print(f"  llm_rerank: no papers above threshold ({threshold}); skipping")
        return scored, None

    cached = [p for p in shortlisted if p["id"] in cache]
    fresh = [p for p in shortlisted if p["id"] not in cache]
    print(
        f"  llm_rerank: {len(shortlisted)}/{len(eligible)} candidates "
        f"(floor={threshold:.0f}, cap={max_candidates}) | "
        f"{len(cached)} cached, {len(fresh)} new in {(len(fresh) + batch_size - 1) // batch_size} batches"
    )

    llm_warning: str | None = None
    if fresh:
        new_results, abort_reason = asyncio.run(
            _score_many(fresh, model, system_prompt, max_concurrent, batch_size)
        )
        if new_results:
            cache.update(new_results)
            _save_cache(cache_path, model, kb_hash, ratings_hash, cache)
        if abort_reason:
            llm_warning = abort_reason
            # GitHub Actions warning annotation (shows up prominently in workflow UI)
            print(f"::warning::LLM rerank aborted: {abort_reason}", file=sys.stderr)
        print(
            f"  llm_rerank: scored {len(new_results)}/{len(fresh)} new papers; "
            f"cache now has {len(cache)} entries"
        )

    applied = 0
    for p in shortlisted:
        entry = cache.get(p["id"])
        if not entry:
            p["llm_score"] = None
            continue
        p["llm_score"] = float(entry["score"])
        p["stage1_score"] = p["final_score"]
        p["final_score"] = round(blend_w * p["stage1_score"] + (1 - blend_w) * p["llm_score"], 2)
        applied += 1

    scored.sort(key=lambda p: p["final_score"], reverse=True)
    print(f"  llm_rerank: applied LLM scores to {applied} papers")
    return scored, llm_warning
