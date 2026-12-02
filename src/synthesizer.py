"""Whole-edition fast non-thinking Gemini synthesizer (1 call per stream) with clean fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import httpx

from src.models import (
    BUCKET_GLOBAL_LABS,
    BUCKET_INDIA_AI,
    BUCKET_RESEARCH_PAPERS,
    BUCKET_SECURITY_POLICY,
    BUCKET_TOOLS_WORKFLOWS,
    NewsItem,
    STREAM_NEWS_RESEARCH,
    STREAM_TOOLS_WORKFLOWS,
)
from src.security import sanitize_untrusted_text, strip_markdown_formatting

logger = logging.getLogger(__name__)

DEFAULT_PRIMARY_MODEL = "gemini-4-hydrogen"
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite"
DEFAULT_PACING_SECONDS = 15.0
DEFAULT_RETRY_DELAY_SECONDS = 15.0
DEFAULT_TIMEOUT_SECONDS = 45.0
MAX_ITEM_CONTEXT_CHARS = 900
GENERATE_CONTENT_URL_TMPL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

_PR_NOISE_RE = re.compile(
    r"(?:\s+by\s+@[A-Za-z0-9_-]+(?:\s+in\s+https?://\S+)?|"
    r"\bFull Changelog:\s*https?://\S+|"
    r"https?://github\.com/\S+/(?:pull|commit|compare)/\S+)",
    re.I,
)
_BANNED_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF🚀✨🔥🤖⚡]")
_BOILERPLATE_HEADING_RE = re.compile(
    r"^(?:what'?s\s+changed|new\s+contributors|overview|summary|tl;?dr|highlights?|features?|bug\s+fixes)\s*:?\s*$",
    re.I,
)
_HYPE_RE = re.compile(
    r"\b(?:revolutionary|game[- ]changer|game[- ]changing|mind[- ]blowing|shocking|unbelievable)\b",
    re.I,
)


class SynthesisApiError(RuntimeError):
    """Raised internally when a single model attempt fails."""

    def __init__(self, status_code: Optional[int], message: str, *, retry_after: Optional[float] = None) -> None:
        self.status_code = status_code
        self.retry_after = retry_after
        super().__init__(message)


@dataclass
class SynthesisTelemetry:
    model_used: str = "deterministic"
    models_attempted: List[str] = field(default_factory=list)
    mode: str = "deterministic"  # "live" or "fallback" / "deterministic"
    api_calls: int = 0
    synthesized_count: int = 0
    fallback_count: int = 0
    elapsed_s: float = 0.0
    fallback_reason: str = ""
    notices: List[str] = field(default_factory=list)


def _strip_emojis_and_hype(text: str) -> str:
    cleaned = _BANNED_EMOJI_RE.sub("", text or "")
    cleaned = _HYPE_RE.sub("notable", cleaned)
    return " ".join(cleaned.split()).strip()


def clean_source_snippet(text: str, max_chars: int = MAX_ITEM_CONTEXT_CHARS) -> str:
    """Clean raw body/changelog text and trim to <= max_chars on sentence/word boundary."""
    raw = sanitize_untrusted_text(text or "")
    if not raw:
        return ""
    raw = _PR_NOISE_RE.sub(" ", raw)
    lines: List[str] = []
    for ln in raw.splitlines():
        clean_ln = strip_markdown_formatting(ln)
        if not clean_ln or _BOILERPLATE_HEADING_RE.match(clean_ln):
            continue
        lines.append(clean_ln)
    joined = _strip_emojis_and_hype(" ".join(lines))
    if len(joined) <= max_chars:
        return joined
    cut = joined.rfind(". ", 0, max_chars)
    if cut >= int(max_chars * 0.45):
        return joined[: cut + 1].strip()
    cut_ws = joined.rfind(" ", 0, max_chars)
    return (joined[:cut_ws] if cut_ws > 0 else joined[:max_chars]).rstrip(" ,;:-") + "."


def _ensure_complete_sentences(text: str, *, max_chars: int = 380) -> str:
    """Return 1-2 crisp complete sentences without mid-sentence '...' cutoffs."""
    cleaned = _strip_emojis_and_hype(strip_markdown_formatting(_PR_NOISE_RE.sub(" ", text or "")))
    if not cleaned:
        return ""
    if cleaned.endswith("..."):
        cleaned = cleaned[:-3].rstrip(" ,;:-")
        if cleaned and cleaned[-1] not in ".!?":
            last_punc = max(cleaned.rfind(". "), cleaned.rfind("! "), cleaned.rfind("? "))
            if last_punc >= int(len(cleaned) * 0.4):
                cleaned = cleaned[: last_punc + 1]
            else:
                cleaned = f"{cleaned}."

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if sentences:
        picked: List[str] = []
        for s in sentences[:2]:
            candidate = " ".join(picked + [s])
            if len(candidate) <= max_chars or not picked:
                picked.append(s if s[-1] in ".!?" else f"{s}.")
            else:
                break
        return " ".join(picked)

    return cleaned if cleaned[-1] in ".!?" else f"{cleaned}."


def _default_why_for_item(item: NewsItem) -> str:
    """Return a concise, neutral, grounded takeaway when fallback synthesis runs."""
    if item.source.startswith("GitHub Release ("):
        repo = item.source.removeprefix("GitHub Release (").removesuffix(")")
        return f"Teams building with {repo} can review these release changes before upgrading."
    if item.source.startswith("GitHub Merged PR ("):
        repo = item.source.removeprefix("GitHub Merged PR (").removesuffix(")")
        return f"Reflects an upstream codebase update merged into {repo}."
    if item.category == BUCKET_RESEARCH_PAPERS:
        return "Documents new methodology and experimental results available for research evaluation."
    if item.category == BUCKET_SECURITY_POLICY:
        return "Highlights concrete security or governance considerations for teams operating AI systems."
    if item.category == BUCKET_INDIA_AI:
        return "Tracks active product, compute, or startup progress within India's AI ecosystem."
    if item.category == BUCKET_TOOLS_WORKFLOWS:
        return "Provides practical tooling or workflow updates for developers building AI applications."
    return "Marks a verified development across major AI labs and ecosystem platforms."


def deterministic_synthesize_item(item: NewsItem) -> Tuple[str, str, List[str]]:
    """Produce grounded clean what_happened, why_it_matters, and key_points without LLM calls."""
    raw = sanitize_untrusted_text(item.full_content or item.short_overview or item.title)
    raw = _PR_NOISE_RE.sub(" ", raw)

    candidate_lines: List[str] = []
    for ln in raw.splitlines():
        clean_ln = _strip_emojis_and_hype(strip_markdown_formatting(ln))
        if not clean_ln or _BOILERPLATE_HEADING_RE.match(clean_ln):
            continue
        if len(clean_ln) < 12:
            continue
        candidate_lines.append(clean_ln if clean_ln[-1] in ".!?" else f"{clean_ln}.")

    joined = " ".join(candidate_lines) or _strip_emojis_and_hype(strip_markdown_formatting(item.title))
    what_happened = _ensure_complete_sentences(joined, max_chars=360)
    if not what_happened:
        clean_title = _strip_emojis_and_hype(item.title)
        what_happened = clean_title if clean_title.endswith((".", "!", "?")) else f"{clean_title}."

    why_it_matters = _default_why_for_item(item)

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", " ".join(candidate_lines) or what_happened)
        if len(s.strip()) >= 18
    ]
    key_points: List[str] = []
    seen_low: set[str] = set()
    for s in sentences:
        pt = s if s[-1] in ".!?" else f"{s}."
        key = pt.lower()
        if key not in seen_low:
            seen_low.add(key)
            key_points.append(pt)
        if len(key_points) >= 3:
            break

    if len(key_points) < 2:
        src_note = f"Reported via {item.source}."
        if src_note.lower() not in seen_low:
            key_points.append(src_note)

    return what_happened, why_it_matters, key_points[:3]


def _resolve_model_chain(environ: Mapping[str, str]) -> List[str]:
    override = (environ.get("SYNTHESIS_MODEL") or "").strip().removeprefix("models/")
    chain: List[str] = []
    for candidate in (override, DEFAULT_PRIMARY_MODEL, DEFAULT_FALLBACK_MODEL):
        if candidate and candidate not in chain:
            chain.append(candidate)
    return chain


def _thinking_config_candidates(model_id: str) -> List[Optional[Dict[str, Any]]]:
    low = model_id.lower()
    if "3.5-flash-lite" in low:
        return [{"thinkingLevel": "MINIMAL"}, None]
    if "3." in low and "flash" in low:
        return [{"thinkingLevel": "LOW"}, None]
    return [{"thinkingBudget": 0}, {"thinkingLevel": "MINIMAL"}, None]


def _parse_retry_after(header_value: Optional[str]) -> Optional[float]:
    if not header_value:
        return None
    try:
        return max(0.0, min(60.0, float(str(header_value).strip())))
    except ValueError:
        return None


def _build_stream_prompt(stream_key: str, items: List[NewsItem]) -> str:
    stream_label = "News & Research" if stream_key == STREAM_NEWS_RESEARCH else "Tools & Workflows"
    entries: List[str] = []
    for idx, item in enumerate(items):
        body = clean_source_snippet(item.full_content or item.short_overview or item.title, MAX_ITEM_CONTEXT_CHARS)
        entries.append(
            f"[ID: it_{idx}]\n"
            f"Title: {item.title}\n"
            f"Source: {item.source}\n"
            f"Category: {item.category}\n"
            f"Label: {item.verification_label or 'UNSET'}\n"
            f"Text: {body or item.title}"
        )

    joined_items = "\n\n".join(entries)
    return (
        f"You are a strictly neutral, accurate AI briefing editor preparing the '{stream_label}' edition.\n"
        "For EVERY item ID (`it_0` .. `it_{n-1}`), output a JSON object keyed strictly by item ID:\n"
        "{\n"
        '  "it_0": {\n'
        '    "what_happened": "1-2 complete plain-English sentences. Translate technical jargon into clear everyday meaning. Lead with the concrete change, number, or finding. Never use filler like Company X announced today, never cut mid-sentence with ..., and never include @username or GitHub PR URL clutter.",\n'
        '    "why_it_matters": "1 sharp concrete sentence explaining why a human reader or builder should care, grounded strictly in the provided facts.",\n'
        '    "key_points": ["Factual bullet 1", "Factual bullet 2"]\n'
        "  }\n"
        "}\n\n"
        "STRICT RULES:\n"
        "1. STRICTLY GROUNDED: Never invent numbers, benchmarks, dates, or claims absent from Title/Text. If source text is thin, state only verified facts concisely.\n"
        "2. NEUTRAL & NON-BIASED: Never take sides on companies, models, politics, or policy. Attribute claims cleanly (e.g., OpenAI says, Researchers report, Release notes state).\n"
        "3. ZERO SLOP & ZERO EMOJIS: Never use hype words (revolutionary, game-changer, mind-blowing, shocking) or any emojis.\n"
        "4. COMPLETE JSON ONLY matching exact item IDs.\n\n"
        f"ITEMS ({len(items)} total):\n\n{joined_items}"
    )


def _extract_json_map(response_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Extract keyed item_id -> entry dict from Gemini generateContent JSON payload."""
    candidates = response_data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise SynthesisApiError(200, "No candidates in Gemini response")

    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    raw_text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
    if not raw_text:
        raise SynthesisApiError(200, "Empty text payload from Gemini response")

    # Strip accidental markdown code fences if returned
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.I | re.S).strip()

    try:
        parsed = json.loads(raw_text)
    except (ValueError, json.JSONDecodeError) as exc:
        raise SynthesisApiError(200, f"Malformed synthesis JSON: {exc}") from exc

    if isinstance(parsed, dict):
        if isinstance(parsed.get("items"), list):
            parsed = parsed["items"]
        else:
            return {
                str(k): v
                for k, v in parsed.items()
                if isinstance(v, dict)
            }

    if isinstance(parsed, list):
        mapped: Dict[str, Dict[str, Any]] = {}
        for row in parsed:
            if isinstance(row, dict):
                rid = str(row.get("item_id") or row.get("id") or "").strip()
                if rid:
                    mapped[rid] = row
        return mapped

    raise SynthesisApiError(200, "Unexpected JSON top-level type in synthesis response")


async def _call_gemini_json(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    model_id: str,
    prompt: str,
    item_count: int,
    timeout_seconds: float,
    retry_delay_seconds: float,
    telemetry: SynthesisTelemetry,
) -> Dict[str, Dict[str, Any]]:
    url = GENERATE_CONTENT_URL_TMPL.format(model=model_id)
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    max_tokens = min(65536, max(2048, item_count * 260))

    thinking_variants = _thinking_config_candidates(model_id)
    t_idx = 0

    for attempt in range(2):
        thinking_cfg = thinking_variants[min(t_idx, len(thinking_variants) - 1)]
        gen_cfg: Dict[str, Any] = {
            "responseMimeType": "application/json",
            "temperature": 0.15,
            "maxOutputTokens": max_tokens,
        }
        if thinking_cfg is not None:
            gen_cfg["thinkingConfig"] = thinking_cfg

        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }

        try:
            telemetry.api_calls += 1
            resp = await client.post(url, headers=headers, json=body, timeout=timeout_seconds)
        except (httpx.TimeoutException, httpx.HTTPError) as exc:
            if attempt == 0:
                if retry_delay_seconds > 0:
                    await asyncio.sleep(min(10.0, retry_delay_seconds))
                continue
            raise SynthesisApiError(None, f"{model_id} network error: {type(exc).__name__}") from exc

        if resp.status_code == 200:
            return _extract_json_map(resp.json())

        if resp.status_code == 400 and t_idx + 1 < len(thinking_variants):
            t_idx += 1
            continue

        retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
        if resp.status_code in {429, 503, 500, 502, 504} and attempt == 0:
            delay = retry_after if retry_after is not None else retry_delay_seconds
            if delay > 0:
                await asyncio.sleep(delay)
            continue

        raise SynthesisApiError(
            resp.status_code,
            f"{model_id} HTTP {resp.status_code}: {resp.text[:160]}",
            retry_after=retry_after,
        )

    raise SynthesisApiError(None, f"{model_id} exhausted retries")


def _apply_synthesized_payload(
    items: List[NewsItem],
    entry_map: Optional[Dict[str, Dict[str, Any]]],
    telemetry: SynthesisTelemetry,
) -> None:
    for idx, item in enumerate(items):
        raw_entry = (entry_map or {}).get(f"it_{idx}")
        if not isinstance(raw_entry, dict):
            what, why, pts = deterministic_synthesize_item(item)
            item.short_overview = what
            item.why_it_matters = why
            item.key_points = pts
            telemetry.fallback_count += 1
            continue

        det_what, det_why, det_pts = deterministic_synthesize_item(item)
        raw_what = str(raw_entry.get("what_happened") or "").strip()
        raw_why = str(raw_entry.get("why_it_matters") or "").strip()
        raw_pts = raw_entry.get("key_points")

        what = _ensure_complete_sentences(raw_what, max_chars=420) if raw_what else det_what
        why = _ensure_complete_sentences(raw_why, max_chars=240) if raw_why else det_why

        clean_pts: List[str] = []
        if isinstance(raw_pts, list):
            for pt in raw_pts[:3]:
                cleaned_pt = _ensure_complete_sentences(str(pt or ""), max_chars=220)
                if cleaned_pt:
                    clean_pts.append(cleaned_pt)
        if not clean_pts:
            clean_pts = det_pts

        item.short_overview = what or det_what
        item.why_it_matters = why or det_why
        item.key_points = clean_pts
        if raw_what:
            telemetry.synthesized_count += 1
        else:
            telemetry.fallback_count += 1


async def synthesize_stream_briefs(
    items: Sequence[NewsItem],
    *,
    env: Optional[Mapping[str, str]] = None,
    http_client: Optional[httpx.AsyncClient] = None,
    pacing_seconds: float = DEFAULT_PACING_SECONDS,
    retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> SynthesisTelemetry:
    """Synthesize clear, neutral plain-English briefs in 1 call per active stream (max 2 calls)."""
    t0 = time.monotonic()
    environ = env if env is not None else os.environ
    api_key = (environ.get("GEMINI_API_KEY") or environ.get("GOOGLE_API_KEY") or "").strip()
    model_chain = _resolve_model_chain(environ)
    telemetry = SynthesisTelemetry()

    all_items = list(items)
    if not all_items:
        return telemetry

    if not api_key:
        telemetry.mode = "deterministic"
        telemetry.model_used = "deterministic"
        telemetry.fallback_reason = "GEMINI_API_KEY unavailable; used deterministic prose cleaner."
        _apply_synthesized_payload(all_items, None, telemetry)
        telemetry.elapsed_s = round(time.monotonic() - t0, 2)
        return telemetry

    stream_groups: List[Tuple[str, List[NewsItem]]] = [
        (
            sk,
            [it for it in all_items if it.stream == sk],
        )
        for sk in (STREAM_NEWS_RESEARCH, STREAM_TOOLS_WORKFLOWS)
    ]
    active_streams = [(sk, grp) for sk, grp in stream_groups if grp]

    async def _run_with_client(client: httpx.AsyncClient) -> None:
        successful_models: List[str] = []
        any_fallback = False

        for s_idx, (stream_key, grp) in enumerate(active_streams):
            if s_idx > 0 and telemetry.api_calls > 0 and pacing_seconds > 0:
                await asyncio.sleep(pacing_seconds)

            prompt = _build_stream_prompt(stream_key, grp)
            parsed_map: Optional[Dict[str, Dict[str, Any]]] = None
            last_err = ""

            for model_id in model_chain:
                if model_id not in telemetry.models_attempted:
                    telemetry.models_attempted.append(model_id)
                try:
                    parsed_map = await _call_gemini_json(
                        client,
                        api_key=api_key,
                        model_id=model_id,
                        prompt=prompt,
                        item_count=len(grp),
                        timeout_seconds=timeout_seconds,
                        retry_delay_seconds=retry_delay_seconds,
                        telemetry=telemetry,
                    )
                    successful_models.append(model_id)
                    break
                except SynthesisApiError as exc:
                    last_err = str(exc)
                    logger.warning("Synthesis attempt failed (%s): %s", model_id, last_err)
                    continue

            if parsed_map is None:
                any_fallback = True
                telemetry.fallback_reason = last_err or "All synthesis models failed"
                telemetry.notices.append(
                    f"Synthesis deterministic fallback used for {stream_key} ({telemetry.fallback_reason})."
                )
            _apply_synthesized_payload(grp, parsed_map, telemetry)

        if successful_models and not any_fallback:
            telemetry.mode = "live"
            telemetry.model_used = "+".join(dict.fromkeys(successful_models))
        elif successful_models:
            telemetry.mode = "partial_fallback"
            telemetry.model_used = "+".join(dict.fromkeys(successful_models))
        else:
            telemetry.mode = "fallback"
            telemetry.model_used = "deterministic"

    if http_client is not None:
        await _run_with_client(http_client)
    else:
        async with httpx.AsyncClient(timeout=timeout_seconds) as owned_client:
            await _run_with_client(owned_client)

    telemetry.elapsed_s = round(time.monotonic() - t0, 2)
    return telemetry
