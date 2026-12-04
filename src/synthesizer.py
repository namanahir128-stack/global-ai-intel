"""Whole-edition fast non-thinking Gemini synthesizer with chunking and sticky failover."""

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
from src.security import (
    preserve_complete_sentences,
    sanitize_untrusted_text,
    split_sentences_safe,
    strip_markdown_formatting,
)

logger = logging.getLogger(__name__)

DEFAULT_PRIMARY_MODEL = "gemini-4-hydrogen"
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite"
DEFAULT_PACING_SECONDS = 4.0
DEFAULT_RETRY_DELAY_SECONDS = 4.0
MAX_PRIMARY_RETRY_SECONDS = 5.0
DEFAULT_TIMEOUT_SECONDS = 45.0
DEFAULT_BATCH_SIZE = 15
MIN_MAX_OUTPUT_TOKENS = 8192
MAX_CONTEXT_CHARS = 3500
MAX_ITEM_CONTEXT_CHARS = MAX_CONTEXT_CHARS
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
    internal_notices: List[str] = field(default_factory=list)


_ORG_SLUG_MAP: Dict[str, str] = {
    "anthropics": "Anthropic",
    "openai": "OpenAI",
    "google-gemini": "Google",
    "google": "Google",
    "huggingface": "Hugging Face",
    "pydantic": "Pydantic",
    "mistralai": "Mistral AI",
    "vllm-project": "vLLM",
    "ggml-org": "llama.cpp",
    "langchain-ai": "LangChain",
    "run-llama": "LlamaIndex",
    "modelcontextprotocol": "MCP",
    "all-hands-ai": "OpenHands",
    "crewaiinc": "CrewAI",
    "anomalyco": "OpenCode",
    "browser-use": "Browser Use",
}


def resolve_org_display_name(item: NewsItem) -> str:
    """Resolve clean company/org name from GitHub org slugs like 'anthropics/' -> 'Anthropic'."""
    for candidate in (item.title or "", item.source or "", item.url or ""):
        m = re.search(r"(?:^|github\.com/|\()([a-z0-9_.-]+)/[a-z0-9_.-]+", candidate, re.I)
        if m:
            slug = m.group(1).lower()
            if slug in _ORG_SLUG_MAP:
                return _ORG_SLUG_MAP[slug]
    return ""


def normalize_org_name_typos(text: str) -> str:
    """Fix pluralized/raw GitHub org slug typos like 'Anthropics released' -> 'Anthropic released'."""
    if not text:
        return ""
    fixed = re.sub(r"\bAnthropics'(?=\s|$)", "Anthropic's", text)
    fixed = re.sub(r"\bAnthropics\b", "Anthropic", fixed)
    fixed = re.sub(r"\banthropics/[A-Za-z0-9_.-]+", lambda m: f"Anthropic ({m.group(0).split('/', 1)[1]})", fixed)
    return fixed


def _strip_emojis_and_hype(text: str) -> str:
    cleaned = _BANNED_EMOJI_RE.sub("", text or "")
    cleaned = _HYPE_RE.sub("notable", cleaned)
    return " ".join(cleaned.split()).strip()


_QUANT_CURRENCY_RE = re.compile(r"(?:\$\s*\d|₹\s*\d|\b\d+(?:\.\d+)?\s*(?:billion|million|trillion|bn|mn|usd|inr)\b)", re.I)
_QUANT_PCT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|percent)\b", re.I)
_QUANT_MULT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*x\b|\b(?:faster|speedup|throughput|latency|tok/s|tokens/sec)\b", re.I)
_QUANT_BENCH_RE = re.compile(
    r"\b(?:score[sd]?|benchmark|sota|accuracy|f1|mmlu|swe-bench|humaneval|gpqa|outperforms?|beats?)\b|\bv?\d+\.\d+(?:\.\d+)?\b",
    re.I,
)
_RELEASE_BULLET_RE = re.compile(r"^(?:[-*]|\d+\.)\s+|\b(?:what'?s\s+new|highlights?|key\s+results?|release\s+notes?)\b", re.I)


def _trim_segment_to_budget(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text
    if budget <= 12:
        return text[:budget].strip()
    cut = text.rfind(". ", 0, budget)
    if cut >= int(budget * 0.45):
        return text[: cut + 1].strip()
    cut_ws = text.rfind(" ", 0, budget)
    return (text[:cut_ws] if cut_ws > 0 else text[:budget]).rstrip(" ,;:-") + "."


def _score_fact_density(seg: str) -> int:
    score = 0
    if _QUANT_CURRENCY_RE.search(seg):
        score += 6
    if _QUANT_PCT_RE.search(seg):
        score += 5
    if _QUANT_MULT_RE.search(seg):
        score += 4
    if _QUANT_BENCH_RE.search(seg):
        score += 3
    if _RELEASE_BULLET_RE.search(seg):
        score += 2
    if re.search(r"\d", seg):
        score += 1
    return score


def pack_rich_context(text: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Keep opening prose plus highest fact/number-dense later paragraphs within max_chars."""
    raw = sanitize_untrusted_text(text or "")
    if not raw or max_chars <= 0:
        return ""
    raw = _PR_NOISE_RE.sub(" ", raw)

    # Extract clean segments preserving paragraph boundaries and splitting giant blocks into sentences
    segments: List[str] = []
    for para in re.split(r"\n+", raw):
        clean_para = strip_markdown_formatting(para)
        if not clean_para or _BOILERPLATE_HEADING_RE.match(clean_para):
            continue
        clean_para = _strip_emojis_and_hype(clean_para)
        if not clean_para:
            continue
        if len(clean_para) <= 460:
            segments.append(clean_para)
        else:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[\"'(]?[A-Z0-9])", clean_para) if s.strip()]
            if len(sents) > 1:
                segments.extend(sents)
            else:
                segments.append(clean_para)

    if not segments:
        return ""

    full_joined = " ".join(segments)
    if len(full_joined) <= max_chars:
        return full_joined

    # 1. Lock opening lead segments up to ~40% of budget (always include at least segment 0)
    lead_budget = max(240, int(max_chars * 0.42))
    chosen_indices: List[int] = []
    used_chars = 0
    for idx, seg in enumerate(segments):
        sep = 1 if chosen_indices else 0
        if idx == 0 or (used_chars + sep + len(seg) <= lead_budget and len(chosen_indices) < 3):
            if idx == 0 and len(seg) > max_chars:
                return _trim_segment_to_budget(seg, max_chars)
            chosen_indices.append(idx)
            used_chars += sep + len(seg)
        else:
            break

    # 2. Rank remaining segments by quantitative/benchmark/release signal and greedily fill budget
    chosen_set = set(chosen_indices)
    scored_rest: List[Tuple[int, int, int]] = []
    for idx in range(len(segments)):
        if idx in chosen_set:
            continue
        scored_rest.append((_score_fact_density(segments[idx]), -idx, idx))
    scored_rest.sort(reverse=True)

    for score_val, _, idx in scored_rest:
        seg = segments[idx]
        if used_chars + 1 + len(seg) <= max_chars:
            chosen_indices.append(idx)
            chosen_set.add(idx)
            used_chars += 1 + len(seg)
        elif score_val >= 4 and max_chars - used_chars >= 120:
            trimmed = _trim_segment_to_budget(seg, max_chars - used_chars - 1)
            if trimmed:
                segments[idx] = trimmed
                chosen_indices.append(idx)
                chosen_set.add(idx)
                used_chars += 1 + len(trimmed)
                break

    chosen_indices.sort()
    packed = " ".join(segments[i] for i in chosen_indices).strip()
    if len(packed) <= max_chars:
        return packed
    return _trim_segment_to_budget(packed, max_chars)


def clean_source_snippet(text: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Clean raw body/changelog text and pack opening + quantitative paragraphs within max_chars."""
    return pack_rich_context(text, max_chars=max_chars)


def _ensure_complete_sentences(text: str, *, max_chars: int = 420) -> str:
    """Return 1-2 crisp complete sentences without mid-sentence '...' or abbreviation splits."""
    cleaned = _strip_emojis_and_hype(
        normalize_org_name_typos(strip_markdown_formatting(_PR_NOISE_RE.sub(" ", text or "")))
    )
    if not cleaned:
        return ""
    return preserve_complete_sentences(
        cleaned, max_chars=max_chars, max_sentences=2, ensure_terminal_punct=True
    )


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
        for s in split_sentences_safe(" ".join(candidate_lines) or what_happened)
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
        body = pack_rich_context(item.full_content or item.short_overview or item.title, MAX_CONTEXT_CHARS)
        org_name = resolve_org_display_name(item)
        org_line = f"Organization: {org_name}\n" if org_name else ""
        entries.append(
            f"[ID: it_{idx}]\n"
            f"Title: {item.title}\n"
            f"Source: {item.source}\n"
            f"{org_line}"
            f"Category: {item.category}\n"
            f"Label: {item.verification_label or 'UNSET'}\n"
            f"Text: {body or item.title}"
        )

    joined_items = "\n\n".join(entries)
    return (
        f"You are a neutral, sharp human AI briefing editor preparing the '{stream_label}' edition.\n"
        "For EVERY item ID (`it_0` .. `it_{n-1}`), output a JSON object keyed strictly by item ID:\n"
        "{\n"
        '  "it_0": {\n'
        '    "what_happened": "1-2 crisp, complete sentences in plain everyday English that a smart non-coder grasps in 10 seconds, leading with concrete numbers, percentages, dollar figures, speedups, or benchmark gaps whenever present in Text.",\n'
        '    "why_it_matters": "1 clear, slightly conversational complete sentence explaining why readers or builders should care, strictly grounded in the facts.",\n'
        '    "key_points": ["Concrete fact or figure 1.", "Concrete fact or figure 2.", "Concrete fact 3 (optional)."]\n'
        "  }\n"
        "}\n\n"
        "STRICT EDITORIAL RULES:\n"
        "1. LEAD WITH HARD NUMBERS & REAL FACTS: Whenever the provided Text contains funding figures ($), percentages (%), speedups (3.5x), latency, parameter counts (35B, 3.8B, 1M), dataset sizes, or benchmark scores (e.g. 84.25), ALWAYS keep those concrete figures up front.\n"
        "2. PLAIN EVERYDAY ENGLISH & JARGON TRANSLATION: Never copy dense ML/math internals (like Gated DeltaNet, Per-Layer N-gram Embedding, image-aligned camera-ray tokens, Gumbel-max sampling, PRF keys) or raw code identifiers/signatures (like for_run, BubblewrappedWorkspace). Translate every dense term immediately into simple real-world meaning (e.g., 'a memory-efficient design', 'a fast word-lookup table', 'visual camera-angle cues', 'a hidden watermark keeping quality intact'). Keep only widely known product/model names and concrete numbers.\n"
        "3. CLEAN COMPANY & ORG NAMES: Never pluralize or garble GitHub org slugs (always write 'Anthropic' NEVER 'Anthropics', 'OpenAI', 'Google', 'Hugging Face', 'Pydantic').\n"
        "4. SLIGHTLY CONVERSATIONAL & HUMAN (NEVER SLOPPY): Write with a crisp, natural human cadence—never robotic PR phrasing like 'Company X announced today...'. Never distort facts and never add jokes, fluff, clickbait, emojis, mid-sentence '...' cutoffs, @usernames, PR URLs, or hype words (revolutionary, game-changer, mind-blowing, shocking, huge).\n"
        "5. ZERO BIAS & 100% GROUNDING: Stay strictly neutral and attribute claims cleanly from the provided text only ('Mistral says...', 'Researchers report...', 'The release notes state...'). Never invent facts.\n"
        "6. COMPLETE JSON ONLY matching every exact item ID.\n\n"
        f"ITEMS ({len(items)} total):\n\n{joined_items}"
    )


_ITEM_KEY_RE = re.compile(r"^(?:\[\s*ID\s*:\s*)?(?:it|id|item)?[-_\s]*(\d+)\s*\]?$", re.I)


def _normalize_item_key(raw_key: Any) -> str:
    txt = str(raw_key or "").strip()
    m = _ITEM_KEY_RE.match(txt)
    return f"it_{int(m.group(1))}" if m else txt


def _extract_json_map(response_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Extract keyed it_<idx> -> entry dict from Gemini generateContent JSON payload."""
    candidates = response_data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise SynthesisApiError(200, "No candidates in Gemini response")

    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    raw_text = "".join(
        str(p.get("text") or "")
        for p in parts
        if isinstance(p, dict) and not p.get("thought")
    ).strip()
    if not raw_text:
        raise SynthesisApiError(200, "Empty text payload from Gemini response")

    # Strip accidental markdown code fences if returned
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.I | re.S).strip()

    try:
        parsed: Any = json.loads(raw_text)
    except (ValueError, json.JSONDecodeError) as exc:
        raise SynthesisApiError(200, f"Malformed synthesis JSON: {exc}") from exc

    # Unwrap common wrapper containers (e.g., {"items": {"it_0": ...}} or {"Tools & Workflows": ...})
    for _ in range(2):
        if not isinstance(parsed, dict):
            break
        has_direct_item = any(
            _ITEM_KEY_RE.match(str(k or "").strip()) and isinstance(v, dict)
            for k, v in parsed.items()
        )
        if has_direct_item:
            break
        unwrapped = None
        for wrap_key in ("items", "briefs", "results", "entries", "data"):
            if isinstance(parsed.get(wrap_key), (dict, list)):
                unwrapped = parsed[wrap_key]
                break
        if unwrapped is None and len(parsed) == 1:
            only_val = next(iter(parsed.values()))
            if isinstance(only_val, (dict, list)):
                unwrapped = only_val
        if unwrapped is None:
            break
        parsed = unwrapped

    mapped: Dict[str, Dict[str, Any]] = {}
    if isinstance(parsed, dict):
        for k, v in parsed.items():
            if isinstance(v, dict):
                norm_k = _normalize_item_key(k)
                if norm_k.startswith("it_"):
                    mapped[norm_k] = v
    elif isinstance(parsed, list):
        for idx, row in enumerate(parsed):
            if isinstance(row, dict):
                raw_id = row.get("item_id") or row.get("id") or f"it_{idx}"
                norm_k = _normalize_item_key(raw_id)
                if norm_k.startswith("it_"):
                    mapped[norm_k] = row
    else:
        raise SynthesisApiError(200, "Unexpected JSON top-level type in synthesis response")

    if not mapped:
        raise SynthesisApiError(200, "Synthesis JSON contained zero matching item entries")
    return mapped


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
    has_fallback_model: bool = False,
) -> Dict[str, Dict[str, Any]]:
    url = GENERATE_CONTENT_URL_TMPL.format(model=model_id)
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    max_tokens = min(65536, max(MIN_MAX_OUTPUT_TOKENS, item_count * 350))

    thinking_variants = _thinking_config_candidates(model_id)
    t_idx = 0
    max_attempts = 2 if has_fallback_model else 3

    for attempt in range(max_attempts):
        is_retry_available = (attempt + 1) < max_attempts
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
            if is_retry_available:
                delay = (
                    min(MAX_PRIMARY_RETRY_SECONDS, max(0.0, retry_delay_seconds))
                    if has_fallback_model
                    else min(12.0, max(0.0, retry_delay_seconds * (attempt + 1)))
                )
                if delay > 0:
                    await asyncio.sleep(delay)
                continue
            raise SynthesisApiError(None, f"{model_id} network error: {type(exc).__name__}") from exc

        if resp.status_code == 200:
            try:
                return _extract_json_map(resp.json())
            except SynthesisApiError as exc:
                if is_retry_available:
                    logger.warning("Synthesis response retry (%s): %s", model_id, exc)
                    if retry_delay_seconds > 0:
                        await asyncio.sleep(min(2.0, retry_delay_seconds))
                    continue
                raise

        if resp.status_code == 400 and t_idx + 1 < len(thinking_variants):
            t_idx += 1
            continue

        retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
        if resp.status_code in {429, 503, 500, 502, 504} and is_retry_available:
            if has_fallback_model:
                base_delay = retry_after if retry_after is not None else retry_delay_seconds
                delay = min(MAX_PRIMARY_RETRY_SECONDS, max(0.0, base_delay))
            else:
                backoff_mult = retry_delay_seconds * (2.5 if attempt >= 1 else 1.0)
                base_delay = retry_after if retry_after is not None else backoff_mult
                delay = max(0.0, min(60.0, base_delay))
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
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> SynthesisTelemetry:
    """Synthesize clear, neutral plain-English briefs in <=30-item chunks with sticky failover."""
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

    safe_batch = max(1, int(batch_size))
    chunks: List[Tuple[str, List[NewsItem]]] = []
    for sk in (STREAM_NEWS_RESEARCH, STREAM_TOOLS_WORKFLOWS):
        grp = [it for it in all_items if it.stream == sk]
        for start in range(0, len(grp), safe_batch):
            chunks.append((sk, grp[start : start + safe_batch]))

    async def _run_with_client(client: httpx.AsyncClient) -> None:
        successful_models: List[str] = []
        unavailable_models: set[str] = set()
        any_fallback = False

        for c_idx, (stream_key, chunk) in enumerate(chunks):
            if c_idx > 0 and telemetry.api_calls > 0 and pacing_seconds > 0:
                await asyncio.sleep(pacing_seconds)

            prompt = _build_stream_prompt(stream_key, chunk)
            parsed_map: Optional[Dict[str, Dict[str, Any]]] = None
            last_err = ""

            for m_idx, model_id in enumerate(model_chain):
                if model_id in unavailable_models:
                    continue
                if model_id not in telemetry.models_attempted:
                    telemetry.models_attempted.append(model_id)
                has_fallback_model = any(
                    cand not in unavailable_models for cand in model_chain[m_idx + 1 :]
                )
                try:
                    parsed_map = await _call_gemini_json(
                        client,
                        api_key=api_key,
                        model_id=model_id,
                        prompt=prompt,
                        item_count=len(chunk),
                        timeout_seconds=timeout_seconds,
                        retry_delay_seconds=retry_delay_seconds,
                        telemetry=telemetry,
                        has_fallback_model=has_fallback_model,
                    )
                    successful_models.append(model_id)
                    break
                except SynthesisApiError as exc:
                    last_err = str(exc)
                    logger.warning("Synthesis attempt failed (%s): %s", model_id, last_err)
                    if has_fallback_model and exc.status_code in {404, 429, 503}:
                        unavailable_models.add(model_id)
                        telemetry.internal_notices.append(
                            f"Sticky failover: skipped {model_id} for remaining chunks after HTTP {exc.status_code}."
                        )
                    continue

            if parsed_map is None:
                any_fallback = True
                telemetry.fallback_reason = last_err or "All synthesis models failed"
                telemetry.internal_notices.append(
                    f"Synthesis deterministic fallback used for {stream_key} ({telemetry.fallback_reason})."
                )
            _apply_synthesized_payload(chunk, parsed_map, telemetry)

        if successful_models and not any_fallback:
            telemetry.mode = "live"
            telemetry.model_used = "+".join(dict.fromkeys(successful_models))
        elif successful_models:
            telemetry.mode = "partial_fallback"
            telemetry.model_used = "+".join(dict.fromkeys(successful_models))
        else:
            telemetry.mode = "fallback"
            telemetry.model_used = "deterministic"
            telemetry.notices.append(
                "Note: Automated briefing summarization was temporarily unavailable; cards below use clean verbatim excerpts from primary sources."
            )

    if http_client is not None:
        await _run_with_client(http_client)
    else:
        async with httpx.AsyncClient(timeout=timeout_seconds) as owned_client:
            await _run_with_client(owned_client)

    telemetry.elapsed_s = round(time.monotonic() - t0, 2)
    return telemetry
