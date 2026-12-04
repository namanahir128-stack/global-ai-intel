"""Google Decisions API (gemini-decision-1) 4-Gate semantic filter, cluster-merge, and truth labels."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

import httpx

from src.dedup import get_shingles, jaccard_similarity, normalize_title
from src.fetcher import (
    has_india_ai_content,
    is_corporate_pr_fluff,
    is_non_ai_security_story,
)
from src.models import (
    BUCKET_GLOBAL_LABS,
    BUCKET_INDIA_AI,
    BUCKET_RESEARCH_PAPERS,
    BUCKET_SECURITY_POLICY,
    BUCKET_TOOLS_WORKFLOWS,
    LABEL_CORROBORATED,
    LABEL_EARLY_REPORT,
    LABEL_OFFICIAL_PRIMARY,
    LABEL_RESEARCH_PREPRINT,
    LABEL_RUMOR_SPECULATION,
    NewsItem,
    attach_corroborating_source,
    extract_domain,
)
from src.synthesizer import pack_rich_context

DECISIONS_API_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
DECISIONS_MODEL = "gemini-decision-1"
MAX_QUESTIONS_PER_BATCH = 250
MIN_QUESTIONS_PER_BATCH = 2
DEFAULT_PACING_SECONDS = 15.0
DEFAULT_429_DELAYS = (20.0, 45.0, 65.0)

VALID_BUCKETS = (
    BUCKET_GLOBAL_LABS,
    BUCKET_INDIA_AI,
    BUCKET_TOOLS_WORKFLOWS,
    BUCKET_RESEARCH_PAPERS,
    BUCKET_SECURITY_POLICY,
)

LISTICLE_NOISE_RE = re.compile(
    r"(?:\b\d+\s+(?:startups|tools|prompts|apps)\s+to\s+watch\b"
    r"|\btop\s+\d+\s+(?:startups|ai\s+tools|prompts)\b"
    r"|\bwe(?:'re|\s+are)\s+hiring\b|\bjob\s+opening\b)",
    re.I,
)

TECHNICAL_LEAK_RE = re.compile(
    r"\b(?:(?:credential|credentials|data|memory|prompt|api\s*key|secret|secrets|token|tokens|key|keys)\s+leaks?|"
    r"leak(?:s|ed|ing)?\s+(?:of\s+)?(?:credential|credentials|data|memory|prompt|api\s*key|secrets?|tokens?|keys?))\b",
    re.I,
)

STRONG_RUMOR_CUE_RE = re.compile(
    r"\b(?:rumor|rumors|rumored|rumour|rumours|rumoured|"
    r"unnamed\s+sources?|anonymous\s+sources?|people\s+familiar\s+with|"
    r"speculation|leaked\s+memo|leaked\s+weights|leaked\s+benchmark|unconfirmed\s+report)\b",
    re.I,
)

HEDGE_CUE_RE = re.compile(r"\b(?:reportedly|allegedly)\b", re.I)

CONFIRMATION_CUE_RE = re.compile(
    r"\b(?:disclosed|disclosing|confirmed|confirming|announced|announcing|"
    r"published|acknowledged|advisory|incident\s+report|threat\s+report|"
    r"verified|researchers\s+(?:found|uncovered|report|published)|security\s+firm)\b",
    re.I,
)

ESTABLISHED_REPORTING_SOURCES = {
    "The Hacker News",
    "BleepingComputer",
    "CyberScoop",
    "Krebs on Security",
    "Dark Reading",
    "Schneier on Security",
    "Reuters",
    "TechCrunch AI",
    "The Verge AI",
    "Wired AI",
    "Ars Technica AI",
    "MIT Technology Review AI",
}

RUMOR_CUE_RE = STRONG_RUMOR_CUE_RE

AGGREGATOR_HOSTS = {
    "news.google.com",
    "www.techmeme.com",
    "techmeme.com",
    "news.ycombinator.com",
    "tldr.tech",
    "alphasignal.ai",
    "lobste.rs",
    "www.reddit.com",
}

OFFICIAL_PRIMARY_SOURCES = {
    "OpenAI News",
    "Google DeepMind Blog",
    "Google AI Blog",
    "Google Research Blog",
    "Anthropic News",
    "Claude Blog",
    "Mistral AI News",
    "Ollama Blog",
    "Hugging Face Blog",
    "NVIDIA Blog",
    "NVIDIA Newsroom",
    "Meta Engineering ML",
    "OpenRouter Models",
}

RESEARCH_PREPRINT_SOURCES = {
    "Hugging Face Daily Papers",
    "Ahead of AI (Sebastian Raschka)",
    "Lil'Log (Lilian Weng)",
    "BAIR Blog",
    "Microsoft Research",
    "One Useful Thing (Ethan Mollick)",
}

TITLE_STOPWORDS = {
    "the", "a", "an", "to", "for", "of", "in", "on", "with", "and", "or", "is",
    "are", "was", "were", "by", "from", "as", "at", "new", "ai", "how", "why",
    "into", "its", "their", "this", "that", "via", "over", "under", "about",
    "more", "what", "will", "can", "model", "models", "release", "announces",
}


class DecisionApiError(RuntimeError):
    """Raised when Gemini Decisions API returns an error or invalid payload."""

    def __init__(self, status_code: Optional[int], message: str) -> None:
        self.status_code = status_code
        super().__init__(message)


@dataclass
class GateTelemetry:
    mode: str = "live"  # "live" or "deterministic_fallback"
    fallback_active: bool = False
    fallback_reason: str = ""
    api_calls: int = 0
    input_count: int = 0
    gate1_bypassed_tier1: int = 0
    gate1_dropped: int = 0
    gate2_dropped: int = 0
    gate3_rerouted: int = 0
    gate4_checked: int = 0
    gate4_dropped: int = 0
    gate4_merged: int = 0
    gate4_history_dropped: int = 0
    output_count: int = 0
    label_counts: Dict[str, int] = field(default_factory=dict)
    notices: List[str] = field(default_factory=list)


def is_gate1_auto_bypass(item: NewsItem) -> bool:
    """Hard guardrail: Tier-1 official lab/IndiaAI news bypasses Gate 1 (never corporate PR fluff)."""
    if is_corporate_pr_fluff(item.title, item.url, item.full_content):
        return False
    return item.tier == 1 and item.category in {BUCKET_GLOBAL_LABS, BUCKET_INDIA_AI}


def _is_official_primary_source(item: NewsItem) -> bool:
    if item.source in OFFICIAL_PRIMARY_SOURCES:
        return True
    if item.source.startswith(("GitHub Release (", "GitHub Merged PR (")):
        return True
    combined_meta = f"{item.source} {item.title} {item.url} {item.metadata.get('publisher_domain', '')}".lower()
    if item.category == BUCKET_INDIA_AI and (
        "pib.gov.in" in combined_meta
        or "indiaai.gov.in" in combined_meta
        or "meity.gov.in" in combined_meta
    ):
        return True
    if item.category == BUCKET_SECURITY_POLICY and any(
        dom in item.url.lower() for dom in ("nist.gov", "cisa.gov", "whitehouse.gov", "ai.gov")
    ):
        return True
    return False


RESEARCH_BLOG_HOSTS = {
    "arxiv.org",
    "bair.berkeley.edu",
    "lilianweng.github.io",
    "magazine.sebastianraschka.com",
    "oneusefulthing.org",
}


def _is_research_source(item: NewsItem) -> bool:
    if item.source in RESEARCH_PREPRINT_SOURCES or item.source.startswith("arXiv "):
        return True
    if item.category == BUCKET_RESEARCH_PAPERS:
        return True
    if item.source.startswith("YouTube (") and item.category != BUCKET_TOOLS_WORKFLOWS:
        return True
    for raw_url in (item.url, item.primary_research_url):
        if not raw_url:
            continue
        low = raw_url.lower()
        host = extract_domain(low)
        if host in RESEARCH_BLOG_HOSTS:
            return True
        if host == "huggingface.co" and "/papers" in low:
            return True
        if host.endswith("microsoft.com") and "/en-us/research" in low:
            return True
    return False


def _has_corroborating_domains(item: NewsItem) -> bool:
    if not item.corroborating_sources:
        return False
    winner_dom = str(item.metadata.get("publisher_domain") or "").strip().lower() or extract_domain(item.url)
    domains = {winner_dom} if winner_dom else set()
    for cs in item.corroborating_sources:
        sec_dom = (
            str(cs.get("publisher_domain") or "").strip().lower()
            or extract_domain(cs.get("url"))
        )
        if sec_dom:
            domains.add(sec_dom)
    return len(domains) >= 2


def assign_verification_label(item: NewsItem) -> str:
    """Assign deterministic truth label: Official > Research > Corroborated > Rumor > Early Report."""
    if _is_official_primary_source(item):
        label = LABEL_OFFICIAL_PRIMARY
    elif _is_research_source(item):
        label = LABEL_RESEARCH_PREPRINT
    elif _has_corroborating_domains(item):
        label = LABEL_CORROBORATED
    else:
        lead_window = f"{item.title} {(item.short_overview or item.full_content or '')[:220]}"
        sanitized_for_rumor = TECHNICAL_LEAK_RE.sub(" ", lead_window)
        if STRONG_RUMOR_CUE_RE.search(sanitized_for_rumor):
            label = LABEL_RUMOR_SPECULATION
        elif HEDGE_CUE_RE.search(sanitized_for_rumor):
            body_window = f"{item.title} {item.short_overview or ''} {(item.full_content or '')[:1000]}"
            clean_src = (item.source or "").strip()
            is_established_security = (
                clean_src in ESTABLISHED_REPORTING_SOURCES
                or item.category == BUCKET_SECURITY_POLICY
            )
            if CONFIRMATION_CUE_RE.search(body_window) or is_established_security:
                label = LABEL_EARLY_REPORT
            else:
                label = LABEL_RUMOR_SPECULATION
        else:
            label = LABEL_EARLY_REPORT

    item.verification_label = label
    return label


def assign_verification_labels(items: Iterable[NewsItem]) -> Dict[str, int]:
    """Compute and count deterministic editorial truth labels across all admitted items."""
    counts: Dict[str, int] = {}
    for item in items:
        lbl = assign_verification_label(item)
        counts[lbl] = counts.get(lbl, 0) + 1
    return counts


def compute_gate4_similarity(title_a: str, title_b: str) -> float:
    """Compute title similarity combining 2-word shingles and filtered entity tokens."""
    shingles_a = get_shingles(title_a, k=2)
    shingles_b = get_shingles(title_b, k=2)
    bigram_sim = jaccard_similarity(shingles_a, shingles_b)

    toks_a = {t for t in normalize_title(title_a).split() if len(t) > 1 and t not in TITLE_STOPWORDS}
    toks_b = {t for t in normalize_title(title_b).split() if len(t) > 1 and t not in TITLE_STOPWORDS}
    shared = toks_a & toks_b
    unigram_sim = 0.0
    if len(shared) >= 2 and toks_a and toks_b:
        unigram_sim = len(shared) / len(toks_a | toks_b)

    return max(bigram_sim, unigram_sim)


def format_item_context(item: NewsItem, max_excerpt_chars: int = 1400) -> str:
    """Build non-headline-only context with Title, Source, Published Date, and fact-dense Excerpt."""
    source_text = (item.full_content or item.short_overview or "").strip()
    excerpt = pack_rich_context(source_text, max_chars=max_excerpt_chars) if source_text else ""
    pub_iso = item.published_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return (
        f"Title: {item.title}\n"
        f"Source: {item.source}\n"
        f"Published: {pub_iso}\n"
        f"CurrentBucket: {item.category}\n"
        f"Excerpt: {excerpt or item.title}"
    )


def _has_substantive_snippet(item: NewsItem) -> bool:
    body = " ".join((item.full_content or "").split()).strip()
    title = " ".join((item.title or "").split()).strip()
    if not body or body.lower() == title.lower():
        return False
    return len(body) >= 40


def _authority_sort_key(item: NewsItem) -> Tuple[int, int, int, int, float]:
    """Order candidates: Tier 1 > Tier 2/3, primary host > aggregator, rich content, earliest publish."""
    host = urlparse(item.url).netloc.lower()
    is_agg = 1 if host in AGGREGATOR_HOSTS else 0
    return (
        item.tier,
        is_agg,
        0 if item.primary_research_url else 1,
        -len(item.full_content),
        item.published_at.timestamp(),
    )


def _parse_noul_answer(raw_answer: Any, threshold: float = 0.50) -> bool:
    """Parse Gemini Decisions `noul` response across live and documented JSON formats."""
    if isinstance(raw_answer, bool):
        return raw_answer
    if isinstance(raw_answer, (int, float)):
        return float(raw_answer) >= threshold
    if isinstance(raw_answer, str):
        norm = raw_answer.strip().lower()
        if norm in {"yes", "true", "y", "1"}:
            return True
        if norm in {"no", "false", "n", "0"}:
            return False
        raise DecisionApiError(None, f"Unrecognized noul string answer: {raw_answer!r}")

    if isinstance(raw_answer, dict):
        for prob_key in ("noul", "probability", "value", "score", "yes_probability", "yes", "true"):
            val = raw_answer.get(prob_key)
            if isinstance(val, (int, float)):
                return float(val) >= threshold
            if isinstance(val, bool):
                return val

        probs = raw_answer.get("probabilities")
        if isinstance(probs, dict):
            for k in ("yes", "YES", "true", "TRUE"):
                if isinstance(probs.get(k), (int, float)):
                    return float(probs[k]) >= threshold

        for ans_key in ("answer", "decision", "label", "choice", "result"):
            if ans_key in raw_answer:
                return _parse_noul_answer(raw_answer[ans_key], threshold=threshold)

    raise DecisionApiError(None, f"Malformed noul answer payload: {raw_answer!r}")


def _parse_choice_answer(raw_answer: Any, valid_options: Sequence[str]) -> str:
    """Parse Gemini Decisions `choice` response against exact allowed category options."""
    valid_set = set(valid_options)
    if isinstance(raw_answer, str):
        candidate = raw_answer.strip()
        if candidate in valid_set:
            return candidate
        raise DecisionApiError(None, f"Invalid choice string {candidate!r}")

    if isinstance(raw_answer, dict):
        for key in ("answer", "choice", "decision", "label", "selected"):
            val = raw_answer.get(key)
            if isinstance(val, str) and val.strip() in valid_set:
                return val.strip()

        probs = raw_answer.get("probabilities") or raw_answer.get("scores")
        if isinstance(probs, dict):
            scored = [
                (str(opt), float(score))
                for opt, score in probs.items()
                if str(opt) in valid_set and isinstance(score, (int, float))
            ]
            if scored:
                scored.sort(key=lambda pair: pair[1], reverse=True)
                return scored[0][0]

        direct_scores = [
            (str(opt), float(score))
            for opt, score in raw_answer.items()
            if str(opt) in valid_set and isinstance(score, (int, float))
        ]
        if direct_scores:
            direct_scores.sort(key=lambda pair: pair[1], reverse=True)
            return direct_scores[0][0]

    raise DecisionApiError(None, f"Malformed choice answer payload: {raw_answer!r}")


def _parse_retry_after(header_value: Optional[str]) -> Optional[float]:
    """Parse numeric Retry-After seconds cleanly with safety clamp."""
    if not header_value:
        return None
    raw = str(header_value).strip()
    try:
        secs = float(raw)
        return max(0.0, min(90.0, secs))
    except ValueError:
        return None


class GeminiDecisionClient:
    """Async REST client for Google Gemini Decisions API enforcing 2..1000 batching."""

    def __init__(
        self,
        api_key: Optional[str],
        *,
        endpoint_url: str = DECISIONS_API_URL,
        model: str = DECISIONS_MODEL,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        pacing_seconds: float = DEFAULT_PACING_SECONDS,
        retry_delays_429: Sequence[float] = DEFAULT_429_DELAYS,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.endpoint_url = endpoint_url
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.pacing_seconds = pacing_seconds
        self.retry_delays_429 = tuple(retry_delays_429)
        self._external_client = http_client
        self._calls_made = 0

    async def evaluate_batch(
        self,
        shared_input: str,
        questions_list: List[Dict[str, Any]],
        *,
        calibration_probe_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Submit 2..250 questions in one payload; pads len==1 with a discarded probe."""
        if not self.api_key:
            raise DecisionApiError(None, "GEMINI_API_KEY is not set")
        if not questions_list:
            return {}

        questions_map: Dict[str, Dict[str, Any]] = {}
        payload_input = shared_input.strip()
        probe_id: Optional[str] = None

        if len(questions_list) == 1:
            probe_id = "__calibration_probe__"
            probe_block = calibration_probe_text or (
                "[ITEM __calibration_probe__]\nTitle: Apache Software Foundation Release Note\n"
                "Source: ASF\nPublished: 2026-12-01 00:00 UTC\nExcerpt: Official software release."
            )
            payload_input = f"{payload_input}\n\n{probe_block}"
            questions_map[probe_id] = {
                "type": "noul",
                "instructions": "Is [ITEM __calibration_probe__] a genuine technical software release?",
                "criteria": {
                    "true_description": "Substantive software announcement or release.",
                    "false_description": "Marketing fluff or spam.",
                },
            }

        for q in questions_list:
            qid = str(q["id"])
            q_obj: Dict[str, Any] = {
                "type": q["type"],
                "instructions": q["instructions"],
            }
            if q.get("criteria") is not None:
                q_obj["criteria"] = q["criteria"]
            questions_map[qid] = q_obj

        if not (MIN_QUESTIONS_PER_BATCH <= len(questions_map) <= 1000):
            raise ValueError(
                f"Decisions API requires 2..1000 questions per batch; got {len(questions_map)}"
            )

        request_body = {
            "model": self.model,
            "input": payload_input,
            "questions": questions_map,
        }
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        if self._calls_made > 0 and self.pacing_seconds > 0:
            await asyncio.sleep(self.pacing_seconds)

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            retry_after_sec: Optional[float] = None
            try:
                self._calls_made += 1
                if self._external_client is not None:
                    resp = await self._external_client.post(
                        self.endpoint_url,
                        json=request_body,
                        headers=headers,
                        timeout=self.timeout_seconds,
                    )
                else:
                    async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                        resp = await client.post(
                            self.endpoint_url,
                            json=request_body,
                            headers=headers,
                        )

                if resp.status_code == 429:
                    retry_after_sec = _parse_retry_after(resp.headers.get("Retry-After"))
                    raise DecisionApiError(
                        429,
                        "Decisions API HTTP 429",
                    )
                if resp.status_code in {500, 502, 503, 504}:
                    raise DecisionApiError(
                        resp.status_code,
                        f"Decisions API HTTP {resp.status_code}",
                    )
                if resp.status_code >= 400:
                    raise DecisionApiError(
                        resp.status_code,
                        f"Decisions API rejected request (HTTP {resp.status_code})",
                    )

                try:
                    data = resp.json()
                except (ValueError, json.JSONDecodeError) as exc:
                    raise DecisionApiError(resp.status_code, f"Malformed JSON response: {exc}") from exc

                if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
                    raise DecisionApiError(resp.status_code, "Missing 'answers' object in response")

                answers = dict(data["answers"])
                missing_ids = [qid for qid in questions_map if qid not in answers]
                if missing_ids:
                    raise DecisionApiError(
                        resp.status_code,
                        f"Incomplete answers returned; missing {len(missing_ids)} question IDs",
                    )

                if probe_id is not None:
                    answers.pop(probe_id, None)
                return answers

            except DecisionApiError as exc:
                last_error = exc
                is_retryable = exc.status_code in {429, 500, 502, 503, 504}
                if is_retryable and attempt < self.max_retries:
                    if exc.status_code == 429:
                        fallback_delay = (
                            self.retry_delays_429[attempt]
                            if attempt < len(self.retry_delays_429)
                            else self.retry_delays_429[-1]
                        )
                        delay = retry_after_sec if retry_after_sec is not None else fallback_delay
                    else:
                        delay = 1.0 * (2**attempt)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                raise
            except (httpx.TimeoutException, httpx.HTTPError) as exc:
                last_error = DecisionApiError(None, f"{type(exc).__name__}: {exc}")
                if attempt < self.max_retries:
                    await asyncio.sleep(1.0 * (2**attempt))
                    continue
                raise last_error from exc

        assert last_error is not None
        raise last_error


def _enforce_india_ai_content_bucket(item: NewsItem) -> None:
    """Never allow non-India global events into INDIA_AI merely due to an Indian media publisher."""
    if item.category == BUCKET_INDIA_AI and not has_india_ai_content(
        item.title, item.full_content, item.url
    ):
        item.metadata["routed_from"] = BUCKET_INDIA_AI
        item.category = BUCKET_GLOBAL_LABS


def _is_hard_noise_item(item: NewsItem) -> bool:
    return bool(
        LISTICLE_NOISE_RE.search(item.title)
        or is_corporate_pr_fluff(item.title, item.url, item.full_content)
        or is_non_ai_security_story(item.title, item.full_content, item.category)
    )


def _deterministic_gate1(items: List[NewsItem], telemetry: GateTelemetry) -> List[NewsItem]:
    kept: List[NewsItem] = []
    for item in items:
        if is_gate1_auto_bypass(item):
            _enforce_india_ai_content_bucket(item)
            kept.append(item)
            continue
        if _is_hard_noise_item(item):
            telemetry.gate1_dropped += 1
            continue
        _enforce_india_ai_content_bucket(item)
        kept.append(item)
    return kept


def _chunk_list(seq: List[Any], size: int) -> List[List[Any]]:
    return [seq[i : i + size] for i in range(0, len(seq), size)]


async def run_decision_gates(
    candidates: Iterable[NewsItem],
    history_entries: List[Dict[str, Any]],
    *,
    env: Optional[Mapping[str, str]] = None,
    client: Optional[GeminiDecisionClient] = None,
    batch_size: int = MAX_QUESTIONS_PER_BATCH,
    pacing_seconds: Optional[float] = None,
    now: Optional[datetime] = None,
) -> Tuple[List[NewsItem], GateTelemetry]:
    """Execute Gates 1–4, cluster-merge, and assign deterministic truth labels."""
    ref_now = now or datetime.now(timezone.utc)
    environ = env if env is not None else os.environ
    api_key = (environ.get("GEMINI_API_KEY") or environ.get("GOOGLE_API_KEY") or "").strip()

    item_list = sorted(list(candidates), key=_authority_sort_key)
    telemetry = GateTelemetry(input_count=len(item_list))
    if not item_list:
        return [], telemetry

    safe_batch_size = max(MIN_QUESTIONS_PER_BATCH, min(1000, batch_size))

    if client is None:
        if not api_key:
            telemetry.mode = "deterministic_fallback"
            telemetry.fallback_active = True
            telemetry.fallback_reason = "GEMINI_API_KEY not configured; used deterministic feed rules."
            telemetry.notices.append(telemetry.fallback_reason)
            filtered = _deterministic_gate1(item_list, telemetry)
            telemetry.label_counts = assign_verification_labels(filtered)
            telemetry.output_count = len(filtered)
            return filtered, telemetry
        effective_pacing = DEFAULT_PACING_SECONDS if pacing_seconds is None else pacing_seconds
        client = GeminiDecisionClient(api_key=api_key, pacing_seconds=effective_pacing)

    def _activate_fallback(reason: str, current_items: List[NewsItem]) -> Tuple[List[NewsItem], GateTelemetry]:
        telemetry.mode = "deterministic_fallback"
        telemetry.fallback_active = True
        telemetry.fallback_reason = f"Decisions API fallback triggered ({reason}); applied deterministic rules."
        user_banner = "Automated relevance filtering temporarily fell back to deterministic rules for this edition."
        if user_banner not in telemetry.notices:
            telemetry.notices.append(user_banner)
        reconciled = _deterministic_gate1(current_items, telemetry) if telemetry.gate1_dropped == 0 else current_items
        for rec_item in reconciled:
            _enforce_india_ai_content_bucket(rec_item)
        telemetry.label_counts = assign_verification_labels(reconciled)
        telemetry.output_count = len(reconciled)
        return reconciled, telemetry

    # -------------------------------------------------------------------------
    # GATE 1: Signal vs Noise (noul YES/NO; Tier-1 Official Lab/IndiaAI bypass)
    # -------------------------------------------------------------------------
    gate1_passed: List[NewsItem] = []
    gate1_eval: List[NewsItem] = []
    for item in item_list:
        if is_gate1_auto_bypass(item):
            telemetry.gate1_bypassed_tier1 += 1
            gate1_passed.append(item)
        elif _is_hard_noise_item(item):
            telemetry.gate1_dropped += 1
        else:
            gate1_eval.append(item)

    if gate1_eval:
        for chunk in _chunk_list(gate1_eval, safe_batch_size):
            blocks = [f"[ITEM q{i}]\n{format_item_context(it)}" for i, it in enumerate(chunk)]
            questions = [
                {
                    "id": f"q{i}",
                    "type": "noul",
                    "instructions": (
                        f"Should [ITEM q{i}] be ADMITTED as genuine AI/tech signal (model launch, paper, "
                        "developer release, AI security incident/governance, or substantive engineering deep-dive) "
                        "rather than PR fluff or non-AI breach noise?"
                    ),
                    "criteria": {
                        "true_description": (
                            "Concrete technical launch, research paper, AI-related security/policy update, "
                            "builder tool, or substantive AI analysis with real details."
                        ),
                        "false_description": (
                            "Monthly startup listicles (e.g. '30 Startups To Watch'), corporate customer testimonials "
                            "or PR brand fluff (e.g. 'How Company X uses ChatGPT' with no new model/benchmark launch), "
                            "non-AI cybersecurity/ransomware breaches lacking AI involvement, job postings, or chatter."
                        ),
                    },
                }
                for i in range(len(chunk))
            ]
            try:
                answers = await client.evaluate_batch("\n\n".join(blocks), questions)
                telemetry.api_calls += 1
                for i, it in enumerate(chunk):
                    if _parse_noul_answer(answers[f"q{i}"]):
                        gate1_passed.append(it)
                    else:
                        telemetry.gate1_dropped += 1
            except DecisionApiError as exc:
                return _activate_fallback(str(exc), item_list)

    # -------------------------------------------------------------------------
    # GATE 2: Fresh Event vs Recycled Commentary (noul YES/NO)
    # -------------------------------------------------------------------------
    gate2_passed: List[NewsItem] = []
    gate2_eval: List[NewsItem] = []
    for item in gate1_passed:
        if not _has_substantive_snippet(item):
            gate2_passed.append(item)
        else:
            gate2_eval.append(item)

    if gate2_eval:
        today_str = ref_now.strftime("%Y-%m-%d")
        for chunk in _chunk_list(gate2_eval, safe_batch_size):
            blocks = [f"[ITEM q{i}]\n{format_item_context(it)}" for i, it in enumerate(chunk)]
            questions = [
                {
                    "id": f"q{i}",
                    "type": "noul",
                    "instructions": (
                        f"Relative to {today_str}, does [ITEM q{i}] report a fresh primary event, release, paper, "
                        "or substantive new analysis within the last 48 hours?"
                    ),
                    "criteria": {
                        "true_description": (
                            "Fresh announcement, release, paper, breaking report, or newly published technical analysis."
                        ),
                        "false_description": (
                            "Delayed recap, stale weekly digest, or secondary commentary rehashing a 5-to-14-day-old event."
                        ),
                    },
                }
                for i in range(len(chunk))
            ]
            try:
                answers = await client.evaluate_batch("\n\n".join(blocks), questions)
                telemetry.api_calls += 1
                for i, it in enumerate(chunk):
                    if _parse_noul_answer(answers[f"q{i}"]):
                        gate2_passed.append(it)
                    else:
                        telemetry.gate2_dropped += 1
            except DecisionApiError as exc:
                return _activate_fallback(str(exc), gate1_passed)

    # -------------------------------------------------------------------------
    # GATE 3: Domain & Region Router (choice enum across 5 buckets)
    # -------------------------------------------------------------------------
    route_criteria = {
        BUCKET_GLOBAL_LABS: (
            "Official frontier AI labs (OpenAI, DeepMind, Google AI, Anthropic, Mistral, Meta, NVIDIA, HF), "
            "frontier model releases, breaking AI executive/media news, and broad AI newsletters."
        ),
        BUCKET_INDIA_AI: (
            "ONLY stories whose subject matter itself is materially about India's AI ecosystem "
            "(Indian startups, IndiaAI Mission, sovereign compute/semiconductors in India, or Indian AI policy)—"
            "never global US/world events like AWS re:Invent merely reported by Indian outlets."
        ),
        BUCKET_TOOLS_WORKFLOWS: (
            "Developer SDKs, CLI tools, open-source libraries/repos, coding workflows, practitioner "
            "engineering posts, model releases on OpenRouter, and YouTube hands-on coding/tool tutorials."
        ),
        BUCKET_RESEARCH_PAPERS: (
            "Academic research papers (arXiv, HF Papers), technical ML architectures/evals blogs, "
            "and YouTube research paper breakdowns or AI news explainers."
        ),
        BUCKET_SECURITY_POLICY: (
            "AI safety/alignment security risks, cybersecurity breaches, vulnerabilities/CVEs, "
            "prompt injection defenses, and AI regulation/government policy."
        ),
    }

    if gate2_passed:
        for chunk in _chunk_list(gate2_passed, safe_batch_size):
            blocks = [f"[ITEM q{i}]\n{format_item_context(it)}" for i, it in enumerate(chunk)]
            questions = [
                {
                    "id": f"q{i}",
                    "type": "choice",
                    "instructions": (
                        f"Select the single best bucket for [ITEM q{i}]. Route hands-on coding/tool workflows "
                        "and developer videos to TOOLS_WORKFLOWS, and research papers or paper-explainer videos "
                        "to RESEARCH_PAPERS."
                    ),
                    "criteria": route_criteria,
                }
                for i in range(len(chunk))
            ]
            try:
                answers = await client.evaluate_batch("\n\n".join(blocks), questions)
                telemetry.api_calls += 1
                for i, it in enumerate(chunk):
                    raw_ans = answers[f"q{i}"]
                    target_bucket = _parse_choice_answer(raw_ans, VALID_BUCKETS)
                    if isinstance(raw_ans, dict) and isinstance(raw_ans.get("confidence"), (int, float)):
                        if float(raw_ans["confidence"]) < 0.60:
                            continue
                    if target_bucket == BUCKET_INDIA_AI and not has_india_ai_content(
                        it.title, it.full_content, it.url
                    ):
                        target_bucket = BUCKET_GLOBAL_LABS
                    if target_bucket != it.category:
                        collector = str(it.metadata.get("collector", ""))
                        if collector in {"github_releases", "github_releases_atom", "github_prs", "openrouter"}:
                            continue
                        it.metadata["routed_from"] = it.category
                        it.category = target_bucket
                        telemetry.gate3_rerouted += 1
            except DecisionApiError as exc:
                return _activate_fallback(str(exc), gate2_passed)

        for it in gate2_passed:
            _enforce_india_ai_content_bucket(it)

    # -------------------------------------------------------------------------
    # GATE 4: Semantic Duplicate Gate & Intra-Run Cluster-Merge (Jaccard 0.35..0.79)
    # -------------------------------------------------------------------------
    gate2_passed.sort(key=_authority_sort_key)

    history_records: List[Tuple[str, str]] = [
        (str(entry.get("title") or ""), f"History ({entry.get('source', 'seen_history')})")
        for entry in history_entries
        if entry.get("title")
    ]

    accepted_records: List[NewsItem] = []
    # Tuples: (candidate, match_title, match_source, intra_run_winner_or_none)
    pair_candidates: List[Tuple[NewsItem, str, str, Optional[NewsItem]]] = []

    for item in gate2_passed:
        matched_hist_title: Optional[str] = None
        matched_hist_source: Optional[str] = None
        for hist_title, hist_src in history_records:
            sim = compute_gate4_similarity(item.title, hist_title)
            if sim >= 0.35:
                matched_hist_title = hist_title
                matched_hist_source = hist_src
                break

        if matched_hist_title is not None and matched_hist_source is not None:
            pair_candidates.append((item, matched_hist_title, matched_hist_source, None))
            continue

        matched_winner: Optional[NewsItem] = None
        cand_collector = str(item.metadata.get("collector", ""))
        for prev_item in accepted_records:
            prev_collector = str(prev_item.metadata.get("collector", ""))
            # Distinct releases/models from the same release collector (e.g. OpenRouter Gemini Carbon vs Neon) are independent
            if (
                cand_collector in {"github_releases", "github_releases_atom", "openrouter"}
                and cand_collector == prev_collector
            ):
                continue
            sim = compute_gate4_similarity(item.title, prev_item.title)
            if sim >= 0.35:
                matched_winner = prev_item
                break

        if matched_winner is not None:
            pair_candidates.append((item, matched_winner.title, matched_winner.source, matched_winner))
        else:
            accepted_records.append(item)

    dropped_ids: set[int] = set()
    if pair_candidates:
        telemetry.gate4_checked = len(pair_candidates)
        for chunk in _chunk_list(pair_candidates, safe_batch_size):
            blocks: List[str] = []
            questions: List[Dict[str, Any]] = []
            for j, (cand, match_title, match_src, _) in enumerate(chunk):
                blocks.append(
                    f"[PAIR q{j}]\n"
                    f"Existing Item ({match_src}): {match_title}\n"
                    f"Candidate Item:\n{format_item_context(cand, max_excerpt_chars=320)}"
                )
                questions.append(
                    {
                        "id": f"q{j}",
                        "type": "noul",
                        "instructions": (
                            f"In [PAIR q{j}], are Existing Item and Candidate Item reporting the SAME underlying "
                            "announcement, paper, release, or news event (semantic duplicate)?"
                        ),
                        "criteria": {
                            "true_description": "Yes, same underlying story/event already covered by Existing Item.",
                            "false_description": "No, distinct development, independent product, or different news angle.",
                        },
                    }
                )
            try:
                answers = await client.evaluate_batch("\n\n".join(blocks), questions)
                telemetry.api_calls += 1
                for j, (cand, _, _, winner_item) in enumerate(chunk):
                    if _parse_noul_answer(answers[f"q{j}"]):
                        dropped_ids.add(id(cand))
                        telemetry.gate4_dropped += 1
                        if winner_item is not None:
                            if attach_corroborating_source(winner_item, cand, max_sources=3):
                                telemetry.gate4_merged += 1
                        else:
                            telemetry.gate4_history_dropped += 1
            except DecisionApiError as exc:
                return _activate_fallback(str(exc), gate2_passed)

    final_items = [it for it in gate2_passed if id(it) not in dropped_ids]
    telemetry.label_counts = assign_verification_labels(final_items)
    telemetry.output_count = len(final_items)
    return final_items, telemetry
