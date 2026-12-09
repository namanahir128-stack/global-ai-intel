"""Async parallel collectors, strict 48h filter, primary URL resolver, and full-text extractor."""

from __future__ import annotations

import asyncio
import calendar
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import unquote, urlparse

import feedparser
import httpx
from bs4 import BeautifulSoup
from dateutil import parser as date_parser

from src.models import (
    BUCKET_GLOBAL_LABS,
    BUCKET_INDIA_AI,
    BUCKET_RESEARCH_PAPERS,
    BUCKET_SECURITY_POLICY,
    BUCKET_TOOLS_WORKFLOWS,
    NewsItem,
    extract_domain,
)
from src.security import (
    HttpFetchError,
    SecurityError,
    clean_html,
    clean_text,
    extract_clean_overview,
    is_safe_url,
    preserve_complete_sentences,
    safe_fetch_bytes,
    safe_fetch_json,
    safe_fetch_text,
    sanitize_untrusted_text,
    truncate_on_word_boundary,
)

MAX_WEB_EXTRACT_CHARS = 4000
MAX_ARXIV_EXTRACT_CHARS = 4000
MAX_HF_PAPER_AGE_HOURS = 72

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None  # type: ignore[assignment]

try:
    from readability import Document as ReadabilityDocument
except ImportError:
    ReadabilityDocument = None  # type: ignore[assignment]

try:
    from googlenewsdecoder import gnews_decoder_async
except ImportError:
    gnews_decoder_async = None  # type: ignore[assignment]


AGGREGATOR_DOMAINS = {
    "news.google.com",
    "news.ycombinator.com",
    "www.techmeme.com",
    "techmeme.com",
    "huggingface.co",
    "tldr.tech",
    "alphasignal.ai",
    "www.producthunt.com",
    "producthunt.com",
    "lobste.rs",
    "www.reddit.com",
}

ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", re.I)
GITHUB_REPO_RE = re.compile(r"https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.I)
SEMVER_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)(?:[-+][0-9A-Za-z.-]+)?$")
NIGHTLY_TAG_RE = re.compile(
    r"^(?:b\d{4,}|viable/strict/.*|trunk/.*|.*(?:nightly|canary|bleeding|\.dev\d+).*|v?\d+\.\d+\.\d+[-.]?(?:rc|alpha|beta)\d*)$",
    re.I,
)
TRIVIAL_PR_PREFIX_RE = re.compile(
    r"^(?:\[?(?:docs?|typo|ci|chore|style|lint|tests?|unit\s*tests?|build|revert)\]?(?:\([^)]*\))?(?::|\s)|"
    r"(?:fix|add|update|refactor)\s+(?:typo|unit\s+tests?|flaky\s+tests?|tests?\b))",
    re.I,
)
TRIVIAL_PR_CONTAINS_RE = re.compile(
    r"(?:\[(?:test|tests|ci|chore|docs)\]|\bunit\s+tests?\b|\bflak(?:e|y)\b|^revert\b|\brevert:)",
    re.I,
)
SPONSORED_RE = re.compile(
    r"\b(?:sponsored\s+by|advertisement|partner\s+content|paid\s+post|promoted\s+post|sponsored\s+post)\b",
    re.I,
)
PROMOTED_TAG_RE = re.compile(
    r"(?:^\[?promoted\]?[:\s-]|\(promoted\)$|\bpromoted\b(?=\s*(?:$|post|content|partner|link)))",
    re.I,
)


def is_sponsored_item(title: str, author: str = "", body: str = "") -> bool:
    """Detect sponsored, advertisement, paid-post, or partner-content items cleanly."""
    combined = f"{title}\n{author}\n{(body or '')[:400]}"
    if SPONSORED_RE.search(combined):
        return True
    if PROMOTED_TAG_RE.search(title or ""):
        return True
    if re.search(r"\bpromoted\b", author or "", re.I):
        return True
    return False


_AI_TECH_SIGNAL_RE = re.compile(
    r"\b(?:ai|artificial\s+intelligence|llm|llms|large\s+language\s+model|generative\s+ai|genai|"
    r"machine\s+learning|deep\s+learning|neural|foundation\s+model|frontier\s+model|agentic|"
    r"ai\s+agent|autonomous\s+ai|prompt\s+injection|deepfake|openai|anthropic|chatgpt|claude|"
    r"gemini|mistral|deepseek|qwen|llama|perplexity|bedrock|nvidia|gpu|model\s+weights)\b",
    re.I,
)

_INDIA_CONTENT_RE = re.compile(
    r"\b(?:india|indian|indiaai|bharat|meity|bengaluru|bangalore|hyderabad|mumbai|new\s+delhi|delhi|"
    r"chennai|pune|noida|gurugram|sarvam|krutrim|soket|gnani|bhashini|niti\s+aayog|"
    r"rajya\s+sabha|lok\s+sabha|rbi|sebi|crore|lakh|rupees?|iisc|upi|ondc|iit\s+[a-z]+|iiit\s+[a-z]+)\b|"
    r"₹|\.(?:gov|nic|ac)\.in\b|indiaai\.gov\.in",
    re.I,
)

_PR_FLUFF_TITLE_RE = re.compile(
    r"^(?:how\s+.+?(?:'s|’s)\s+(?:cio|cto|ceo|cfo|vp|team)\b|"
    r"how\s+[a-z0-9][a-z0-9\s&.-]{1,35}\s+(?:uses?|brings?|deploys?|built)\s+(?:chatgpt|claude|gemini|copilot|dot|openai|ai)\b)",
    re.I,
)

_SUBSTANTIVE_LAUNCH_RE = re.compile(
    r"\b(?:new\s+model|model\s+release|frontier\s+model|open[- ]weights?|open[- ]source\s+release|"
    r"api\s+release|released\s+v?\d+\.\d+|benchmark\s+(?:score|result)|leaderboard|arxiv|"
    r"vulnerability|cve-|zero[- ]day|\$\d+(?:\.\d+)?\s*(?:m|b|million|billion))\b",
    re.I,
)

_MEDIA_SUFFIX_CUE_RE = re.compile(
    r"\b(?:news|media|times|post|journal|daily|wire|herald|hub|magazine|electronics|"
    r"monitor|today|standard|chronicle|telegraph|tribune|reuters|bloomberg|forbes|"
    r"techcrunch|cyberscoop|bleepingcomputer|cnbc|bbc|dd\s+news|the\s+elec)\b|"
    r"\.(?:com|org|net|in|io|ai)\b",
    re.I,
)


def has_india_ai_content(title: str, body: str = "", url: str = "") -> bool:
    """Return True strictly when story text/gov-URL is materially about India's AI ecosystem."""
    lead = f"{title}\n{(body or '')[:1400]}"
    if _INDIA_CONTENT_RE.search(lead):
        return True
    low_u = (url or "").lower()
    if any(dom in low_u for dom in ("pib.gov.in", "meity.gov.in", "indiaai.gov.in", "ddnews.gov.in")):
        return True
    return False


def is_corporate_pr_fluff(title: str, url: str = "", body: str = "") -> bool:
    """Reject generic corporate customer testimonials/case studies lacking model/tech launches."""
    t = (title or "").strip()
    u = (url or "").lower()
    combined = f"{t}\n{(body or '')[:800]}"
    if _SUBSTANTIVE_LAUNCH_RE.search(combined):
        return False
    if any(seg in u for seg in ("/customer-stories/", "/customer-story/", "/case-studies/")):
        return True
    if _PR_FLUFF_TITLE_RE.search(t) and len(t) > 16:
        return True
    return False


def is_non_ai_security_story(title: str, body: str = "", category: str = "") -> bool:
    """Reject generic cybersecurity/ransomware breaches lacking explicit AI involvement."""
    if category and category != BUCKET_SECURITY_POLICY:
        return False
    combined = f"{title}\n{(body or '')[:1200]}"
    return not bool(_AI_TECH_SIGNAL_RE.search(combined))


def strip_publisher_title_suffix(title: str, pub_name: str = "") -> str:
    """Remove redundant Google News / syndicated outlet suffixes cleanly without harming real titles."""
    cleaned = clean_text(title or "")
    if not cleaned:
        return ""
    pub = clean_text(pub_name or "")
    if pub:
        for sep in (" - ", " | ", " — ", " – "):
            pattern = re.compile(rf"{re.escape(sep)}{re.escape(pub)}\s*$", re.I)
            candidate = pattern.sub("", cleaned).strip()
            if candidate != cleaned and len(candidate) >= 18 and len(candidate.split()) >= 4:
                cleaned = candidate
                break

    # Strip secondary pipe brand tail e.g. '... | ETIH EdTech News'
    pipe_m = re.search(r"\s+\|\s+([^|]{2,55})$", cleaned)
    if pipe_m:
        prefix = cleaned[: pipe_m.start()].strip()
        tail = pipe_m.group(1).strip()
        if (
            len(prefix) >= 20
            and len(prefix.split()) >= 4
            and (_MEDIA_SUFFIX_CUE_RE.search(tail) or (pub and pub.lower() in tail.lower()) or len(tail.split()) <= 5)
        ):
            cleaned = prefix

    # Strip trailing ' - Publisher Name' (including media strings with commas)
    dash_m = re.search(r"\s+[-–—]\s+([^-–—]{2,70})$", cleaned)
    if dash_m:
        prefix = cleaned[: dash_m.start()].strip()
        tail = dash_m.group(1).strip()
        if len(prefix) >= 22 and len(prefix.split()) >= 4 and (
            (pub and pub.lower() == tail.lower()) or _MEDIA_SUFFIX_CUE_RE.search(tail)
        ):
            cleaned = prefix

    return cleaned


def is_trivial_pr(title: str, labels: Optional[Iterable[str]] = None) -> bool:
    """Exclude docs/chore/CI/test/flake/revert GitHub PRs while preserving substantive RFCs."""
    clean = (title or "").strip()
    if not clean or TRIVIAL_PR_PREFIX_RE.match(clean) or TRIVIAL_PR_CONTAINS_RE.search(clean):
        return True
    label_set = {str(lbl).strip().lower() for lbl in (labels or []) if lbl}
    if label_set & {"documentation", "docs", "chore", "dependencies", "ci", "test", "tests", "revert"}:
        return True
    return False


def _parse_star_number(raw: str) -> int:
    """Parse star counts like '1,234', '14.2k', or '120 stars today' into integer."""
    cleaned = clean_text(raw or "").lower().replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*(k|m)?", cleaned)
    if not m:
        return 0
    num = float(m.group(1))
    suffix = m.group(2)
    if suffix == "k":
        num *= 1000.0
    elif suffix == "m":
        num *= 1_000_000.0
    return int(round(num))


_TEASER_TAIL_DANGLING_WORDS = {
    "a", "an", "and", "as", "at", "by", "for", "from", "her", "his", "in",
    "into", "its", "of", "on", "or", "our", "the", "their", "this", "to", "with",
}


def is_teaser_cutoff(text: str) -> bool:
    """Return True when RSS snippet ends with ellipsis, teaser prompt, or dangling article/preposition."""
    raw = " ".join((text or "").split()).strip()
    if not raw:
        return True
    low = raw.lower()
    if low.endswith(("...", "…", "[...]", "[…]", "continue reading", "read more", "see more")):
        return True
    if "the post " in low[-120:] and "appeared first on" in low[-120:]:
        return True
    if raw[-1] not in ".!?)\"”’'":
        last_tok = re.sub(r"[^a-zA-Z0-9']", "", raw.rsplit(" ", 1)[-1]).lower()
        if last_tok in _TEASER_TAIL_DANGLING_WORDS:
            return True
    return False


def is_sparse_or_title_only_item(item: NewsItem) -> bool:
    """Return True when item body is empty, <60 chars, or >=0.85 overlap with its title."""
    raw_content = (item.full_content or "").strip()
    if len(raw_content) < 60:
        return True
    body = re.sub(r"[^a-z0-9]+", " ", raw_content.lower()).strip()
    title = re.sub(r"[^a-z0-9]+", " ", (item.title or "").lower()).strip()
    if not body or body == title:
        return True
    if body.startswith(title) and len(body) <= len(title) + 30:
        return True
    body_tokens = {t for t in body.split() if len(t) > 1 or t.isdigit()}
    title_tokens = {t for t in title.split() if len(t) > 1 or t.isdigit()}
    if body_tokens and title_tokens:
        overlap = len(body_tokens & title_tokens) / len(body_tokens | title_tokens)
        if overlap >= 0.85:
            return True
    return False


def needs_full_text_hydration(item: NewsItem) -> bool:
    """Return True for short RSS teasers (<400 chars), teaser cutoffs, and unhydrated GitHub Trending repos."""
    target_url = item.primary_research_url or item.url
    if "youtube.com" in target_url or "youtu.be" in target_url:
        return False
    collector = str(item.metadata.get("collector", ""))
    if collector == "github_trending" and not item.metadata.get("readme_hydrated"):
        return True
    raw_content = clean_text(item.full_content or "")
    if len(raw_content) < 400 or is_teaser_cutoff(raw_content):
        return True
    return is_sparse_or_title_only_item(item)


@dataclass
class SourceFailure:
    name: str
    url: str
    category: str
    status_code: Optional[int]
    reason: str
    soft_warning: bool = False


@dataclass
class FetchTelemetry:
    sources_attempted: int = 0
    sources_succeeded: int = 0
    sources_failed: List[SourceFailure] = field(default_factory=list)
    sources_soft_warned: List[SourceFailure] = field(default_factory=list)
    source_statuses: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    raw_candidates: int = 0
    admitted_count: int = 0
    filtered_old: int = 0
    filtered_relevance: int = 0
    filtered_trivial_patch: int = 0
    google_news_decoded: int = 0
    rss_backfilled_count: int = 0
    github_readme_fetched_count: int = 0
    bucket_counts: Dict[str, int] = field(default_factory=dict)


def _record_source_ok(
    telemetry: FetchTelemetry,
    *,
    name: str,
    url: str,
    category: str,
    optional_best_effort: bool = False,
) -> None:
    telemetry.sources_succeeded += 1
    telemetry.source_statuses[name] = {
        "name": name,
        "url": url,
        "category": category,
        "ok": True,
        "optional_best_effort": optional_best_effort,
        "status_code": 200,
        "error": "",
    }


def _record_source_failure(
    telemetry: FetchTelemetry,
    *,
    name: str,
    url: str,
    category: str,
    status_code: Optional[int],
    reason: str,
    optional_best_effort: bool = False,
) -> None:
    failure = SourceFailure(
        name=name,
        url=url,
        category=category,
        status_code=status_code,
        reason=reason,
        soft_warning=optional_best_effort,
    )
    if optional_best_effort:
        telemetry.sources_soft_warned.append(failure)
    else:
        telemetry.sources_failed.append(failure)
    telemetry.source_statuses[name] = {
        "name": name,
        "url": url,
        "category": category,
        "ok": False,
        "optional_best_effort": optional_best_effort,
        "status_code": status_code,
        "error": reason,
    }


def parse_published_at(raw_value: Any, struct_time_val: Any = None) -> Optional[datetime]:
    """Parse RSS/API date values into timezone-aware UTC datetime."""
    if struct_time_val is not None:
        try:
            ts = calendar.timegm(struct_time_val)
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except (TypeError, ValueError, OverflowError):
            pass

    if raw_value is None:
        return None

    if isinstance(raw_value, (int, float)):
        try:
            return datetime.fromtimestamp(float(raw_value), tz=timezone.utc)
        except (ValueError, OSError, OverflowError):
            return None

    text = str(raw_value).strip()
    if not text:
        return None

    try:
        dt = date_parser.parse(text)
    except (ValueError, TypeError, OverflowError):
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt


def is_within_48h(
    published_at: Optional[datetime],
    *,
    now: Optional[datetime] = None,
    lookback_hours: int = 48,
) -> bool:
    """Return True strictly if published_at falls inside [now - lookback_hours, now + 30m]."""
    if published_at is None:
        return False

    ref_now = now or datetime.now(timezone.utc)
    if published_at.tzinfo is None:
        pub_utc = published_at.replace(tzinfo=timezone.utc)
    else:
        pub_utc = published_at.astimezone(timezone.utc)

    earliest = ref_now - timedelta(hours=lookback_hours)
    latest = ref_now + timedelta(minutes=30)
    return earliest <= pub_utc <= latest


def _matched_keyword_count(text: str, keywords: Iterable[str]) -> int:
    """Count distinct matched keywords using strict word boundaries for short acronyms."""
    if not text:
        return 0
    lowered = text.lower()
    hits = 0
    for kw in keywords:
        term = kw.strip().lower()
        if not term:
            continue
        if len(term) <= 4 and " " not in term and "-" not in term:
            if re.search(rf"\b{re.escape(term)}\b", lowered):
                hits += 1
        elif term in lowered:
            hits += 1
    return hits


def matches_keywords(text: str, keywords: Iterable[str]) -> bool:
    """Match keywords with strict word boundaries for short terms (prevents 'ai' in 'said')."""
    return _matched_keyword_count(text, keywords) > 0


def matches_lead_relevance(title: str, body: str, keywords: Iterable[str]) -> bool:
    """Require headline match OR >= 2 distinct keyword hits in lead summary (prevents footer leaks)."""
    if matches_keywords(title, keywords):
        return True
    lead = (body or "")[:500]
    return _matched_keyword_count(lead, keywords) >= 2


def is_trivial_patch_release(
    title: str,
    tag_name: str,
    body: str,
    trivial_keywords: Iterable[str],
) -> bool:
    """Exclude rolling nightly/trunk/bleeding tags, [Test]/[CI] snapshots, Stainless bumps, and trivial patches."""
    combined = clean_text(f"{title}\n{body}").lower()
    stripped_rel_title = re.sub(
        r"^(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\s+)?(?:trunk/[0-9a-f]+:\s*)?",
        "",
        (title or "").strip(),
        flags=re.I,
    )
    if (TRIVIAL_PR_CONTAINS_RE.search(title or "") or is_trivial_pr(stripped_rel_title)) and "cve-" not in combined:
        return True

    tag_clean = (tag_name or "").strip()
    if not tag_clean and title:
        toks = title.split()
        for tok in toks:
            if NIGHTLY_TAG_RE.match(tok) or SEMVER_RE.search(tok):
                tag_clean = tok
                break

    if tag_clean and NIGHTLY_TAG_RE.match(tag_clean):
        major_markers = (
            "breaking change",
            "breaking:",
            "cve-",
            "security fix",
            "vulnerability",
            "new model",
            "model architecture",
            "architecture support",
        )
        if not any(marker in combined for marker in major_markers):
            return True

    version_match = SEMVER_RE.search(tag_clean or title or "")

    # Routine auto-generated client SDK releases (e.g. Stainless anthropic-sdk / openai-python)
    sdk_markers = ("anthropic-sdk-python", "openai-python", "generated by stainless", "stainless")
    if any(m in combined for m in sdk_markers):
        is_major_semver = (
            version_match is not None
            and int(version_match.group(2)) == 0
            and int(version_match.group(3)) == 0
        )
        sdk_major_markers = (
            "breaking change",
            "breaking!",
            "cve-",
            "security fix",
            "vulnerability",
            "new model",
            "realtime",
            "responses api",
            "assistants api",
            "computer use",
            "model context protocol",
            "mcp",
            "agent sdk",
            "agents",
            "extended thinking",
            "reasoning",
            "batch api",
            "structured outputs",
        )
        has_sdk_major = any(
            re.search(rf"\b{re.escape(m)}\b", combined) if m.isalpha() else m in combined
            for m in sdk_major_markers
        )
        if not is_major_semver and not has_sdk_major:
            return True

    if not version_match:
        return False

    patch_num = int(version_match.group(3))
    if patch_num == 0:
        return False

    if not combined:
        return True

    has_trivial = any(kw.lower() in combined for kw in trivial_keywords)
    substantive_markers = (
        "feat",
        "feature",
        "support",
        "security",
        "cve-",
        "model",
        "breaking",
        "performance",
        "benchmark",
        "api",
        "release",
        "upgrade",
        "new ",
        "added ",
        "add ",
    )
    has_substantive = any(
        re.search(rf"\b{re.escape(m.strip())}", combined) if m.isalpha() else m in combined
        for m in substantive_markers
    )

    if has_trivial and not has_substantive:
        return True

    if len(combined) < 220 and has_trivial:
        return True

    return False


def extract_primary_research_url(
    article_url: str,
    raw_html_or_text: str,
    candidate_links: Optional[Iterable[str]] = None,
) -> Optional[str]:
    """Identify primary paper (arXiv/OpenReview) or code repository (GitHub) URL."""
    urls: list[str] = []
    if candidate_links:
        urls.extend(str(u).strip() for u in candidate_links if u)

    if raw_html_or_text:
        if "<a " in raw_html_or_text.lower():
            soup = BeautifulSoup(raw_html_or_text, "lxml")
            for a_tag in soup.find_all("a", href=True):
                href = str(a_tag["href"]).strip()
                if href.startswith(("http://", "https://")):
                    urls.append(href)
        urls.extend(URL_RE.findall(raw_html_or_text))

    article_clean = (article_url or "").strip()

    for u in urls:
        arxiv_match = ARXIV_ID_RE.search(u)
        if arxiv_match:
            canonical_arxiv = f"https://arxiv.org/abs/{arxiv_match.group(1)}"
            if canonical_arxiv != article_clean:
                return canonical_arxiv

    for u in urls:
        gh_match = GITHUB_REPO_RE.search(u)
        if gh_match:
            repo_slug = gh_match.group(1).rstrip(".")
            parts = repo_slug.split("/")
            if len(parts) == 2 and parts[0].lower() not in {
                "topics",
                "trending",
                "features",
                "orgs",
                "settings",
            }:
                canonical_repo = f"https://github.com/{parts[0]}/{parts[1].removesuffix('.git')}"
                if canonical_repo != article_clean and parts[0].lower() != "olshansk":
                    return canonical_repo

    parsed_article_host = urlparse(article_clean).netloc.lower()
    if parsed_article_host in AGGREGATOR_DOMAINS:
        for u in urls:
            host = urlparse(u).netloc.lower()
            if host and host not in AGGREGATOR_DOMAINS and u != article_clean:
                return u

    return None


def _extract_entry_html(entry: Any) -> str:
    """Return richest available HTML/text payload from a feedparser entry."""
    contents = entry.get("content")
    if isinstance(contents, list) and contents:
        best = max(contents, key=lambda c: len(str(c.get("value", ""))))
        if best.get("value"):
            return str(best["value"])
    summary_detail = entry.get("summary_detail")
    if isinstance(summary_detail, dict) and summary_detail.get("value"):
        return str(summary_detail["value"])
    return str(entry.get("summary") or entry.get("description") or entry.get("media_description") or "")


async def extract_arxiv_pdf_text(
    client: httpx.AsyncClient,
    arxiv_url: str,
    max_pages: int = 2,
) -> str:
    """Download arXiv PDF and extract first 2 pages using PyMuPDF if available."""
    if fitz is None:
        return ""

    match = ARXIV_ID_RE.search(arxiv_url)
    if not match:
        return ""

    pdf_url = f"https://arxiv.org/pdf/{match.group(1)}.pdf"
    try:
        pdf_bytes, _, _ = await safe_fetch_bytes(
            client,
            pdf_url,
            max_bytes=6_000_000,
            timeout=15.0,
        )
    except (HttpFetchError, SecurityError, httpx.HTTPError):
        return ""

    def _parse_pdf(data: bytes) -> str:
        doc = fitz.open(stream=data, filetype="pdf")
        try:
            pages = [doc[i].get_text("text") for i in range(min(max_pages, len(doc)))]
            return "\n\n".join(pages)
        finally:
            doc.close()

    try:
        raw_text = await asyncio.to_thread(_parse_pdf, pdf_bytes)
        return clean_text(raw_text)
    except Exception:
        return ""


def _strip_github_readme_noise(raw_text: str) -> str:
    """Strip Markdown badges, shield/mailto links, README navbar clutter, HTML comments, and external PII."""
    text = raw_text or ""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"<img[^>]*>", " ", text, flags=re.I)
    text = re.sub(r"<a\b[^>]*href=[\"']mailto:[^\"']*[\"'][^>]*>.*?</a>", " ", text, flags=re.I | re.S)
    text = re.sub(r"\[[^\]]*\]\(mailto:[^)]+\)", " ", text, flags=re.I)
    text = re.sub(r"https?://(?:img\.shields\.io|badges?\.[a-z0-9.-]+|badge\.fury\.io)\S*", " ", text, flags=re.I)
    # Strip README inline middot navbar rows (e.g. 'Install · Quickstart · Features · Models · CLI')
    text = re.sub(
        r"(?:\b[A-Za-z0-9_-]{2,20}\s*[·•|]\s*){3,}\b[A-Za-z0-9_-]{2,20}\b",
        " ",
        text,
    )
    cleaned = clean_text(text)
    if len(cleaned) <= MAX_WEB_EXTRACT_CHARS:
        return cleaned
    return preserve_complete_sentences(cleaned, max_chars=MAX_WEB_EXTRACT_CHARS, ensure_terminal_punct=False)


async def extract_github_readme(
    client: httpx.AsyncClient,
    repo_url: str,
    *,
    github_token: Optional[str] = None,
    max_chars: int = MAX_WEB_EXTRACT_CHARS,
) -> str:
    """Fetch raw README.md from GitHub repo (HEAD -> main -> master -> API) and strip badge clutter."""
    match = GITHUB_REPO_RE.search(repo_url or "")
    if not match:
        return ""
    slug = match.group(1).removesuffix(".git").rstrip("/")
    parts = slug.split("/")
    if len(parts) != 2:
        return ""
    for branch in ("HEAD", "main", "master"):
        raw_url = f"https://raw.githubusercontent.com/{slug}/{branch}/README.md"
        try:
            text, _ = await safe_fetch_text(client, raw_url, max_bytes=400_000, timeout=8.0)
            cleaned = _strip_github_readme_noise(text)
            if len(cleaned) > 120:
                return cleaned[:max_chars] if len(cleaned) <= max_chars else preserve_complete_sentences(
                    cleaned, max_chars=max_chars, ensure_terminal_punct=False
                )
        except (HttpFetchError, SecurityError, httpx.HTTPError, asyncio.TimeoutError):
            continue

    api_headers: Dict[str, str] = {
        "Accept": "application/vnd.github.raw+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if github_token:
        api_headers["Authorization"] = f"Bearer {github_token}"
    try:
        text, _ = await safe_fetch_text(
            client,
            f"https://api.github.com/repos/{slug}/readme",
            max_bytes=400_000,
            headers=api_headers,
            timeout=8.0,
        )
        cleaned = _strip_github_readme_noise(text)
        if len(cleaned) > 120:
            return cleaned[:max_chars] if len(cleaned) <= max_chars else preserve_complete_sentences(
                cleaned, max_chars=max_chars, ensure_terminal_punct=False
            )
    except (HttpFetchError, SecurityError, httpx.HTTPError, asyncio.TimeoutError):
        pass
    return ""


async def decode_google_news_urls(
    items: List[NewsItem],
    *,
    decoder_fn: Optional[Any] = None,
    per_item_timeout: float = 6.0,
    total_budget_seconds: float = 35.0,
    chunk_size: int = 6,
) -> int:
    """Resolve Google News redirect links in chunks so partial successes never fail to a single timeout."""
    import time

    fn = decoder_fn or gnews_decoder_async
    if fn is None or not items:
        return 0

    gn_items = [
        item
        for item in items
        if "news.google.com/" in (item.url or "").lower()
        and "/articles/" in (item.url or "").lower()
    ]
    if not gn_items:
        return 0

    decoded_count = 0
    deadline = time.monotonic() + total_budget_seconds
    safe_chunk = max(1, chunk_size)

    for start in range(0, len(gn_items), safe_chunk):
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            break
        batch_items = gn_items[start : start + safe_chunk]
        raw_urls = [it.url for it in batch_items]
        try:
            results = await asyncio.wait_for(
                fn(raw_urls, timeout=per_item_timeout, concurrency=min(6, len(raw_urls))),
                timeout=min(15.0, remaining),
            )
        except Exception:
            continue

        if isinstance(results, dict):
            results = [results]
        if not isinstance(results, list):
            continue

        for item, res in zip(batch_items, results):
            if not isinstance(res, dict) or not res.get("success"):
                continue
            candidate = str(res.get("decoded_url") or "").strip()
            if not candidate or not candidate.lower().startswith(("http://", "https://")):
                continue
            ok, _ = await is_safe_url(candidate)
            if not ok:
                continue
            item.url = candidate
            dom = extract_domain(candidate)
            if dom:
                item.metadata["publisher_domain"] = dom
            if item.primary_research_url and "news.google.com/" in item.primary_research_url.lower():
                item.primary_research_url = candidate
            decoded_count += 1

    return decoded_count


async def extract_arxiv_html_text(
    client: httpx.AsyncClient,
    arxiv_url: str,
    max_chars: int = MAX_ARXIV_EXTRACT_CHARS,
) -> str:
    """Best-effort SSRF-guarded fetch of arXiv HTML Introduction & Results/Conclusion (never downloads PDF)."""
    match = ARXIV_ID_RE.search(arxiv_url or "")
    if not match:
        return ""

    html_url = f"https://arxiv.org/html/{match.group(1)}"
    try:
        html_text, _ = await safe_fetch_text(client, html_url, max_bytes=800_000, timeout=8.0)
    except (HttpFetchError, SecurityError, httpx.HTTPError, asyncio.TimeoutError):
        return ""

    if not html_text:
        return ""

    soup = BeautifulSoup(html_text, "lxml")
    for noise in soup(["nav", "header", "footer", "aside", "script", "style", "noscript", "math"]):
        noise.decompose()

    target_section_re = re.compile(
        r"\b(?:introduction|experiments?|evaluation|results?|findings|conclusion|discussion|limitations)\b",
        re.I,
    )
    skip_section_re = re.compile(r"\b(?:references|bibliography|acknowledg|appendix)\b", re.I)

    key_blocks: List[str] = []
    fallback_paras: List[str] = []

    for section in soup.find_all(["section", "div"]):
        cls = " ".join(section.get("class") or [])
        if "ltx_bibliography" in cls or "ltx_appendix" in cls:
            continue
        heading = section.find(["h1", "h2", "h3", "h4"], recursive=False)
        h_txt = clean_text(heading.get_text(" ", strip=True)) if heading else ""
        if h_txt and skip_section_re.search(h_txt):
            continue
        if h_txt and target_section_re.search(h_txt):
            paras = [
                clean_text(p.get_text(" ", strip=True))
                for p in section.find_all("p", limit=6)
            ]
            useful = [p for p in paras if len(p) >= 40]
            if useful:
                key_blocks.append(f"{h_txt}: " + " ".join(useful))

    if not key_blocks:
        for p_el in soup.find_all("p", limit=24):
            p_txt = clean_text(p_el.get_text(" ", strip=True))
            if len(p_txt) >= 50:
                fallback_paras.append(p_txt)

    combined = "\n\n".join(key_blocks if key_blocks else fallback_paras).strip()
    if not combined:
        return ""
    if len(combined) <= max_chars:
        return sanitize_untrusted_text(combined)
    return preserve_complete_sentences(combined, max_chars=max_chars, ensure_terminal_punct=False)


def _extract_jsonld_article_body(soup: BeautifulSoup) -> str:
    """Extract longest clean articleBody or description from JSON-LD structured data."""
    import json

    best = ""

    def _walk(node: Any) -> None:
        nonlocal best
        if isinstance(node, list):
            for child in node:
                _walk(child)
        elif isinstance(node, dict):
            for key in ("articleBody", "text", "description"):
                val = node.get(key)
                if isinstance(val, str):
                    cand = clean_text(val)
                    if len(cand) > len(best):
                        best = cand
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _walk(v)

    for script_tag in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        raw_json = script_tag.string or script_tag.get_text() or ""
        if not raw_json.strip():
            continue
        try:
            parsed = json.loads(raw_json)
        except (ValueError, TypeError):
            continue
        _walk(parsed)
    return best


async def extract_web_article_text(
    client: httpx.AsyncClient,
    url: str,
    max_chars: int = MAX_WEB_EXTRACT_CHARS,
    *,
    timeout: float = 8.0,
) -> str:
    """Extract clean article prose (<=4000 chars): <article>/<p> -> JSON-LD articleBody -> <meta description>."""
    try:
        html_text, _ = await safe_fetch_text(client, url, max_bytes=1_500_000, timeout=timeout)
    except (HttpFetchError, SecurityError, httpx.HTTPError, asyncio.TimeoutError):
        return ""

    if not html_text:
        return ""

    soup = BeautifulSoup(html_text, "lxml")

    # Capture meta/og descriptions & JSON-LD articleBody BEFORE decomposing tags
    meta_desc = ""
    for attrs in (
        {"name": re.compile(r"^description$", re.I)},
        {"property": re.compile(r"^og:description$", re.I)},
    ):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            cand = clean_text(str(tag["content"]))
            if len(cand) > len(meta_desc):
                meta_desc = cand

    jsonld_body = _extract_jsonld_article_body(soup)

    for noise in soup(["nav", "header", "footer", "aside", "script", "style", "noscript", "form", "button"]):
        noise.decompose()

    target = soup.find("article") or soup.find("main") or soup.body or soup
    extracted = ""

    # 1. Explicit <article>/<main> paragraph extraction (handles modern blogs, news sites, HF blog)
    if "huggingface.co/blog/" in url or "Back to Articles" in html_text[:4000]:
        prose_paras: List[str] = []
        for p_el in target.find_all("p"):
            p_txt = clean_text(p_el.get_text(" ", strip=True))
            if not p_txt or len(p_txt) < 45:
                continue
            if p_txt.startswith(("Back to Articles", "Published ", "Upvote", "Follow ")):
                continue
            if p_txt.count("|") >= 2 and len(p_txt) < 120:
                continue
            prose_paras.append(p_txt)
        joined_prose = "\n\n".join(prose_paras).strip()
        if len(joined_prose) >= 120:
            extracted = sanitize_untrusted_text(joined_prose)
    else:
        art_container = soup.find("article") or soup.find("main")
        if art_container is not None:
            prose_paras = [
                clean_text(p_el.get_text(" ", strip=True))
                for p_el in art_container.find_all("p")
            ]
            useful_paras = [
                p
                for p in prose_paras
                if len(p) >= 45
                and not p.lower().startswith(("subscribe to ", "sign up ", "advertisement", "cookie "))
            ]
            joined_prose = "\n\n".join(useful_paras).strip()
            if len(joined_prose) >= 180:
                extracted = sanitize_untrusted_text(joined_prose)

    # 2. Readability extraction if paragraph extraction didn't capture full body
    if len(extracted) < 250 and ReadabilityDocument is not None:
        try:
            doc = ReadabilityDocument(html_text)
            summary_html = doc.summary(html_partial=True)
            cleaned = clean_html(summary_html)
            if len(cleaned) > len(extracted) and not cleaned.startswith("Back to Articles"):
                extracted = cleaned
        except Exception:
            pass

    # 3. JSON-LD articleBody when richer than DOM extraction
    if len(jsonld_body) >= 90 and (len(jsonld_body) > len(extracted) + 40 or len(extracted) < 180):
        extracted = jsonld_body

    # 4. Remaining container fallback
    if not extracted:
        body_fallback = clean_html(str(target))
        if len(body_fallback) >= 120 or len(body_fallback) >= len(meta_desc):
            extracted = body_fallback

    # 5. <meta description> / og:description fallback
    if len(extracted) < 120 and len(meta_desc) > len(extracted):
        extracted = meta_desc
    elif extracted and meta_desc and meta_desc[:60].lower() not in extracted.lower() and len(extracted) < 250:
        extracted = sanitize_untrusted_text(f"{meta_desc}\n\n{extracted}")

    if not extracted:
        return ""
    if len(extracted) <= max_chars:
        return sanitize_untrusted_text(extracted)
    return preserve_complete_sentences(extracted, max_chars=max_chars, ensure_terminal_punct=False)


async def _enrich_item_full_text(
    client: httpx.AsyncClient,
    item: NewsItem,
    sem: asyncio.Semaphore,
    *,
    telemetry: Optional[FetchTelemetry] = None,
    github_token: Optional[str] = None,
) -> None:
    """Populate richer full_content (up to 4000 chars) without multi-MB arXiv PDF downloads."""
    async with sem:
        target_url = item.primary_research_url or item.url
        if "youtube.com" in target_url or "youtu.be" in target_url:
            return
        collector = str(item.metadata.get("collector", ""))
        enriched = ""
        title_only = is_sparse_or_title_only_item(item)
        teaser_cutoff = is_teaser_cutoff(item.full_content or "")
        short_rss = len(clean_text(item.full_content or "")) < 400 or teaser_cutoff
        parsed_target = urlparse(target_url)
        host = parsed_target.netloc.lower()
        is_allowed_web_host = (
            (host not in AGGREGATOR_DOMAINS)
            or (host == "huggingface.co" and parsed_target.path.startswith("/blog/"))
            or (host == "alphasignal.ai" and bool(parsed_target.path.strip("/")))
        )

        if ARXIV_ID_RE.search(target_url):
            base_abstract = sanitize_untrusted_text(item.full_content or "")
            room = max(400, MAX_ARXIV_EXTRACT_CHARS - len(base_abstract) - 4)
            html_excerpt = await extract_arxiv_html_text(client, target_url, max_chars=room)
            if html_excerpt:
                if base_abstract and not title_only:
                    item.full_content = sanitize_untrusted_text(f"{base_abstract}\n\n{html_excerpt}")
                else:
                    item.full_content = html_excerpt
                if len(item.full_content) > MAX_ARXIV_EXTRACT_CHARS:
                    item.full_content = preserve_complete_sentences(
                        item.full_content, max_chars=MAX_ARXIV_EXTRACT_CHARS, ensure_terminal_punct=False
                    )
                item.short_overview = extract_clean_overview(item.full_content, fallback=item.title)
                if telemetry is not None:
                    telemetry.rss_backfilled_count += 1
            return

        # GitHub Trending repos OR sparse links to GitHub repositories (never replace release/PR notes with repo README)
        is_gh_release_or_pr = collector in {"github_releases", "github_releases_atom", "github_prs"}
        repo_match_url = (
            item.url
            if collector == "github_trending"
            else (target_url if GITHUB_REPO_RE.search(target_url) else "")
        )
        if (
            not is_gh_release_or_pr
            and repo_match_url
            and (
                (collector == "github_trending" and not item.metadata.get("readme_hydrated"))
                or (title_only or len(item.full_content) < 400)
            )
        ):
            readme = await extract_github_readme(client, repo_match_url, github_token=github_token)
            if readme and len(readme) > 120:
                item.metadata["readme_hydrated"] = True
                if telemetry is not None:
                    telemetry.github_readme_fetched_count += 1
                header_ctx = (item.full_content or "").strip()
                if collector == "github_trending" and header_ctx:
                    enriched = f"{header_ctx}\n\n{readme}"
                else:
                    enriched = readme

        elif (title_only or short_rss) and is_allowed_web_host:
            web_text = await extract_web_article_text(
                client, target_url, max_chars=MAX_WEB_EXTRACT_CHARS, timeout=8.0
            )
            if web_text and len(web_text) >= 80 and (
                title_only or teaser_cutoff or len(web_text) > len(item.full_content) + 40
            ):
                enriched = web_text
                item.metadata["rss_backfilled"] = True
                if telemetry is not None:
                    telemetry.rss_backfilled_count += 1

        if enriched:
            if item.full_content and not title_only and not teaser_cutoff and item.full_content not in enriched and enriched not in item.full_content:
                combined = sanitize_untrusted_text(f"{item.full_content}\n\n{enriched}")
            else:
                combined = sanitize_untrusted_text(enriched)
            if len(combined) > MAX_WEB_EXTRACT_CHARS:
                combined = preserve_complete_sentences(
                    combined, max_chars=MAX_WEB_EXTRACT_CHARS, ensure_terminal_punct=False
                )
            item.full_content = combined
            item.short_overview = extract_clean_overview(item.full_content, fallback=item.title)


def _select_filter_keywords(category: str, filters_cfg: Dict[str, Any]) -> List[str]:
    if category == BUCKET_INDIA_AI:
        return list(filters_cfg.get("india_ai_keywords") or [])
    if category == BUCKET_SECURITY_POLICY:
        return list(filters_cfg.get("security_policy_keywords") or [])
    if category == BUCKET_TOOLS_WORKFLOWS:
        return list(filters_cfg.get("tools_ai_keywords") or [])
    return list(filters_cfg.get("ai_general_keywords") or [])


async def collect_rss_feed(
    client: httpx.AsyncClient,
    feed_cfg: Dict[str, Any],
    *,
    now: datetime,
    lookback_hours: int,
    filters_cfg: Dict[str, Any],
    telemetry: FetchTelemetry,
    sem: asyncio.Semaphore,
) -> List[NewsItem]:
    """Collect and filter items from a single RSS or Atom feed."""
    name = str(feed_cfg["name"])
    url = str(feed_cfg["url"])
    category = str(feed_cfg["category"])
    tier = int(feed_cfg.get("tier", 2))
    limit = int(feed_cfg.get("limit", 10))
    require_ai_filter = bool(feed_cfg.get("require_ai_filter", False))
    optional_mode = bool(feed_cfg.get("optional_best_effort", False))

    telemetry.sources_attempted += 1
    async with sem:
        try:
            raw_xml, _ = await safe_fetch_text(client, url, max_bytes=5_000_000)
        except HttpFetchError as exc:
            _record_source_failure(
                telemetry,
                name=name,
                url=url,
                category=category,
                status_code=exc.status_code,
                reason=str(exc) or type(exc).__name__,
                optional_best_effort=optional_mode,
            )
            return []
        except (SecurityError, httpx.HTTPError, ValueError) as exc:
            _record_source_failure(
                telemetry,
                name=name,
                url=url,
                category=category,
                status_code=None,
                reason=str(exc) or type(exc).__name__,
                optional_best_effort=optional_mode,
            )
            return []

    parsed = await asyncio.to_thread(feedparser.parse, raw_xml)
    if getattr(parsed, "bozo", False) and not getattr(parsed, "entries", None):
        _record_source_failure(
            telemetry,
            name=name,
            url=url,
            category=category,
            status_code=None,
            reason=f"Feed parse error: {getattr(parsed, 'bozo_exception', 'malformed XML')}",
            optional_best_effort=optional_mode,
        )
        return []

    _record_source_ok(
        telemetry,
        name=name,
        url=url,
        category=category,
        optional_best_effort=optional_mode,
    )
    items: List[NewsItem] = []
    kws = _select_filter_keywords(category, filters_cfg)

    for entry in (parsed.entries or [])[: limit * 3]:
        telemetry.raw_candidates += 1
        published_at = parse_published_at(
            entry.get("published") or entry.get("updated") or entry.get("created"),
            entry.get("published_parsed") or entry.get("updated_parsed"),
        )
        if not is_within_48h(published_at, now=now, lookback_hours=lookback_hours):
            telemetry.filtered_old += 1
            continue

        title = clean_text(str(entry.get("title") or ""))
        link = str(entry.get("link") or "").strip()
        if not title or not link:
            continue

        raw_html = _extract_entry_html(entry)
        cleaned_body = clean_text(raw_html) or title
        author = clean_text(str(entry.get("author") or ""))

        if (
            is_sponsored_item(title, author, cleaned_body)
            or is_corporate_pr_fluff(title, link, cleaned_body)
            or is_non_ai_security_story(title, cleaned_body, category)
        ):
            telemetry.filtered_relevance += 1
            continue

        if require_ai_filter:
            matched = (
                matches_lead_relevance(title, cleaned_body, kws)
                if category in {BUCKET_INDIA_AI, BUCKET_GLOBAL_LABS, BUCKET_SECURITY_POLICY}
                else matches_keywords(f"{title} {cleaned_body[:600]}", kws)
            )
            if not matched:
                telemetry.filtered_relevance += 1
                continue

        entry_links = [
            str(lnk.get("href", ""))
            for lnk in (entry.get("links") or [])
            if isinstance(lnk, dict)
        ]
        primary_url = extract_primary_research_url(link, raw_html, entry_links)
        if category == BUCKET_RESEARCH_PAPERS and ARXIV_ID_RE.search(link):
            primary_url = link

        source_id = str(entry.get("id") or entry.get("guid") or link)
        author = clean_text(str(entry.get("author") or ""))
        item_source = name
        item_meta: Dict[str, Any] = {"collector": "rss"}
        pub_name = ""

        # Preserve real outlet identity & domain behind Google News aggregator links
        if urlparse(url).netloc.lower() == "news.google.com":
            pub_src = entry.get("source")
            pub_domain = ""
            if isinstance(pub_src, dict):
                pub_name = clean_text(str(pub_src.get("title") or ""))
                pub_domain = extract_domain(str(pub_src.get("href") or ""))
            if not pub_name and " - " in title:
                pub_name = title.rsplit(" - ", 1)[-1].strip()
            if pub_name:
                item_source = f"{name} ({pub_name})"
                if not pub_domain:
                    pub_domain = pub_name.lower().replace(" ", "")
                item_meta["publisher_domain"] = pub_domain

        title = strip_publisher_title_suffix(title, pub_name=pub_name or name) or title
        overview = extract_clean_overview(cleaned_body, fallback=title)

        effective_category = category
        if effective_category == BUCKET_INDIA_AI and not has_india_ai_content(title, cleaned_body, link):
            effective_category = BUCKET_GLOBAL_LABS
            item_meta["routed_from"] = BUCKET_INDIA_AI

        items.append(
            NewsItem(
                title=title,
                url=link,
                primary_research_url=primary_url,
                published_at=published_at,  # type: ignore[arg-type]
                source=item_source,
                category=effective_category,
                tier=tier,
                short_overview=overview,
                full_content=cleaned_body,
                source_id=source_id,
                author=author,
                metadata=item_meta,
            )
        )
        if len(items) >= limit:
            break

    return items


async def collect_youtube_channels(
    client: httpx.AsyncClient,
    cfg: Dict[str, Any],
    *,
    now: datetime,
    lookback_hours: int,
    telemetry: FetchTelemetry,
    sem: asyncio.Semaphore,
) -> List[NewsItem]:
    """Collect recent AI videos from curated YouTube Atom feeds (strict 48h, capped per channel)."""
    if not cfg.get("enabled", True):
        return []

    default_category = str(cfg.get("category", BUCKET_RESEARCH_PAPERS))
    max_per_channel = int(cfg.get("max_per_channel", 3))
    items: List[NewsItem] = []

    for ch in cfg.get("channels") or []:
        ch_name = str(ch["name"])
        ch_id = str(ch["channel_id"]).strip()
        tier = int(ch.get("tier", 2))
        url = f"https://www.youtube.com/feeds/videos.xml?channel_id={ch_id}"

        telemetry.sources_attempted += 1
        async with sem:
            try:
                raw_xml, _ = await safe_fetch_text(client, url, max_bytes=2_000_000)
            except HttpFetchError as exc:
                _record_source_failure(
                    telemetry,
                    name=f"YouTube ({ch_name})",
                    url=url,
                    category=default_category,
                    status_code=exc.status_code,
                    reason=str(exc) or type(exc).__name__,
                )
                continue
            except (SecurityError, httpx.HTTPError, ValueError) as exc:
                _record_source_failure(
                    telemetry,
                    name=f"YouTube ({ch_name})",
                    url=url,
                    category=default_category,
                    status_code=None,
                    reason=str(exc) or type(exc).__name__,
                )
                continue

        parsed = await asyncio.to_thread(feedparser.parse, raw_xml)
        _record_source_ok(telemetry, name=f"YouTube ({ch_name})", url=url, category=default_category)

        ch_count = 0
        for entry in (parsed.entries or [])[:10]:
            telemetry.raw_candidates += 1
            pub = parse_published_at(
                entry.get("published") or entry.get("updated"),
                entry.get("published_parsed") or entry.get("updated_parsed"),
            )
            if not is_within_48h(pub, now=now, lookback_hours=lookback_hours):
                telemetry.filtered_old += 1
                continue

            title = clean_text(str(entry.get("title") or ""))
            link = str(entry.get("link") or "").strip()
            if not title or not link:
                continue

            desc_raw = str(entry.get("summary") or entry.get("media_description") or "")
            cleaned_body = clean_text(desc_raw) or f"Video by {ch_name}: {title}"
            if is_sponsored_item(title, ch_name, cleaned_body):
                telemetry.filtered_relevance += 1
                continue
            primary_url = extract_primary_research_url(link, desc_raw)
            video_id = str(entry.get("yt_videoid") or entry.get("id") or link)

            items.append(
                NewsItem(
                    title=f"{title} ({ch_name})",
                    url=link,
                    primary_research_url=primary_url,
                    published_at=pub,  # type: ignore[arg-type]
                    source=f"YouTube ({ch_name})",
                    category=default_category,
                    tier=tier,
                    short_overview=extract_clean_overview(cleaned_body, fallback=title),
                    full_content=cleaned_body,
                    source_id=f"yt:{video_id}",
                    author=ch_name,
                    metadata={"collector": "youtube", "channel_id": ch_id},
                )
            )
            ch_count += 1
            if ch_count >= max_per_channel:
                break

    return items


async def collect_hf_daily_papers(
    client: httpx.AsyncClient,
    cfg: Dict[str, Any],
    *,
    now: datetime,
    lookback_hours: int,
    telemetry: FetchTelemetry,
    sem: asyncio.Semaphore,
) -> List[NewsItem]:
    """Collect recent Hugging Face Daily Papers."""
    if not cfg.get("enabled", True):
        return []

    url = str(cfg["url"])
    category = str(cfg.get("category", BUCKET_RESEARCH_PAPERS))
    tier = int(cfg.get("tier", 1))
    limit = int(cfg.get("limit", 10))

    telemetry.sources_attempted += 1
    async with sem:
        try:
            payload = await safe_fetch_json(client, url)
        except HttpFetchError as exc:
            _record_source_failure(
                telemetry,
                name="Hugging Face Daily Papers",
                url=url,
                category=category,
                status_code=exc.status_code,
                reason=str(exc) or type(exc).__name__,
            )
            return []
        except (SecurityError, httpx.HTTPError, ValueError) as exc:
            _record_source_failure(
                telemetry,
                name="Hugging Face Daily Papers",
                url=url,
                category=category,
                status_code=None,
                reason=str(exc) or type(exc).__name__,
            )
            return []

    if not isinstance(payload, list):
        _record_source_failure(
            telemetry,
            name="Hugging Face Daily Papers",
            url=url,
            category=category,
            status_code=None,
            reason="Unexpected JSON structure",
        )
        return []

    _record_source_ok(telemetry, name="Hugging Face Daily Papers", url=url, category=category)
    items: List[NewsItem] = []

    for row in payload:
        telemetry.raw_candidates += 1
        paper = row.get("paper") if isinstance(row, dict) else None
        if not isinstance(paper, dict):
            continue

        orig_pub = parse_published_at(row.get("publishedAt") or paper.get("publishedAt"))
        featured_at = parse_published_at(
            paper.get("submittedOnDailyAt") or row.get("submittedOnDailyAt")
        )
        if is_within_48h(orig_pub, now=now, lookback_hours=lookback_hours):
            published_at = orig_pub
        elif is_within_48h(featured_at, now=now, lookback_hours=lookback_hours) and (
            orig_pub is None or is_within_48h(orig_pub, now=now, lookback_hours=MAX_HF_PAPER_AGE_HOURS)
        ):
            published_at = featured_at
        else:
            telemetry.filtered_old += 1
            continue

        paper_id = str(paper.get("id") or "").strip()
        title = clean_text(str(paper.get("title") or row.get("title") or ""))
        summary = clean_text(str(paper.get("summary") or row.get("summary") or ""))
        if not paper_id or not title:
            continue

        hf_url = f"https://huggingface.co/papers/{paper_id}"
        arxiv_url = f"https://arxiv.org/abs/{paper_id}"
        upvotes = int(paper.get("upvotes") or 0)
        authors_list = [
            str(a.get("name", "")).strip()
            for a in (paper.get("authors") or [])[:5]
            if isinstance(a, dict) and a.get("name")
        ]
        author_str = ", ".join(authors_list)
        if is_sponsored_item(title, author_str, summary):
            telemetry.filtered_relevance += 1
            continue

        items.append(
            NewsItem(
                title=title,
                url=hf_url,
                primary_research_url=arxiv_url,
                published_at=published_at,  # type: ignore[arg-type]
                source="Hugging Face Daily Papers",
                category=category,
                tier=tier,
                short_overview=extract_clean_overview(summary, fallback=title),
                full_content=summary or title,
                source_id=f"hf:{paper_id}",
                author=", ".join(authors_list),
                metadata={"collector": "hf_papers", "upvotes": upvotes},
            )
        )

    items.sort(
        key=lambda x: (int(x.metadata.get("upvotes", 0)), x.published_at.timestamp()),
        reverse=True,
    )
    return items[:limit]


async def collect_github_trending(
    client: httpx.AsyncClient,
    cfg: Dict[str, Any],
    *,
    now: datetime,
    tools_keywords: List[str],
    telemetry: FetchTelemetry,
    sem: asyncio.Semaphore,
) -> List[NewsItem]:
    """Scrape GitHub daily trending repositories cleanly filtered to AI/builder tooling."""
    if not cfg.get("enabled", True):
        return []

    languages = list(cfg.get("languages") or ["", "python", "typescript", "rust"])
    since = str(cfg.get("since", "daily"))
    category = str(cfg.get("category", BUCKET_TOOLS_WORKFLOWS))
    tier = int(cfg.get("tier", 2))
    require_ai = bool(cfg.get("require_ai_filter", True))

    seen_repos: set[str] = set()
    items: List[NewsItem] = []

    for lang in languages:
        url = f"https://github.com/trending/{lang}?since={since}" if lang else f"https://github.com/trending?since={since}"
        label = f"GitHub Trending ({lang or 'all'})"
        telemetry.sources_attempted += 1
        async with sem:
            try:
                html_text, _ = await safe_fetch_text(client, url, headers={"Accept": "text/html"})
            except HttpFetchError as exc:
                _record_source_failure(
                    telemetry,
                    name=label,
                    url=url,
                    category=category,
                    status_code=exc.status_code,
                    reason=str(exc) or type(exc).__name__,
                )
                continue
            except (SecurityError, httpx.HTTPError, ValueError) as exc:
                _record_source_failure(
                    telemetry,
                    name=label,
                    url=url,
                    category=category,
                    status_code=None,
                    reason=str(exc) or type(exc).__name__,
                )
                continue

        _record_source_ok(telemetry, name=label, url=url, category=category)
        soup = BeautifulSoup(html_text, "lxml")
        for row in soup.select("article.Box-row")[:15]:
            telemetry.raw_candidates += 1
            heading = row.select_one("h2 a")
            if not heading or not heading.get("href"):
                continue

            repo_slug = "/".join(part.strip() for part in str(heading["href"]).strip("/").split("/")[:2])
            if not repo_slug or repo_slug in seen_repos:
                continue

            desc_el = row.select_one("p")
            description = clean_text(desc_el.get_text(" ", strip=True)) if desc_el else ""
            lang_el = row.select_one("[itemprop='programmingLanguage']")
            prog_lang = clean_text(lang_el.get_text(" ", strip=True)) if lang_el else (lang or "Multi")

            if is_sponsored_item(repo_slug, "", description):
                telemetry.filtered_relevance += 1
                continue
            if require_ai and not matches_keywords(f"{repo_slug} {description}", tools_keywords):
                telemetry.filtered_relevance += 1
                continue

            seen_repos.add(repo_slug)
            repo_url = f"https://github.com/{repo_slug}"
            stars_today_el = row.select_one("span.d-inline-block.float-sm-right")
            stars_today_raw = clean_text(stars_today_el.get_text(" ", strip=True)) if stars_today_el else ""
            stars_today_int = _parse_star_number(stars_today_raw)
            stars_link_el = row.select_one('a[href$="/stargazers"]')
            total_stars_raw = clean_text(stars_link_el.get_text(" ", strip=True)) if stars_link_el else ""
            total_stars_int = _parse_star_number(total_stars_raw)

            stat_bits = [f"Language: {prog_lang}"]
            if total_stars_int > 0:
                stat_bits.append(f"{total_stars_int:,} total stars")
            if stars_today_raw:
                stat_bits.append(stars_today_raw)
            full_desc = f"{description}\n\n{' | '.join(stat_bits)}".strip()

            items.append(
                NewsItem(
                    title=f"{repo_slug} — {truncate_on_word_boundary(description, 80)}" if description else repo_slug,
                    url=repo_url,
                    primary_research_url=repo_url,
                    published_at=now,
                    source="GitHub Trending",
                    category=category,
                    tier=tier,
                    short_overview=extract_clean_overview(description or f"Trending {prog_lang} repository {repo_slug}"),
                    full_content=full_desc or repo_slug,
                    source_id=f"gh-trending:{repo_slug}:{now.strftime('%Y-%m-%d')}",
                    metadata={
                        "collector": "github_trending",
                        "language": prog_lang,
                        "stars_today": stars_today_int,
                        "total_stars": total_stars_int,
                    },
                )
            )

    return items


async def _fetch_single_repo_releases(
    client: httpx.AsyncClient,
    repo: str,
    *,
    category: str,
    tier: int,
    now: datetime,
    lookback_hours: int,
    trivial_keywords: List[str],
    github_token: Optional[str],
    telemetry: FetchTelemetry,
    sem: asyncio.Semaphore,
) -> List[NewsItem]:
    """Fetch releases for one tracked repo via GH API (if token) or Atom feed fallback."""
    telemetry.sources_attempted += 1
    api_url = f"https://api.github.com/repos/{repo}/releases?per_page=5"
    atom_url = f"https://github.com/{repo}/releases.atom"
    items: List[NewsItem] = []

    if github_token:
        async with sem:
            try:
                data = await safe_fetch_json(
                    client,
                    api_url,
                    headers={
                        "Authorization": f"Bearer {github_token}",
                        "X-GitHub-Api-Version": "2022-11-28",
                    },
                )
                _record_source_ok(
                    telemetry,
                    name=f"GitHub Releases ({repo})",
                    url=api_url,
                    category=category,
                )
                if isinstance(data, list):
                    for rel in data:
                        telemetry.raw_candidates += 1
                        if rel.get("draft") or rel.get("prerelease"):
                            continue
                        pub = parse_published_at(rel.get("published_at") or rel.get("created_at"))
                        if not is_within_48h(pub, now=now, lookback_hours=lookback_hours):
                            telemetry.filtered_old += 1
                            continue
                        tag = unquote(str(rel.get("tag_name") or "").strip())
                        rel_name = clean_text(str(rel.get("name") or tag))
                        full_rel_title = f"{repo} {rel_name}" if repo not in rel_name else rel_name
                        body = clean_text(str(rel.get("body") or ""))
                        if is_sponsored_item(full_rel_title, "", body) or is_trivial_patch_release(
                            full_rel_title, tag, body, trivial_keywords
                        ):
                            telemetry.filtered_trivial_patch += 1
                            continue
                        html_url = str(rel.get("html_url") or f"https://github.com/{repo}/releases")
                        full_text = body or f"{repo} released {rel_name}."
                        items.append(
                            NewsItem(
                                title=f"{repo} {rel_name}" if repo not in rel_name else rel_name,
                                url=html_url,
                                primary_research_url=f"https://github.com/{repo}",
                                published_at=pub,  # type: ignore[arg-type]
                                source=f"GitHub Release ({repo})",
                                category=category,
                                tier=tier,
                                short_overview=extract_clean_overview(full_text, fallback=f"{repo} release {rel_name}"),
                                full_content=full_text,
                                source_id=f"gh-rel:{repo}:{tag or html_url}",
                                metadata={"collector": "github_releases", "tag": tag},
                            )
                        )
                return items
            except (HttpFetchError, SecurityError, httpx.HTTPError, ValueError):
                pass

    async with sem:
        try:
            atom_xml, _ = await safe_fetch_text(client, atom_url, max_bytes=5_000_000)
        except HttpFetchError as exc:
            _record_source_failure(
                telemetry,
                name=f"GitHub Releases ({repo})",
                url=atom_url,
                category=category,
                status_code=exc.status_code,
                reason=str(exc) or type(exc).__name__,
            )
            return []
        except (SecurityError, httpx.HTTPError, ValueError) as exc:
            _record_source_failure(
                telemetry,
                name=f"GitHub Releases ({repo})",
                url=atom_url,
                category=category,
                status_code=None,
                reason=str(exc) or type(exc).__name__,
            )
            return []

    parsed = await asyncio.to_thread(feedparser.parse, atom_xml)
    _record_source_ok(telemetry, name=f"GitHub Releases ({repo})", url=atom_url, category=category)

    for entry in (parsed.entries or [])[:5]:
        telemetry.raw_candidates += 1
        pub = parse_published_at(
            entry.get("updated") or entry.get("published"),
            entry.get("updated_parsed") or entry.get("published_parsed"),
        )
        if not is_within_48h(pub, now=now, lookback_hours=lookback_hours):
            telemetry.filtered_old += 1
            continue

        rel_name = clean_text(str(entry.get("title") or ""))
        link = str(entry.get("link") or f"https://github.com/{repo}/releases").strip()
        tag = unquote(link.rstrip("/").split("/")[-1])
        tag_low = tag.lower()
        if tag_low.startswith("trunk/") or re.search(r"(?:-alpha|-beta|-rc|(?:\d|\.)rc\d*|bleeding)", tag_low):
            continue

        full_rel_title = (
            f"{repo} {rel_name}"
            if repo.split("/")[-1].lower() not in rel_name.lower()
            else rel_name
        )
        body = clean_text(_extract_entry_html(entry))
        if is_sponsored_item(full_rel_title, "", body) or is_trivial_patch_release(
            full_rel_title, tag, body, trivial_keywords
        ):
            telemetry.filtered_trivial_patch += 1
            continue

        full_text = body or f"{repo} released {rel_name}."
        items.append(
            NewsItem(
                title=f"{repo} {rel_name}" if repo.split("/")[-1].lower() not in rel_name.lower() else rel_name,
                url=link,
                primary_research_url=f"https://github.com/{repo}",
                published_at=pub,  # type: ignore[arg-type]
                source=f"GitHub Release ({repo})",
                category=category,
                tier=tier,
                short_overview=extract_clean_overview(full_text, fallback=f"{repo} release {rel_name}"),
                full_content=full_text,
                source_id=f"gh-rel:{repo}:{tag or link}",
                metadata={"collector": "github_releases_atom", "tag": tag},
            )
        )

    return items


async def collect_github_merged_prs(
    client: httpx.AsyncClient,
    cfg: Dict[str, Any],
    *,
    now: datetime,
    lookback_hours: int,
    github_token: Optional[str],
    telemetry: FetchTelemetry,
    sem: asyncio.Semaphore,
) -> List[NewsItem]:
    """Collect substantive recently merged PRs (RFCs/perf/features) up to max_per_repo."""
    if not cfg.get("enabled", True):
        return []

    category = str(cfg.get("category", BUCKET_TOOLS_WORKFLOWS))
    tier = int(cfg.get("tier", 2))
    max_per_repo = int(cfg.get("max_per_repo", 5))
    headers: Dict[str, str] = {"X-GitHub-Api-Version": "2022-11-28"}
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    items: List[NewsItem] = []
    for repo in cfg.get("repos") or []:
        url = (
            f"https://api.github.com/repos/{repo}/pulls"
            "?state=closed&sort=updated&direction=desc&per_page=20"
        )
        telemetry.sources_attempted += 1
        async with sem:
            try:
                pulls = await safe_fetch_json(client, url, headers=headers)
            except HttpFetchError as exc:
                # Without token GitHub API may return 403 rate-limit; treat softly if unauthenticated
                is_soft = exc.status_code in {403, 429} and not github_token
                _record_source_failure(
                    telemetry,
                    name=f"GitHub PRs ({repo})",
                    url=url,
                    category=category,
                    status_code=exc.status_code,
                    reason=str(exc) or type(exc).__name__,
                    optional_best_effort=is_soft,
                )
                continue
            except (SecurityError, httpx.HTTPError, ValueError) as exc:
                _record_source_failure(
                    telemetry,
                    name=f"GitHub PRs ({repo})",
                    url=url,
                    category=category,
                    status_code=None,
                    reason=str(exc) or type(exc).__name__,
                )
                continue

        if not isinstance(pulls, list):
            _record_source_failure(
                telemetry,
                name=f"GitHub PRs ({repo})",
                url=url,
                category=category,
                status_code=None,
                reason="Unexpected PR JSON payload",
            )
            continue

        _record_source_ok(telemetry, name=f"GitHub PRs ({repo})", url=url, category=category)
        repo_count = 0
        for pr in pulls:
            telemetry.raw_candidates += 1
            merged_at = parse_published_at(pr.get("merged_at"))
            if merged_at is None or not is_within_48h(merged_at, now=now, lookback_hours=lookback_hours):
                continue

            pr_title = clean_text(str(pr.get("title") or ""))
            labels = [str(lbl.get("name", "")).lower() for lbl in (pr.get("labels") or []) if isinstance(lbl, dict)]
            if is_trivial_pr(pr_title, labels):
                telemetry.filtered_trivial_patch += 1
                continue

            pr_num = pr.get("number")
            html_url = str(pr.get("html_url") or "")
            body = clean_text(str(pr.get("body") or "")) or f"Merged PR #{pr_num} in {repo}: {pr_title}"

            items.append(
                NewsItem(
                    title=f"{repo} PR #{pr_num}: {pr_title}",
                    url=html_url,
                    primary_research_url=f"https://github.com/{repo}",
                    published_at=merged_at,
                    source=f"GitHub Merged PR ({repo})",
                    category=category,
                    tier=tier,
                    short_overview=extract_clean_overview(body, fallback=pr_title),
                    full_content=body,
                    source_id=f"gh-pr:{repo}:{pr_num}",
                    author=str((pr.get("user") or {}).get("login") or ""),
                    metadata={"collector": "github_prs", "number": pr_num},
                )
            )
            repo_count += 1
            if repo_count >= max_per_repo:
                break

    return items


async def collect_hacker_news(
    client: httpx.AsyncClient,
    cfg: Dict[str, Any],
    *,
    now: datetime,
    lookback_hours: int,
    tools_keywords: List[str],
    telemetry: FetchTelemetry,
    sem: asyncio.Semaphore,
) -> List[NewsItem]:
    """Collect Show HN and high-score AI/builder stories from HN Algolia API."""
    if not cfg.get("enabled", True):
        return []

    category = str(cfg.get("category", BUCKET_TOOLS_WORKFLOWS))
    tier = int(cfg.get("tier", 2))
    cutoff_ts = int((now - timedelta(hours=lookback_hours)).timestamp())
    items: List[NewsItem] = []

    for q_cfg in cfg.get("queries") or []:
        tag = str(q_cfg.get("tag", "story"))
        min_points = int(q_cfg.get("min_points", 30))
        hits_per_page = int(q_cfg.get("hits_per_page", 20))
        require_ai = bool(q_cfg.get("require_ai_filter", True))

        url = (
            "https://hn.algolia.com/api/v1/search_by_date"
            f"?tags={tag}&numericFilters=points%3E%3D{min_points},created_at_i%3E%3D{cutoff_ts}"
            f"&hitsPerPage={hits_per_page}"
        )
        label = f"Hacker News ({tag})"
        telemetry.sources_attempted += 1
        async with sem:
            try:
                data = await safe_fetch_json(client, url)
            except HttpFetchError as exc:
                _record_source_failure(
                    telemetry,
                    name=label,
                    url=url,
                    category=category,
                    status_code=exc.status_code,
                    reason=str(exc) or type(exc).__name__,
                )
                continue
            except (SecurityError, httpx.HTTPError, ValueError) as exc:
                _record_source_failure(
                    telemetry,
                    name=label,
                    url=url,
                    category=category,
                    status_code=None,
                    reason=str(exc) or type(exc).__name__,
                )
                continue

        _record_source_ok(telemetry, name=label, url=url, category=category)
        for hit in data.get("hits") or []:
            telemetry.raw_candidates += 1
            title = clean_text(str(hit.get("title") or ""))
            story_url = str(hit.get("url") or "").strip()
            object_id = str(hit.get("objectID") or "").strip()
            hn_discussion = f"https://news.ycombinator.com/item?id={object_id}" if object_id else ""
            link = story_url or hn_discussion
            if not title or not link:
                continue

            pub = parse_published_at(hit.get("created_at_i") or hit.get("created_at"))
            if not is_within_48h(pub, now=now, lookback_hours=lookback_hours):
                telemetry.filtered_old += 1
                continue

            story_text = clean_text(str(hit.get("story_text") or ""))
            hn_author = str(hit.get("author") or "")
            if is_sponsored_item(title, hn_author, story_text):
                telemetry.filtered_relevance += 1
                continue
            if require_ai and not matches_keywords(f"{title} {story_text} {story_url}", tools_keywords):
                telemetry.filtered_relevance += 1
                continue

            points = int(hit.get("points") or 0)
            comments = int(hit.get("num_comments") or 0)
            full_text = story_text or f"{title} ({points} points, {comments} comments on Hacker News)."
            primary_url = story_url if story_url else None

            items.append(
                NewsItem(
                    title=title,
                    url=link,
                    primary_research_url=primary_url or hn_discussion or None,
                    published_at=pub,  # type: ignore[arg-type]
                    source=label,
                    category=category,
                    tier=tier,
                    short_overview=extract_clean_overview(full_text, fallback=title),
                    full_content=full_text,
                    source_id=f"hn:{object_id}",
                    author=str(hit.get("author") or ""),
                    metadata={"collector": "hacker_news", "points": points, "comments": comments},
                )
            )

    return items


async def collect_lobsters(
    client: httpx.AsyncClient,
    cfg: Dict[str, Any],
    *,
    now: datetime,
    lookback_hours: int,
    tools_keywords: List[str],
    telemetry: FetchTelemetry,
    sem: asyncio.Semaphore,
) -> List[NewsItem]:
    """Collect AI/ML/builder discussions from Lobsters JSON endpoints (score >= min_score)."""
    if not cfg.get("enabled", True):
        return []

    category = str(cfg.get("category", BUCKET_TOOLS_WORKFLOWS))
    tier = int(cfg.get("tier", 2))
    min_score = int(cfg.get("min_score", 3))
    items: List[NewsItem] = []

    for f_cfg in cfg.get("feeds") or []:
        name = str(f_cfg["name"])
        url = str(f_cfg["url"])
        require_ai = bool(f_cfg.get("require_ai_filter", False))

        telemetry.sources_attempted += 1
        async with sem:
            try:
                rows = await safe_fetch_json(client, url)
            except HttpFetchError as exc:
                _record_source_failure(
                    telemetry,
                    name=name,
                    url=url,
                    category=category,
                    status_code=exc.status_code,
                    reason=str(exc) or type(exc).__name__,
                )
                continue
            except (SecurityError, httpx.HTTPError, ValueError) as exc:
                _record_source_failure(
                    telemetry,
                    name=name,
                    url=url,
                    category=category,
                    status_code=None,
                    reason=str(exc) or type(exc).__name__,
                )
                continue

        if not isinstance(rows, list):
            _record_source_failure(
                telemetry,
                name=name,
                url=url,
                category=category,
                status_code=None,
                reason="Unexpected Lobsters JSON",
            )
            continue

        _record_source_ok(telemetry, name=name, url=url, category=category)
        for row in rows[:25]:
            telemetry.raw_candidates += 1
            score = int(row.get("score") or 0)
            if score < min_score:
                continue

            pub = parse_published_at(row.get("created_at"))
            if not is_within_48h(pub, now=now, lookback_hours=lookback_hours):
                telemetry.filtered_old += 1
                continue

            title = clean_text(str(row.get("title") or ""))
            story_url = str(row.get("url") or "").strip()
            comments_url = str(row.get("comments_url") or row.get("short_id_url") or "").strip()
            link = story_url or comments_url
            if not title or not link:
                continue

            tags = " ".join(str(t) for t in (row.get("tags") or []))
            desc = clean_text(str(row.get("description") or ""))
            submitter = str(row.get("submitter_user") or "")
            if is_sponsored_item(title, submitter, desc):
                telemetry.filtered_relevance += 1
                continue
            if require_ai and not matches_keywords(f"{title} {tags} {desc}", tools_keywords):
                telemetry.filtered_relevance += 1
                continue

            full_text = desc or f"{title} ({score} points, tags: {tags}) via Lobsters."
            items.append(
                NewsItem(
                    title=title,
                    url=link,
                    primary_research_url=comments_url or None,
                    published_at=pub,  # type: ignore[arg-type]
                    source=name,
                    category=category,
                    tier=tier,
                    short_overview=extract_clean_overview(full_text, fallback=title),
                    full_content=full_text,
                    source_id=f"lobsters:{row.get('short_id') or link}",
                    author=str(row.get("submitter_user") or ""),
                    metadata={"collector": "lobsters", "score": score},
                )
            )

    return items


async def collect_reddit_best_effort(
    client: httpx.AsyncClient,
    cfg: Dict[str, Any],
    *,
    now: datetime,
    lookback_hours: int,
    telemetry: FetchTelemetry,
    sem: asyncio.Semaphore,
) -> List[NewsItem]:
    """Collect best-effort AI subreddits; HTTP 403/429 logs a soft warning without failing runs."""
    if not cfg.get("enabled", True):
        return []

    category = str(cfg.get("category", BUCKET_TOOLS_WORKFLOWS))
    tier = int(cfg.get("tier", 2))
    min_score = int(cfg.get("min_score", 10))
    limit_per_sub = int(cfg.get("limit_per_sub", 12))
    soft_mode = bool(cfg.get("optional_best_effort", True))

    items: List[NewsItem] = []
    for sub in cfg.get("subreddits") or []:
        url = f"https://www.reddit.com/r/{sub}/hot.json?limit={limit_per_sub}"
        label = f"Reddit r/{sub}"
        telemetry.sources_attempted += 1
        async with sem:
            try:
                data = await safe_fetch_json(
                    client,
                    url,
                    headers={"User-Agent": "GlobalAIIntel/1.0 (Linux; x86_64)"}
                )
            except HttpFetchError as exc:
                _record_source_failure(
                    telemetry,
                    name=label,
                    url=url,
                    category=category,
                    status_code=exc.status_code,
                    reason=str(exc) or type(exc).__name__,
                    optional_best_effort=soft_mode,
                )
                continue
            except (SecurityError, httpx.HTTPError, ValueError) as exc:
                _record_source_failure(
                    telemetry,
                    name=label,
                    url=url,
                    category=category,
                    status_code=None,
                    reason=str(exc) or type(exc).__name__,
                    optional_best_effort=soft_mode,
                )
                continue

        _record_source_ok(
            telemetry,
            name=label,
            url=url,
            category=category,
            optional_best_effort=soft_mode,
        )
        children = (data.get("data") or {}).get("children") or []
        for child in children:
            post = child.get("data") if isinstance(child, dict) else None
            if not isinstance(post, dict) or post.get("stickied"):
                continue
            telemetry.raw_candidates += 1
            score = int(post.get("score") or 0)
            if score < min_score:
                continue

            pub = parse_published_at(post.get("created_utc"))
            if not is_within_48h(pub, now=now, lookback_hours=lookback_hours):
                telemetry.filtered_old += 1
                continue

            title = clean_text(str(post.get("title") or ""))
            permalink = f"https://www.reddit.com{post.get('permalink', '')}"
            ext_url = str(post.get("url") or "").strip()
            link = ext_url if ext_url.startswith("http") else permalink
            selftext = clean_text(str(post.get("selftext") or ""))
            red_author = str(post.get("author") or "")
            if is_sponsored_item(title, red_author, selftext):
                telemetry.filtered_relevance += 1
                continue
            full_text = selftext or f"{title} ({score} upvotes on r/{sub})."

            items.append(
                NewsItem(
                    title=title,
                    url=link,
                    primary_research_url=permalink if ext_url != permalink else None,
                    published_at=pub,  # type: ignore[arg-type]
                    source=label,
                    category=category,
                    tier=tier,
                    short_overview=extract_clean_overview(full_text, fallback=title),
                    full_content=full_text,
                    source_id=f"reddit:{post.get('id') or link}",
                    metadata={"collector": "reddit", "score": score},
                )
            )

    return items


async def collect_openrouter_models(
    client: httpx.AsyncClient,
    cfg: Dict[str, Any],
    *,
    now: datetime,
    lookback_hours: int,
    telemetry: FetchTelemetry,
    sem: asyncio.Semaphore,
) -> List[NewsItem]:
    """Collect newly listed OpenRouter models within the 48h lookback window."""
    if not cfg.get("enabled", True):
        return []

    url = str(cfg["url"])
    category = str(cfg.get("category", BUCKET_TOOLS_WORKFLOWS))
    tier = int(cfg.get("tier", 1))
    limit = int(cfg.get("limit", 8))

    telemetry.sources_attempted += 1
    async with sem:
        try:
            payload = await safe_fetch_json(client, url)
        except HttpFetchError as exc:
            _record_source_failure(
                telemetry,
                name="OpenRouter Models",
                url=url,
                category=category,
                status_code=exc.status_code,
                reason=str(exc) or type(exc).__name__,
            )
            return []
        except (SecurityError, httpx.HTTPError, ValueError) as exc:
            _record_source_failure(
                telemetry,
                name="OpenRouter Models",
                url=url,
                category=category,
                status_code=None,
                reason=str(exc) or type(exc).__name__,
            )
            return []

    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        _record_source_failure(
            telemetry,
            name="OpenRouter Models",
            url=url,
            category=category,
            status_code=None,
            reason="Missing data array",
        )
        return []

    _record_source_ok(telemetry, name="OpenRouter Models", url=url, category=category)
    items: List[NewsItem] = []

    recent_models = []
    for model in models:
        telemetry.raw_candidates += 1
        pub = parse_published_at(model.get("created"))
        if not is_within_48h(pub, now=now, lookback_hours=lookback_hours):
            telemetry.filtered_old += 1
            continue
        recent_models.append((pub, model))

    recent_models.sort(key=lambda pair: pair[0], reverse=True)
    for pub, model in recent_models[:limit]:
        model_id = str(model.get("id") or "").strip()
        name = clean_text(str(model.get("name") or model_id))
        desc = clean_text(str(model.get("description") or ""))
        if is_sponsored_item(name, "", desc):
            telemetry.filtered_relevance += 1
            continue
        ctx = model.get("context_length")
        ctx_int = int(ctx) if isinstance(ctx, int) and ctx > 0 else 0
        ctx_str = f"{ctx_int:,} token context" if ctx_int > 0 else ""

        pricing = model.get("pricing") if isinstance(model.get("pricing"), dict) else {}
        is_free = model_id.endswith(":free") or "(free)" in name.lower()
        pricing_str = ""
        try:
            p_in = float(pricing.get("prompt")) if pricing.get("prompt") is not None else None
            p_out = float(pricing.get("completion")) if pricing.get("completion") is not None else None
        except (ValueError, TypeError):
            p_in = p_out = None
        if p_in is not None and p_out is not None:
            if p_in == 0.0 and p_out == 0.0:
                is_free = True
                pricing_str = "Free tier ($0 / 1M input & output tokens)"
            else:
                pricing_str = f"Pricing: ${p_in * 1_000_000:.2f} / 1M input tokens, ${p_out * 1_000_000:.2f} / 1M output tokens"
        elif is_free:
            pricing_str = "Free tier listed"

        arch = model.get("architecture") if isinstance(model.get("architecture"), dict) else {}
        modality = str(arch.get("modality") or "").strip()
        mod_str = f"Modality: {modality}" if modality else ""

        spec_parts = [p for p in (ctx_str, pricing_str, mod_str) if p]
        full_text = "\n\n".join(p for p in (desc, " | ".join(spec_parts)) if p) or f"New OpenRouter model: {model_id}"
        model_url = f"https://openrouter.ai/{model_id}"

        items.append(
            NewsItem(
                title=f"OpenRouter Model: {name}",
                url=model_url,
                primary_research_url=model_url,
                published_at=pub,
                source="OpenRouter Models",
                category=category,
                tier=tier,
                short_overview=extract_clean_overview(full_text, fallback=name, max_chars=450),
                full_content=full_text,
                source_id=f"openrouter:{model_id}",
                metadata={
                    "collector": "openrouter",
                    "model_id": model_id,
                    "context_length": ctx_int,
                    "is_free": is_free,
                    "pricing_summary": pricing_str,
                },
            )
        )

    return items


def _apply_bucket_balancing(items: List[NewsItem], config: Dict[str, Any]) -> List[NewsItem]:
    """Enforce per-bucket caps and round-robin balancing across blogs, HF, YouTube, and arXiv."""
    settings = config.get("settings") or {}
    bucket_caps: Dict[str, int] = dict(settings.get("bucket_caps") or {})
    arxiv_per_cat_cap = int(settings.get("arxiv_per_category_cap", 2))
    arxiv_total_cap = int(settings.get("arxiv_total_cap", 10))
    hf_papers_cap = int(settings.get("hf_papers_cap", 6))
    gh_trending_cap = int(settings.get("github_trending_cap", 6))
    gh_prs_cap = int(settings.get("github_prs_cap", 6))
    hn_cap = int(settings.get("hacker_news_cap", 6))
    lobsters_cap = int(settings.get("lobsters_cap", 6))
    reddit_cap = int(settings.get("reddit_cap", 5))
    or_cap = int(settings.get("openrouter_cap", 6))

    by_bucket: Dict[str, List[NewsItem]] = defaultdict(list)
    for item in items:
        by_bucket[item.category].append(item)

    balanced: List[NewsItem] = []

    for bucket, bucket_items in by_bucket.items():
        if bucket == BUCKET_RESEARCH_PAPERS:
            hf_items = [x for x in bucket_items if x.source == "Hugging Face Daily Papers"][:hf_papers_cap]
            arxiv_groups: Dict[str, List[NewsItem]] = defaultdict(list)
            editorial_and_yt: List[NewsItem] = []
            for x in bucket_items:
                if x.source == "Hugging Face Daily Papers":
                    continue
                if x.source.startswith("arXiv "):
                    arxiv_groups[x.source].append(x)
                else:
                    editorial_and_yt.append(x)

            editorial_and_yt.sort(key=lambda x: (x.tier, -x.published_at.timestamp()))

            arxiv_selected: List[NewsItem] = []
            for round_idx in range(arxiv_per_cat_cap):
                for src in sorted(arxiv_groups):
                    grp = arxiv_groups[src]
                    if round_idx < len(grp):
                        arxiv_selected.append(grp[round_idx])
                        if len(arxiv_selected) >= arxiv_total_cap:
                            break
                if len(arxiv_selected) >= arxiv_total_cap:
                    break

            combined_papers = editorial_and_yt + hf_items + arxiv_selected
            cap = bucket_caps.get(bucket, 22)
            balanced.extend(combined_papers[:cap])
            continue

        if bucket == BUCKET_TOOLS_WORKFLOWS:
            filtered_tools: List[NewsItem] = []
            collector_counts: Dict[str, int] = defaultdict(int)
            bucket_items.sort(key=lambda x: (x.tier, -x.published_at.timestamp()))
            collector_limits = {
                "github_trending": gh_trending_cap,
                "github_prs": gh_prs_cap,
                "hacker_news": hn_cap,
                "lobsters": lobsters_cap,
                "reddit": reddit_cap,
                "openrouter": or_cap,
            }
            for x in bucket_items:
                collector = str(x.metadata.get("collector", ""))
                max_c = collector_limits.get(collector)
                if max_c is not None and collector_counts[collector] >= max_c:
                    continue
                collector_counts[collector] += 1
                filtered_tools.append(x)
            cap = bucket_caps.get(bucket, 32)
            balanced.extend(filtered_tools[:cap])
            continue

        bucket_items.sort(key=lambda x: (x.tier, -x.published_at.timestamp()))
        cap = bucket_caps.get(bucket, 20)
        balanced.extend(bucket_items[:cap])

    return balanced


async def fetch_all_sources(
    config: Dict[str, Any],
    *,
    now: Optional[datetime] = None,
    github_token: Optional[str] = None,
    enrich_full_text: bool = True,
) -> Tuple[List[NewsItem], FetchTelemetry]:
    """Run all configured collectors concurrently and return balanced NewsItem list."""
    ref_now = now or datetime.now(timezone.utc)
    settings = config.get("settings") or {}
    filters_cfg = config.get("filters") or {}

    lookback_hours = int(settings.get("lookback_hours", 48))
    timeout_sec = float(settings.get("request_timeout_seconds", 22))
    max_concurrency = int(settings.get("max_concurrency", 6))
    extract_limit = int(settings.get("extract_full_text_limit", 24))

    tools_keywords = list(filters_cfg.get("tools_ai_keywords") or [])
    trivial_keywords = list(filters_cfg.get("trivial_patch_keywords") or [])

    telemetry = FetchTelemetry()
    sem = asyncio.Semaphore(max_concurrency)

    limits = httpx.Limits(max_connections=16, max_keepalive_connections=8)
    async with httpx.AsyncClient(timeout=timeout_sec, limits=limits) as client:
        tasks: List[asyncio.Future[Any]] = []

        for feed_cfg in config.get("rss_feeds") or []:
            tasks.append(
                asyncio.ensure_future(
                    collect_rss_feed(
                        client,
                        feed_cfg,
                        now=ref_now,
                        lookback_hours=lookback_hours,
                        filters_cfg=filters_cfg,
                        telemetry=telemetry,
                        sem=sem,
                    )
                )
            )

        hf_cfg = config.get("huggingface_daily_papers") or {}
        if hf_cfg.get("enabled", True):
            tasks.append(
                asyncio.ensure_future(
                    collect_hf_daily_papers(
                        client,
                        hf_cfg,
                        now=ref_now,
                        lookback_hours=lookback_hours,
                        telemetry=telemetry,
                        sem=sem,
                    )
                )
            )

        yt_cfg = config.get("youtube_channels") or {}
        if yt_cfg.get("enabled", True):
            tasks.append(
                asyncio.ensure_future(
                    collect_youtube_channels(
                        client,
                        yt_cfg,
                        now=ref_now,
                        lookback_hours=lookback_hours,
                        telemetry=telemetry,
                        sem=sem,
                    )
                )
            )

        gh_trend_cfg = config.get("github_trending") or {}
        if gh_trend_cfg.get("enabled", True):
            tasks.append(
                asyncio.ensure_future(
                    collect_github_trending(
                        client,
                        gh_trend_cfg,
                        now=ref_now,
                        tools_keywords=tools_keywords,
                        telemetry=telemetry,
                        sem=sem,
                    )
                )
            )

        gh_repos_cfg = config.get("tracked_github_repos") or {}
        if gh_repos_cfg.get("enabled", True):
            rel_category = str(gh_repos_cfg.get("category", BUCKET_TOOLS_WORKFLOWS))
            rel_tier = int(gh_repos_cfg.get("tier", 1))
            for repo in gh_repos_cfg.get("repos") or []:
                tasks.append(
                    asyncio.ensure_future(
                        _fetch_single_repo_releases(
                            client,
                            str(repo),
                            category=rel_category,
                            tier=rel_tier,
                            now=ref_now,
                            lookback_hours=lookback_hours,
                            trivial_keywords=trivial_keywords,
                            github_token=github_token,
                            telemetry=telemetry,
                            sem=sem,
                        )
                    )
                )

        gh_prs_cfg = config.get("github_merged_prs") or {}
        if gh_prs_cfg.get("enabled", True):
            tasks.append(
                asyncio.ensure_future(
                    collect_github_merged_prs(
                        client,
                        gh_prs_cfg,
                        now=ref_now,
                        lookback_hours=lookback_hours,
                        github_token=github_token,
                        telemetry=telemetry,
                        sem=sem,
                    )
                )
            )

        hn_cfg = config.get("hacker_news") or {}
        if hn_cfg.get("enabled", True):
            tasks.append(
                asyncio.ensure_future(
                    collect_hacker_news(
                        client,
                        hn_cfg,
                        now=ref_now,
                        lookback_hours=lookback_hours,
                        tools_keywords=tools_keywords,
                        telemetry=telemetry,
                        sem=sem,
                    )
                )
            )

        lob_cfg = config.get("lobsters") or {}
        if lob_cfg.get("enabled", True):
            tasks.append(
                asyncio.ensure_future(
                    collect_lobsters(
                        client,
                        lob_cfg,
                        now=ref_now,
                        lookback_hours=lookback_hours,
                        tools_keywords=tools_keywords,
                        telemetry=telemetry,
                        sem=sem,
                    )
                )
            )

        red_cfg = config.get("reddit") or {}
        if red_cfg.get("enabled", True):
            tasks.append(
                asyncio.ensure_future(
                    collect_reddit_best_effort(
                        client,
                        red_cfg,
                        now=ref_now,
                        lookback_hours=lookback_hours,
                        telemetry=telemetry,
                        sem=sem,
                    )
                )
            )

        or_cfg = config.get("openrouter_models") or {}
        if or_cfg.get("enabled", True):
            tasks.append(
                asyncio.ensure_future(
                    collect_openrouter_models(
                        client,
                        or_cfg,
                        now=ref_now,
                        lookback_hours=lookback_hours,
                        telemetry=telemetry,
                        sem=sem,
                    )
                )
            )

        results = await asyncio.gather(*tasks, return_exceptions=True)

        collected: List[NewsItem] = []
        for res in results:
            if isinstance(res, list):
                collected.extend(res)

        balanced = _apply_bucket_balancing(collected, config)

        if balanced:
            telemetry.google_news_decoded = await decode_google_news_urls(balanced)

        if enrich_full_text and balanced:
            priority_hydrate = [item for item in balanced if needs_full_text_hydration(item)]
            other_enrich = [
                item
                for item in balanced
                if item not in priority_hydrate
                and (
                    ARXIV_ID_RE.search(item.primary_research_url or item.url)
                    or GITHUB_REPO_RE.search(item.primary_research_url or item.url)
                )
            ]
            # Hydrate short RSS teasers (<400 chars / cutoffs), GitHub Trending READMEs, and sparse items within safe budget
            max_candidates = max(extract_limit, 56, len(priority_hydrate))
            candidates = (priority_hydrate + other_enrich)[:max_candidates]
            if candidates:
                enrich_sem = asyncio.Semaphore(6)
                try:
                    await asyncio.wait_for(
                        asyncio.gather(
                            *(
                                _enrich_item_full_text(
                                    client,
                                    item,
                                    enrich_sem,
                                    telemetry=telemetry,
                                    github_token=github_token,
                                )
                                for item in candidates
                            ),
                            return_exceptions=True,
                        ),
                        timeout=55.0,
                    )
                except asyncio.TimeoutError:
                    pass

    for item in balanced:
        if item.metadata.get("routed_from") == BUCKET_INDIA_AI and has_india_ai_content(
            item.title, item.full_content, item.url
        ):
            item.category = BUCKET_INDIA_AI
            item.metadata.pop("routed_from", None)
        elif item.category == BUCKET_INDIA_AI and not has_india_ai_content(
            item.title, item.full_content, item.url
        ):
            item.metadata["routed_from"] = BUCKET_INDIA_AI
            item.category = BUCKET_GLOBAL_LABS

        telemetry.bucket_counts[item.category] = telemetry.bucket_counts.get(item.category, 0) + 1
    telemetry.admitted_count = len(balanced)

    return balanced, telemetry
