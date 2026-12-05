"""Typed domain data models and shared cluster-merge helpers for Global AI Intel."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence
from urllib.parse import urlparse

STREAM_NEWS_RESEARCH = "news_research"
STREAM_TOOLS_WORKFLOWS = "tools_workflows"

BUCKET_GLOBAL_LABS = "GLOBAL_LABS"
BUCKET_INDIA_AI = "INDIA_AI"
BUCKET_SECURITY_POLICY = "SECURITY_POLICY"
BUCKET_RESEARCH_PAPERS = "RESEARCH_PAPERS"
BUCKET_TOOLS_WORKFLOWS = "TOOLS_WORKFLOWS"

BUCKET_TO_STREAM = {
    BUCKET_GLOBAL_LABS: STREAM_NEWS_RESEARCH,
    BUCKET_INDIA_AI: STREAM_NEWS_RESEARCH,
    BUCKET_SECURITY_POLICY: STREAM_NEWS_RESEARCH,
    BUCKET_RESEARCH_PAPERS: STREAM_NEWS_RESEARCH,
    BUCKET_TOOLS_WORKFLOWS: STREAM_TOOLS_WORKFLOWS,
}

BUCKET_LABELS = {
    BUCKET_GLOBAL_LABS: "Global AI Labs",
    BUCKET_INDIA_AI: "India AI & Deep-Tech",
    BUCKET_SECURITY_POLICY: "AI Security & Policy",
    BUCKET_RESEARCH_PAPERS: "Research Papers",
    BUCKET_TOOLS_WORKFLOWS: "Tools, Releases & Workflows",
}

LABEL_OFFICIAL_PRIMARY = "OFFICIAL PRIMARY"
LABEL_CORROBORATED = "CORROBORATED (2+ SOURCES)"
LABEL_RESEARCH_PREPRINT = "RESEARCH / PREPRINT"
LABEL_EARLY_REPORT = "EARLY REPORT / UPCOMING INSIGHT"
LABEL_RUMOR_SPECULATION = "RUMOR / SPECULATION"


def extract_domain(url: Optional[str]) -> str:
    """Return normalized host domain (stripped of leading www.)."""
    if not url:
        return ""
    try:
        return urlparse(str(url).strip()).netloc.lower().removeprefix("www.")
    except ValueError:
        return ""


def _excerpt_for_corroboration(secondary_text: str, winner_text: str, title: str, source: str, limit: int = 360) -> str:
    """Build non-redundant clean excerpt for merged corroborating outlet (preserving numeric facts)."""
    raw_flat = " ".join((secondary_text or "").split())
    winner_flat = " ".join((winner_text or "").split())
    if not raw_flat or raw_flat.lower() == winner_flat[: len(raw_flat)].lower():
        return f"{title} ({source})"
    if len(raw_flat) <= limit:
        return raw_flat
    # Keep opening sentence + any sentence carrying quantitative figures ($/%)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw_flat) if s.strip()]
    if len(sents) > 1:
        picked = [sents[0]]
        for s in sents[1:]:
            if re.search(r"(?:\$\s*\d|\b\d+(?:\.\d+)?\s*(?:million|billion|mn|bn|m|b|%)\b)", s, re.I):
                if len(" ".join(picked + [s])) <= limit:
                    picked.append(s)
        joined = " ".join(picked)
        if 40 <= len(joined) <= limit:
            return joined
    cut = raw_flat.rfind(". ", 0, limit - 1)
    if cut >= int(limit * 0.45):
        return raw_flat[: cut + 1].strip()
    cut_ws = raw_flat.rfind(" ", 0, limit - 3)
    if cut_ws <= 0:
        return raw_flat[: limit - 3] + "..."
    return raw_flat[:cut_ws].rstrip(" ,;:-") + "..."


def _item_effective_domain(item: "NewsItem") -> str:
    """Resolve effective outlet domain (using publisher_domain override for aggregators)."""
    pub_dom = str(item.metadata.get("publisher_domain") or "").strip().lower()
    return pub_dom or extract_domain(item.url)


def attach_corroborating_source(
    winner: "NewsItem",
    secondary: "NewsItem",
    *,
    max_sources: int = 3,
) -> bool:
    """Attach distinct-domain secondary coverage to winner up to max_sources."""
    if len(winner.corroborating_sources) >= max_sources:
        return False

    winner_domain = _item_effective_domain(winner)
    sec_domain = _item_effective_domain(secondary)
    existing_domains = {
        (str(entry.get("publisher_domain") or "").strip().lower() or extract_domain(entry.get("url")))
        for entry in winner.corroborating_sources
        if entry.get("url") or entry.get("publisher_domain")
    }
    existing_sources = {winner.source.lower()} | {
        str(entry.get("source", "")).lower() for entry in winner.corroborating_sources
    }

    if secondary.source.lower() in existing_sources:
        return False

    # Enforce distinct domains when valid hostnames exist
    if sec_domain and (sec_domain == winner_domain or sec_domain in existing_domains):
        return False

    excerpt = _excerpt_for_corroboration(
        secondary.full_content or secondary.short_overview,
        winner.full_content or winner.short_overview,
        secondary.title,
        secondary.source,
        limit=480,
    )
    winner.corroborating_sources.append(
        {
            "source": secondary.source,
            "title": secondary.title,
            "url": secondary.url,
            "publisher_domain": sec_domain,
            "published_at": secondary.published_at.astimezone(timezone.utc).isoformat(),
            "excerpt": excerpt,
        }
    )
    return True


def format_cluster_source_line(
    primary_source: str,
    corroborating_sources: Sequence[Mapping[str, Any]],
) -> str:
    """Format multi-outlet Sources line without repeating shared feed prefixes (e.g. IndiaAI Updates)."""
    if not corroborating_sources:
        return primary_source

    prefix_match = re.match(r"^(.+?)\s+\(([^)]+)\)$", primary_source.strip())
    shared_feed_prefix = f"{prefix_match.group(1)} (" if prefix_match else ""

    labels: List[str] = [primary_source.strip()]
    seen_lower = {primary_source.strip().lower()}

    for entry in corroborating_sources:
        raw_src = str(entry.get("source") or "").strip()
        if not raw_src:
            continue
        display_src = raw_src
        if (
            shared_feed_prefix
            and raw_src.startswith(shared_feed_prefix)
            and raw_src.endswith(")")
        ):
            inner = raw_src[len(shared_feed_prefix) : -1].strip()
            if inner:
                display_src = inner
        key = display_src.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            labels.append(display_src)

    if len(labels) <= 1:
        return primary_source
    return f"Sources: {' + '.join(labels)}"


@dataclass
class NewsItem:
    """Normalized factual news, research, or tool item with auditable proof-based scoring."""

    title: str
    url: str
    primary_research_url: Optional[str]
    published_at: datetime
    source: str
    category: str
    tier: int
    short_overview: str
    full_content: str
    source_id: str = ""
    author: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    corroborating_sources: List[Dict[str, str]] = field(default_factory=list)
    verification_label: str = ""
    why_it_matters: str = ""
    real_impact_catch: str = ""
    key_points: List[str] = field(default_factory=list)
    evidence_score: int = 0
    impact_score: int = 0
    total_score: int = 0
    score_reason: str = ""

    @property
    def stream(self) -> str:
        """Resolve delivery stream from bucket category."""
        return BUCKET_TO_STREAM.get(self.category, STREAM_NEWS_RESEARCH)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize item to JSON-friendly dictionary preserving complete untruncated content."""
        data = asdict(self)
        data["published_at"] = self.published_at.isoformat()
        data["stream"] = self.stream
        return data
