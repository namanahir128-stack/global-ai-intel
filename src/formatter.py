"""Dual-stream mobile-first light editorial Gmail HTML (<62 KB), Reader View, MD & JSON formatter."""

from __future__ import annotations

import html
import json
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.decision_gate import assign_verification_label
from src.dedup import normalize_url
from src.models import (
    BUCKET_GLOBAL_LABS,
    BUCKET_INDIA_AI,
    BUCKET_LABELS,
    BUCKET_RESEARCH_PAPERS,
    BUCKET_SECURITY_POLICY,
    BUCKET_TOOLS_WORKFLOWS,
    LABEL_CORROBORATED,
    LABEL_EARLY_REPORT,
    LABEL_OFFICIAL_PRIMARY,
    LABEL_RESEARCH_PREPRINT,
    LABEL_RUMOR_SPECULATION,
    STREAM_NEWS_RESEARCH,
    STREAM_TOOLS_WORKFLOWS,
    NewsItem,
    format_cluster_source_line,
)
from src.security import (
    preserve_complete_sentences,
    redact_untrusted_pii_and_tokens,
    strip_decorative_emojis,
    strip_markdown_formatting,
    truncate_on_word_boundary,
)

MAX_HTML_BYTES = 61_500  # Strict safety headroom below 62 KB (63,488 bytes) and Gmail clip limit
DEFAULT_READER_BASE_URL = "https://namanahir128-stack.github.io/global-ai-intel"

BUCKET_SLUGS: Dict[str, str] = {
    BUCKET_GLOBAL_LABS: "global-labs",
    BUCKET_INDIA_AI: "india-ai",
    BUCKET_SECURITY_POLICY: "security-policy",
    BUCKET_RESEARCH_PAPERS: "research-papers",
    BUCKET_TOOLS_WORKFLOWS: "tools-workflows",
}

TRUTH_PILL_META: Dict[str, Tuple[str, str, str, str]] = {
    # Canonical label -> (Compact UI Text, bg_hex, border_hex, text_hex)
    LABEL_OFFICIAL_PRIMARY: ("OFFICIAL", "#EFF6FF", "#BFDBFE", "#1E40AF"),
    LABEL_CORROBORATED: ("2+ SOURCES", "#ECFDF5", "#A7F3D0", "#065F46"),
    LABEL_RESEARCH_PREPRINT: ("RESEARCH", "#F1F5F9", "#CBD5E1", "#334155"),
    LABEL_EARLY_REPORT: ("EARLY REPORT", "#FFFBEB", "#FDE68A", "#92400E"),
    LABEL_RUMOR_SPECULATION: ("SPECULATION", "#FEF2F2", "#FECACA", "#991B1B"),
}

STREAM_METADATA: Dict[str, Dict[str, Any]] = {
    STREAM_NEWS_RESEARCH: {
        "display_name": "News & Research",
        "file_slug": "news",
        "id_prefix": "GAI-NEWS",
        "accent_color": "#1E3A8A",
        "masthead_bg": "#FAF9F6",
        "chapter_bg": "#F6F5F1",
        "bucket_order": [
            BUCKET_GLOBAL_LABS,
            BUCKET_INDIA_AI,
            BUCKET_SECURITY_POLICY,
            BUCKET_RESEARCH_PAPERS,
        ],
    },
    STREAM_TOOLS_WORKFLOWS: {
        "display_name": "Tools & Workflows",
        "file_slug": "tools",
        "id_prefix": "GAI-TOOLS",
        "accent_color": "#0F766E",
        "masthead_bg": "#F3FAF8",
        "chapter_bg": "#EFF7F6",
        "bucket_order": [
            BUCKET_TOOLS_WORKFLOWS,
        ],
    },
}

_WRAPPER_FEED_PREFIXES = (
    "AI Security & Policy Advisories",
    "Frontier Labs Radar",
    "AI Leaders Radar",
    "IndiaAI Updates",
    "The Batch",
)


@dataclass
class StreamBundle:
    stream_key: str
    display_name: str
    subject: str
    briefing_id: str
    item_count: int
    bucket_counts: Dict[str, int]
    html_content: str
    markdown_content: str
    json_content: str
    html_path: Path
    markdown_path: Path
    json_path: Path
    reader_path: Optional[Path] = None
    reader_url: Optional[str] = None

    @property
    def html_bytes(self) -> int:
        return len(self.html_content.encode("utf-8"))

    @property
    def markdown_bytes(self) -> int:
        return len(self.markdown_content.encode("utf-8"))


def is_reader_view_enabled() -> bool:
    """Return True only when ENABLE_READER_VIEW explicitly opts into live GitHub Pages links."""
    val = (os.environ.get("ENABLE_READER_VIEW") or "").strip().lower()
    return val in {"1", "true", "yes"}


def _safe_href(url: Optional[str]) -> str:
    """Permit only http/https links in HTML href attributes without decorative emoji codepoints."""
    if not url:
        return "#"
    clean = strip_decorative_emojis(str(url).strip())
    if clean.lower().startswith(("http://", "https://")):
        return html.escape(clean, quote=True)
    return "#"


def clean_publisher_label(source: str) -> str:
    """Strip noisy feed-wrapper prefixes while keeping canonical publisher or repo names intact."""
    raw = (source or "").strip()
    if not raw:
        return "AI Source"

    if raw.startswith("GitHub Release (") and raw.endswith(")"):
        return raw[len("GitHub Release (") : -1].strip() or raw
    if raw.startswith("GitHub Merged PR (") and raw.endswith(")"):
        repo = raw[len("GitHub Merged PR (") : -1].strip()
        return f"{repo} PR" if repo else raw
    if raw.startswith("YouTube (") and raw.endswith(")"):
        ch = raw[len("YouTube (") : -1].strip()
        return f"{ch} (YouTube)" if ch else raw

    for prefix in _WRAPPER_FEED_PREFIXES:
        if raw.startswith(prefix) and "(" in raw and raw.endswith(")"):
            inner_m = re.search(r"\(([^()]+)\)$", raw)
            if inner_m:
                pub = inner_m.group(1).strip()
                if pub and pub.lower() not in {"google news", "deeplearning.ai"}:
                    return pub
    return raw


def _format_clean_card_source_line(item: NewsItem) -> str:
    """Build clean card source string, preserving multi-source prefixes cleanly."""
    if not item.corroborating_sources:
        return clean_publisher_label(item.source)

    primary_clean = clean_publisher_label(item.source)
    if primary_clean != item.source:
        labels: List[str] = [primary_clean]
        seen = {primary_clean.lower()}
        for cs in item.corroborating_sources:
            sec = clean_publisher_label(str(cs.get("source") or ""))
            if sec and sec.lower() not in seen:
                seen.add(sec.lower())
                labels.append(sec)
        if len(labels) > 1:
            return f"Sources: {' + '.join(labels)}"
        return primary_clean

    return format_cluster_source_line(item.source, item.corroborating_sources)


def _context_source_label(item: NewsItem) -> str:
    """Return crisp action CTA label matching source type."""
    src_low = (item.source or "").lower()
    url_low = (item.url or "").lower()
    if src_low.startswith("github release (") or "/releases/tag/" in url_low:
        return "Release Notes"
    if src_low.startswith("github merged pr (") or "/pull/" in url_low:
        return "View PR"
    if "arxiv.org" in url_low or "huggingface.co/papers" in url_low or item.category == BUCKET_RESEARCH_PAPERS:
        return "Read Paper"
    if "youtube.com" in url_low or "youtu.be" in url_low or src_low.startswith("youtube ("):
        return "Watch Video"
    if "github.com/" in url_low:
        return "GitHub Repo"
    return "Read Article"


def primary_research_cta_label(primary_url: Optional[str]) -> str:
    """Return explicit secondary CTA label without generic 'Repo / Paper' fallback."""
    low = (primary_url or "").lower()
    if "arxiv.org" in low:
        return "arXiv Paper"
    if "huggingface.co/papers" in low or "openreview.net" in low:
        return "Research Paper"
    if "github.com" in low or "gitlab.com" in low:
        return "GitHub Repo"
    return "Source Link"


def _build_preheader(
    display_name: str,
    slot_title: str,
    date_str: str,
    items: List[NewsItem],
    bucket_counts: Dict[str, int],
) -> str:
    """Create a 50-100 character hidden Gmail preheader with proper singular/plural phrasing."""
    count = len(items)
    upd_word = "update" if count == 1 else "updates"
    if display_name == "News & Research":
        parts = [
            f"{BUCKET_LABELS.get(b, b).split(' ')[0]} {bucket_counts[b]}"
            for b in STREAM_METADATA[STREAM_NEWS_RESEARCH]["bucket_order"]
            if bucket_counts.get(b, 0) > 0
        ]
        summary = ", ".join(parts) if parts else "Verified updates"
        text = f"{slot_title} briefing ({date_str}): {count} {upd_word} ({summary})."
    else:
        noun = "release, repo & workflow" if count == 1 else "releases, repos & workflows"
        text = f"{slot_title} Tools briefing ({date_str}): {count} {noun}."

    if len(text) < 50:
        text = f"{text} Full untruncated digest attached inside."
    if len(text) > 100:
        text = truncate_on_word_boundary(text, 98)
        if len(text) < 50:
            text = text.ljust(50)
    return text


def _format_ist_timestamp(dt: datetime) -> str:
    ist = dt.astimezone(timezone(timedelta(hours=5, minutes=30)))
    return ist.strftime("%b %d, %H:%M IST")


_PUB_SUFFIX_RE = re.compile(
    r"(?:\s+\|\s+[^|]{2,45}|\s+-\s+[A-Z0-9][A-Za-z0-9.&' -]{1,40})$"
)
_REPEAT_STOPWORDS = {
    "a", "an", "the", "to", "for", "of", "in", "on", "with", "and", "or", "is",
    "are", "was", "were", "by", "from", "as", "at", "s", "its", "this", "that",
}


def _content_word_set(text: str) -> Set[str]:
    cleaned = _PUB_SUFFIX_RE.sub("", (text or "").strip()).strip() or (text or "").strip()
    tokens = re.findall(r"[a-z0-9]+", cleaned.lower())
    return {t for t in tokens if t not in _REPEAT_STOPWORDS and (len(t) > 1 or t.isdigit())}


def _is_title_repeat_overview(title: str, overview: str) -> bool:
    """Return True if overview merely echoes headline (>=0.90 overlap, <5 new content words)."""
    if not (overview or "").strip():
        return True
    pub_match = _PUB_SUFFIX_RE.search((title or "").strip())
    ov_clean = overview.strip()
    if pub_match:
        pub_tail = re.sub(r"^[\s\-|]+", "", pub_match.group(0)).strip()
        if pub_tail and ov_clean.lower().endswith(pub_tail.lower()):
            ov_clean = ov_clean[: -len(pub_tail)].rstrip(" -|,:.")

    title_words = _content_word_set(title)
    overview_words = _content_word_set(ov_clean)
    if not overview_words:
        return True
    if not title_words:
        return False

    shared = title_words & overview_words
    if len(overview_words - title_words) >= 5:
        return False

    jaccard = len(shared) / len(title_words | overview_words)
    overview_overlap = len(shared) / len(overview_words)
    return (jaccard >= 0.90) or (
        overview_overlap >= 0.90 and len(shared) >= min(3, len(title_words))
    )


def _truth_pill_html(canonical_label: str) -> str:
    clean_canon = canonical_label.replace("UNCONFIRMED", "").strip()
    pill_text, bg, border, fg = TRUTH_PILL_META.get(
        clean_canon, (clean_canon or "EARLY REPORT", "#F4F4F5", "#E4E4E7", "#3F3F46")
    )
    return (
        f'<span style="display:inline-block;margin-left:6px;padding:1px 6px;'
        f'background-color:{bg};border:1px solid {border};border-radius:4px;'
        f'font-size:10.5px;line-height:1.35;font-weight:700;letter-spacing:0.04em;'
        f'text-transform:uppercase;color:{fg};">{html.escape(pill_text)}</span>'
    )


_INTERNAL_TELEMETRY_RE = re.compile(
    r"(?:sticky\s+failover|remaining\s+chunks|http\s+503|http\s+429|"
    r"gemini-4-hydrogen|gemini-3\.5-flash-lite|gemini-decision-1)",
    re.I,
)


def _clean_card_punctuation(text: str) -> str:
    """Fix stray double punctuation like '..' (not '...') or '.\".' cleanly."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r'([.!?]["”’\')]+)\s*\.', r'\1', cleaned)
    cleaned = re.sub(r"([!?])\s*\.+", r"\1", cleaned)
    cleaned = re.sub(r",\s*\.", ".", cleaned)
    cleaned = re.sub(r"(?<!\.)\.\.(?!\.)", ".", cleaned)
    return cleaned.strip()


def _extract_hard_numbers_specs(item: NewsItem, max_items: int = 5) -> List[str]:
    """Extract grounded quantitative facts/specs ($, %, x, benchmarks, CVEs, stars, context) from item."""
    pool_texts = [item.short_overview or "", item.full_content or ""]
    for cs in item.corroborating_sources or []:
        pool_texts.append(f"{cs.get('source', '')}: {cs.get('excerpt', '')}")
    joined = strip_markdown_formatting(" ".join(t for t in pool_texts if t))
    if not joined:
        return []

    quant_re = re.compile(
        r"(?:\$\s*\d|₹\s*\d|\b\d+(?:\.\d+)?\s*(?:%|percent|x|million|billion|mn|bn|tok/s|tokens?|stars(?:\s+today)?)\b|"
        r"\bCVE-\d{4}-\d+\b|\b(?:MMLU|SWE-bench|GPQA|HumanEval|context\s+(?:window|length))\b)",
        re.I,
    )
    from src.security import split_sentences_safe

    out: List[str] = []
    seen: set[str] = set()
    for sent in split_sentences_safe(joined):
        s_clean = _clean_card_punctuation(sent)
        if len(s_clean) < 16 or len(s_clean) > 260:
            continue
        if not quant_re.search(s_clean):
            continue
        key = s_clean.lower()
        if key not in seen:
            seen.add(key)
            out.append(s_clean if s_clean[-1] in ".!?" else f"{s_clean}.")
        if len(out) >= max_items:
            break

    # Include structured metadata highlights if present (OpenRouter context/pricing, GH stars)
    md = item.metadata or {}
    if md.get("context_length") and int(md["context_length"]) > 0:
        ctx_fact = f"Context window: {int(md['context_length']):,} tokens."
        if ctx_fact.lower() not in seen and len(out) < max_items:
            out.append(ctx_fact)
    if md.get("pricing_summary"):
        p_fact = _clean_card_punctuation(str(md["pricing_summary"]))
        if not p_fact.endswith("."):
            p_fact += "."
        if p_fact.lower() not in seen and len(out) < max_items:
            out.append(p_fact)
    return out[:max_items]


def _reader_complementary_context(item: NewsItem, what_clean: str, max_chars: int = 900) -> str:
    """Return additional non-overlapping hydrated source prose for Deep Reader View."""
    raw_full = _clean_card_punctuation(strip_markdown_formatting(item.full_content or ""))
    if not raw_full or len(raw_full) < 220:
        return ""
    what_norm = re.sub(r"[^a-z0-9]+", " ", (what_clean or "").lower()).strip()
    what_words = set(what_norm.split())
    from src.security import split_sentences_safe

    extra_sents: List[str] = []
    total_len = 0
    for sent in split_sentences_safe(redact_untrusted_pii_and_tokens(raw_full)):
        s_clean = _clean_card_punctuation(sent)
        if len(s_clean) < 25 or s_clean.count("·") >= 3:
            continue
        s_words = set(re.sub(r"[^a-z0-9]+", " ", s_clean.lower()).split())
        if s_words and what_words and (len(s_words & what_words) / len(s_words)) >= 0.72:
            continue
        if total_len + len(s_clean) + 1 > max_chars:
            break
        extra_sents.append(s_clean)
        total_len += len(s_clean) + 1
    return " ".join(extra_sents).strip()


def _finalize_html_paragraph(
    raw_text: Any,
    *,
    max_chars: int = 640,
    max_sentences: int = 4,
    ensure_terminal_punct: bool = True,
) -> str:
    """Normalize card/banner copy so HTML <p> elements never carry emojis, Markdown, ellipses, or PII."""
    raw_str = str(raw_text or "")
    if not raw_str.strip():
        return ""
    cleaned = strip_decorative_emojis(
        strip_markdown_formatting(redact_untrusted_pii_and_tokens(raw_str))
    )
    cleaned = _clean_card_punctuation(cleaned)
    if not cleaned:
        return ""
    preserved = preserve_complete_sentences(
        cleaned,
        max_chars=max_chars,
        max_sentences=max_sentences,
        ensure_terminal_punct=ensure_terminal_punct,
    )
    finalized = _clean_card_punctuation(strip_markdown_formatting(preserved))
    # Prevent trailing abbreviation false-positives in QualityGuard (e.g. '...and the U.S.' -> '...and the United States.')
    finalized = re.sub(
        r"(?i)((?:,\s*|\b(?:and|or|with|from|at|by|for)\s+)the\s+)U\.S\.\s*$",
        r"\1United States.",
        finalized,
    )
    finalized = re.sub(
        r"(?i)((?:,\s*|\b(?:and|or|with|from|at|by|for)\s+)the\s+)U\.K\.\s*$",
        r"\1United Kingdom.",
        finalized,
    )
    if re.search(r"(?:^|\s)\b(?:e\.g|i\.e|vs|Dr|Mr|Mrs|Ms|Prof)\.\s*$", finalized, re.I):
        from src.security import split_sentences_safe

        sents = split_sentences_safe(finalized)
        if len(sents) > 1:
            finalized = " ".join(sents[:-1]).strip()
    if finalized.endswith(("...", "…")):
        finalized = re.sub(r"(?:\.{2,}|…)+$", "", finalized).rstrip(" ,;:-")
        if finalized and finalized[-1] not in ".!?":
            finalized = f"{finalized}."
    elif ensure_terminal_punct and finalized and finalized[-1] not in ".!?":
        finalized = f"{finalized}."
    return _clean_card_punctuation(finalized)


def _sanitize_user_notices(notices: Optional[List[str]]) -> List[str]:
    """Strip internal backend telemetry strings so failover logs never render in user emails."""
    clean: List[str] = []
    for raw in notices or []:
        note = strip_decorative_emojis(redact_untrusted_pii_and_tokens((raw or "").strip()))
        if not note or _INTERNAL_TELEMETRY_RE.search(note):
            continue
        if note not in clean:
            clean.append(note)
    return clean


def _render_html_shell(
    *,
    stream_key: str,
    briefing_id: str,
    slot_title: str,
    date_str: str,
    dateline_str: str,
    items_to_render: List[NewsItem],
    item_anchor_map: Dict[int, int],
    total_count: int,
    bucket_counts: Dict[str, int],
    overview_limit: int,
    truncated_notice: Optional[str],
    editorial_notices: Optional[List[str]] = None,
    health_alerts: Optional[List[str]] = None,
    reader_edition_url: Optional[str] = None,
    macro_shift: Optional[List[str]] = None,
) -> str:
    """Render mobile-first table-based light-only editorial HTML safe for Gmail (<62 KB)."""
    meta = STREAM_METADATA[stream_key]
    display_name = meta["display_name"]
    accent = meta["accent_color"]
    masthead_bg = meta["masthead_bg"]
    chapter_bg = meta["chapter_bg"]
    bucket_order: List[str] = meta["bucket_order"]
    preheader = strip_decorative_emojis(
        _build_preheader(display_name, slot_title, date_str, items_to_render, bucket_counts)
    )

    grouped: Dict[str, List[NewsItem]] = {b: [] for b in bucket_order}
    for item in items_to_render:
        grouped.setdefault(item.category, []).append(item)

    jump_chips_html = " ".join(
        f'<a href="#sec-{BUCKET_SLUGS.get(b, b.lower())}" class="jchip" '
        f'style="display:inline-block;margin:6px 4px 0 0;padding:5px 10px;'
        f'background-color:#FFFFFF;border:1px solid #E2E0D8;border-radius:6px;'
        f'font-size:12px;line-height:1.3;font-weight:600;color:#1E293B;text-decoration:none;">'
        f'{html.escape(BUCKET_LABELS.get(b, b))} &middot; {bucket_counts.get(b, 0)}</a>'
        for b in bucket_order
        if bucket_counts.get(b, 0) > 0
    )

    sections_html: List[str] = []
    for bucket in bucket_order:
        bucket_items = grouped.get(bucket) or []
        if not bucket_items:
            continue
        bucket_slug = BUCKET_SLUGS.get(bucket, bucket.lower())
        bucket_label = html.escape(BUCKET_LABELS.get(bucket, bucket))
        bucket_total = bucket_counts.get(bucket, len(bucket_items))
        story_noun = "story" if bucket_total == 1 else "stories"

        rows_html: List[str] = []
        for idx, item in enumerate(bucket_items):
            is_last = idx == len(bucket_items) - 1
            border_style = "border-bottom:1px solid #ECEAE4;" if not is_last else ""
            clean_title = strip_decorative_emojis(redact_untrusted_pii_and_tokens(item.title)) or "AI Intelligence Update"
            safe_title = html.escape(clean_title)
            source_line = strip_decorative_emojis(redact_untrusted_pii_and_tokens(_format_clean_card_source_line(item)))
            safe_source = html.escape(source_line)
            safe_time = html.escape(_format_ist_timestamp(item.published_at))
            label_text = strip_decorative_emojis((item.verification_label or assign_verification_label(item)).replace("UNCONFIRMED", ""))
            badge_html = _truth_pill_html(label_text)
            score_tag = (
                f' &bull; Signal {int(item.total_score)}/100'
                if int(getattr(item, "total_score", 0)) > 0
                else ""
            )

            overview_text = _finalize_html_paragraph(
                item.short_overview or item.full_content,
                max_chars=overview_limit,
                max_sentences=4,
                ensure_terminal_punct=False,
            )
            omit_overview = (
                not overview_text.strip()
                or (
                    not item.source.startswith("YouTube (")
                    and _is_title_repeat_overview(clean_title, overview_text)
                )
            )
            overview_html = (
                ""
                if omit_overview
                else f'<p class="pw" style="margin:0 0 8px 0;">{html.escape(overview_text)}</p>'
            )

            impact_raw = _finalize_html_paragraph(
                item.real_impact_catch or "",
                max_chars=420,
                max_sentences=3,
                ensure_terminal_punct=True,
            )
            why_clean = _finalize_html_paragraph(
                item.why_it_matters or "",
                max_chars=420,
                max_sentences=3,
                ensure_terminal_punct=True,
            )
            if impact_raw:
                why_html = (
                    f'<p class="py" style="margin:0 0 10px 0;padding-left:10px;border-left:2px solid #E5E2DC;">'
                    f'<strong>Real Impact &amp; Catch:</strong> {html.escape(impact_raw)}</p>'
                )
            elif why_clean:
                why_html = (
                    f'<p class="py" style="margin:0 0 10px 0;padding-left:10px;border-left:2px solid #E5E2DC;">'
                    f'<strong>Why it matters:</strong> {html.escape(why_clean)}</p>'
                )
            else:
                why_html = ""

            href_source = _safe_href(item.url)
            if href_source != "#":
                headline_html = (
                    f'<h3 class="h3s" style="margin:0 0 8px 0;">'
                    f'<a href="{href_source}" style="color:#111111;text-decoration:none;">{safe_title}</a></h3>'
                )
            else:
                headline_html = f'<h3 class="h3s" style="margin:0 0 8px 0;">{safe_title}</h3>'

            anchor_num = item_anchor_map.get(id(item))
            cta_label = html.escape(_context_source_label(item))
            btn_parts: List[str] = []
            if reader_edition_url and anchor_num is not None:
                reader_href = _safe_href(f"{reader_edition_url}#item-{anchor_num}")
                btn_parts.append(
                    f'<a href="{reader_href}" class="btn-p" '
                    f'style="background-color:{accent};border:1px solid {accent};color:#FFFFFF;">'
                    f'Full Brief &#8599;</a>'
                )
                src_cls = "btn"
                src_inline = "background-color:#FAF9F6;border:1px solid #DFDDD5;color:#18181B;"
            else:
                src_cls = "btn"
                src_inline = f"background-color:#FFFFFF;border:1px solid {accent};color:{accent};"

            if href_source != "#" and len(item.url) <= 280:
                btn_parts.append(
                    f'<a href="{href_source}" class="{src_cls}" style="{src_inline}">{cta_label} &#8599;</a>'
                )

            if (
                item.primary_research_url
                and item.primary_research_url != item.url
                and len(item.primary_research_url) <= 180
            ):
                href_primary = _safe_href(item.primary_research_url)
                prim_label = primary_research_cta_label(item.primary_research_url)
                btn_parts.append(
                    f'<a href="{href_primary}" class="btn" '
                    f'style="background-color:#FAF9F6;border:1px solid #DFDDD5;color:#3F3F46;">'
                    f'{prim_label} &#8599;</a>'
                )

            actions_row = " &nbsp;".join(btn_parts)
            rows_html.append(
                f'<tr><td class="card" style="padding:15px 0;{border_style}">'
                f'<div class="meta" style="margin:0 0 6px 0;">{safe_source} &bull; {safe_time}{score_tag} {badge_html}</div>'
                f'{headline_html}'
                f'{overview_html}'
                f'{why_html}'
                f'<div class="acts">{actions_row}</div>'
                f'</td></tr>'
            )

        sections_html.append(
            f'<tr><td class="sec-wrap" style="padding:18px 28px 6px 28px;background-color:#FFFFFF;">'
            f'<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="100%">'
            f'<tr><td style="background-color:{chapter_bg};border-left:3px solid {accent};padding:8px 12px;">'
            f'<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="100%"><tr>'
            f'<td align="left" style="text-align:left;">'
            f'<h2 id="sec-{bucket_slug}" style="margin:0;font-size:13px;line-height:1.35;font-weight:700;'
            f'letter-spacing:0.05em;text-transform:uppercase;color:#111111;">{bucket_label}</h2>'
            f'</td><td align="right" style="text-align:right;font-size:12px;color:#52525B;font-weight:600;white-space:nowrap;">'
            f'{bucket_total} {story_noun}</td>'
            f'</tr></table></td></tr>'
            f'{"".join(rows_html)}'
            f'</table></td></tr>'
        )

    macro_html = ""
    clean_macro = [
        _finalize_html_paragraph(b, max_chars=240, max_sentences=2, ensure_terminal_punct=True)
        for b in (macro_shift or [])
        if b and str(b).strip()
    ]
    clean_macro = [b for b in clean_macro if b]
    if stream_key == STREAM_NEWS_RESEARCH and clean_macro:
        macro_lis = "".join(
            f'<li style="margin:0 0 5px 0;font-size:13.5px;line-height:1.48;color:#18181B;">{html.escape(b)}</li>'
            for b in clean_macro[:3]
        )
        macro_html = (
            f'<tr><td class="mobile-pad" style="padding:14px 28px 0 28px;background-color:#FFFFFF;">'
            f'<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="100%" '
            f'style="background-color:#FAF9F6;border:1px solid #E5E2DC;border-left:3px solid {accent};">'
            f'<tr><td style="padding:12px 14px;text-align:left;">'
            f'<div style="font-size:11px;line-height:1.3;font-weight:700;letter-spacing:0.06em;'
            f'text-transform:uppercase;color:{accent};margin:0 0 4px 0;">TODAY&#39;S MACRO SHIFT</div>'
            f'<ul style="margin:4px 0 0 18px;padding:0;text-align:left;">{macro_lis}</ul>'
            f'</td></tr></table></td></tr>'
        )

    combined_notices: List[str] = _sanitize_user_notices(editorial_notices)
    if truncated_notice:
        clean_trunc = _finalize_html_paragraph(truncated_notice, max_chars=280, max_sentences=2, ensure_terminal_punct=True)
        if clean_trunc:
            combined_notices.append(clean_trunc)

    notice_html = ""
    if combined_notices:
        notice_blocks = "".join(
            f'<p style="margin:0 0 8px 0;padding:10px 14px;background-color:#FAF9F6;'
            f'border-left:3px solid {accent};font-size:13.5px;line-height:1.5;color:#18181B;text-align:left;">'
            f'{html.escape(note)}</p>'
            for note in combined_notices
        )
        notice_html = (
            f'<tr><td class="mobile-pad" style="padding:14px 28px 0 28px;background-color:#FFFFFF;">'
            f'{notice_blocks}</td></tr>'
        )

    clean_health_alerts = [
        _finalize_html_paragraph(a, max_chars=300, max_sentences=2, ensure_terminal_punct=False)
        for a in (health_alerts or [])
        if a and a.strip()
    ]
    clean_health_alerts = [a for a in clean_health_alerts if a]
    health_footer_html = "".join(
        f'<p style="margin:6px 0 0 0;font-size:11px;line-height:1.45;color:#71717A;text-align:left;">'
        f'{html.escape(alert)}</p>'
        for alert in clean_health_alerts
    )

    update_word = "Update" if total_count == 1 else "Updates"
    safe_subject_title = html.escape(f"{display_name} Briefing")
    safe_date_line = html.escape(f"{slot_title} Edition — {date_str} ({total_count} {update_word})")
    safe_dateline = html.escape(dateline_str)
    safe_id = html.escape(briefing_id)

    return f"""<!DOCTYPE html>
<html lang="en" xmlns="http://www.w3.org/1999/xhtml">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="light only">
<meta name="supported-color-schemes" content="light only">
<title>{safe_subject_title} — {html.escape(date_str)}</title>
<style>
:root {{ color-scheme: light only; supported-color-schemes: light only; }}
body, table, td {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }}
.card {{ text-align:left; vertical-align:top; }}
.meta {{ font-size:12px; line-height:1.4; color:#52525B; text-align:left; }}
.h3s {{ font-family: Georgia, 'Times New Roman', serif; font-size:19px; line-height:1.32; font-weight:700; color:#111111; text-align:left; }}
.pw {{ font-size:15.5px; line-height:1.56; color:#27272A; text-align:left; }}
.py {{ font-size:14px; line-height:1.48; color:#18181B; text-align:left; }}
.acts {{ margin:0; font-size:13px; line-height:1.4; text-align:left; }}
.btn, .btn-p {{ display:inline-block; padding:5px 11px; border-radius:5px; font-size:12.5px; line-height:1.3; font-weight:600; text-decoration:none; margin-top:4px; }}
@media only screen and (max-width: 640px) {{
  .outer-pad {{ padding: 8px 6px !important; }}
  .email-container {{ width: 100% !important; border-radius: 8px !important; }}
  .mobile-pad, .sec-wrap {{ padding-left: 16px !important; padding-right: 16px !important; }}
  .hero-h1 {{ font-size: 22px !important; }}
  .h3s {{ font-size: 18px !important; }}
  .pw {{ font-size: 16px !important; line-height: 1.56 !important; }}
}}
</style>
</head>
<body bgcolor="#F3F2EE" style="margin:0;padding:0;background-color:#F3F2EE;color:#18181B;-webkit-text-size-adjust:100%;">
<div style="display:none;max-height:0;overflow:hidden;opacity:0;mso-hide:all;font-size:1px;line-height:1px;color:#F3F2EE;">
{html.escape(preheader)}
</div>
<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="100%" bgcolor="#F3F2EE" style="background-color:#F3F2EE;">
<tr><td align="center" class="outer-pad" style="padding:20px 10px;">
<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="620" class="email-container" bgcolor="#FFFFFF" style="width:100%;max-width:620px;background-color:#FFFFFF;border:1px solid #E5E2DC;border-top:4px solid {accent};border-radius:10px;overflow:hidden;">
<tr><td class="mobile-pad" style="padding:22px 28px 18px 28px;background-color:{masthead_bg};border-bottom:1px solid #E5E2DC;text-align:left;">
<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="100%"><tr>
<td align="left" style="font-size:11px;line-height:1.4;font-weight:700;letter-spacing:0.08em;color:#52525B;text-transform:uppercase;">GLOBAL AI INTEL</td>
<td align="right" style="font-size:11px;line-height:1.4;font-weight:600;letter-spacing:0.05em;color:#52525B;text-transform:uppercase;">{safe_dateline}</td>
</tr></table>
<h1 class="hero-h1" style="margin:10px 0 6px 0;font-family:Georgia,'Times New Roman',serif;font-size:26px;line-height:1.22;font-weight:700;color:#111111;text-align:left;">{safe_subject_title}</h1>
<p style="margin:0 0 8px 0;font-size:14.5px;line-height:1.45;color:#3F3F46;text-align:left;">{safe_date_line}</p>
<div style="text-align:left;">{jump_chips_html}</div>
</td></tr>
{macro_html}{notice_html}
{"".join(sections_html)}
<tr><td class="mobile-pad" style="padding:18px 28px 22px 28px;background-color:#FAF9F6;border-top:1px solid #E5E2DC;text-align:left;">
<p style="margin:0 0 4px 0;font-size:12.5px;line-height:1.5;color:#52525B;text-align:left;">
Complete untruncated Markdown (.md) and machine-readable JSON (.json) briefings are attached for AI agents and Drive archival.</p>
<p style="margin:0;font-size:11.5px;line-height:1.45;color:#71717A;text-align:left;">
Global AI Intel &bull; Grounded Zero-Bias Briefing &bull; Ref: {safe_id}</p>{health_footer_html}
</td></tr>
</table>
</td></tr>
</table>
</body>
</html>"""


def select_round_robin_subset(
    items: List[NewsItem],
    bucket_order: List[str],
    target_count: int,
) -> List[NewsItem]:
    """Select target_count items by trimming 1 from the largest bucket so no active bucket vanishes."""
    if target_count >= len(items):
        return list(items)
    if target_count <= 0:
        return []

    grouped: Dict[str, List[NewsItem]] = {b: [] for b in bucket_order}
    for it in items:
        grouped.setdefault(it.category, []).append(it)

    all_buckets = list(bucket_order) + [b for b in grouped if b not in bucket_order]
    keep_counts: Dict[str, int] = {b: len(grouped.get(b) or []) for b in all_buckets if grouped.get(b)}
    total = sum(keep_counts.values())

    while total > target_count:
        non_zero = [b for b in all_buckets if keep_counts.get(b, 0) > 0]
        if not non_zero:
            break
        largest_bucket = max(non_zero, key=lambda b: keep_counts[b])
        keep_counts[largest_bucket] -= 1
        total -= 1

    selected: List[NewsItem] = []
    for bucket in all_buckets:
        take = keep_counts.get(bucket, 0)
        if take > 0:
            selected.extend(grouped[bucket][:take])
    return selected


def _render_html_within_budget(
    *,
    stream_key: str,
    briefing_id: str,
    slot_title: str,
    date_str: str,
    dateline_str: str,
    items: List[NewsItem],
    item_anchor_map: Dict[int, int],
    bucket_counts: Dict[str, int],
    notices: Optional[List[str]] = None,
    health_alerts: Optional[List[str]] = None,
    reader_edition_url: Optional[str] = None,
    macro_shift: Optional[List[str]] = None,
) -> str:
    """Guarantee HTML output stays strictly under 62 KB using round-robin trimming (never mid-sentence cuts)."""
    full_overview_limit = 640
    candidate = _render_html_shell(
        stream_key=stream_key,
        briefing_id=briefing_id,
        slot_title=slot_title,
        date_str=date_str,
        dateline_str=dateline_str,
        items_to_render=items,
        item_anchor_map=item_anchor_map,
        total_count=len(items),
        bucket_counts=bucket_counts,
        overview_limit=full_overview_limit,
        truncated_notice=None,
        editorial_notices=notices,
        health_alerts=health_alerts,
        reader_edition_url=reader_edition_url,
        macro_shift=macro_shift,
    )
    if len(candidate.encode("utf-8")) <= MAX_HTML_BYTES:
        return candidate

    bucket_order: List[str] = STREAM_METADATA[stream_key]["bucket_order"]
    active_buckets = max(1, len({it.category for it in items}))
    min_floor = min(len(items), active_buckets)
    low, high = min_floor, len(items)
    best_html = ""
    while low <= high:
        mid = (low + high) // 2
        subset = select_round_robin_subset(items, bucket_order, mid)
        notice = (
            f"Showing {mid} of {len(items)} updates inline (balanced across all active sections) "
            "to remain safely below the 62 KB email budget. All untruncated updates are attached in the .md and .json files."
        )
        candidate = _render_html_shell(
            stream_key=stream_key,
            briefing_id=briefing_id,
            slot_title=slot_title,
            date_str=date_str,
            dateline_str=dateline_str,
            items_to_render=subset,
            item_anchor_map=item_anchor_map,
            total_count=len(items),
            bucket_counts=bucket_counts,
            overview_limit=full_overview_limit,
            truncated_notice=notice,
            editorial_notices=notices,
            health_alerts=health_alerts,
            reader_edition_url=reader_edition_url,
            macro_shift=macro_shift,
        )
        if len(candidate.encode("utf-8")) <= MAX_HTML_BYTES:
            best_html = candidate
            low = mid + 1
        else:
            high = mid - 1

    if best_html:
        return best_html

    return _render_html_shell(
        stream_key=stream_key,
        briefing_id=briefing_id,
        slot_title=slot_title,
        date_str=date_str,
        dateline_str=dateline_str,
        items_to_render=select_round_robin_subset(items, bucket_order, min_floor),
        item_anchor_map=item_anchor_map,
        total_count=len(items),
        bucket_counts=bucket_counts,
        overview_limit=300,
        truncated_notice="See attached .md and .json files for full untruncated briefing.",
        editorial_notices=notices,
        health_alerts=health_alerts,
        reader_edition_url=reader_edition_url,
        macro_shift=macro_shift,
    )


def _render_reader_view_html(
    *,
    stream_key: str,
    briefing_id: str,
    slot_title: str,
    date_str: str,
    dateline_str: str,
    ordered_items: List[NewsItem],
    bucket_counts: Dict[str, int],
    macro_shift: Optional[List[str]] = None,
) -> str:
    """Render a clean mobile-first light-only Deep Reader View HTML page for GitHub Pages / local preview."""
    meta = STREAM_METADATA[stream_key]
    display_name = meta["display_name"]
    accent = meta["accent_color"]
    masthead_bg = meta["masthead_bg"]
    bucket_order: List[str] = meta["bucket_order"]
    upd_word = "Update" if len(ordered_items) == 1 else "Updates"

    nav_chips = " ".join(
        f'<a class="chip" href="#sec-{BUCKET_SLUGS.get(b, b.lower())}">'
        f'{html.escape(BUCKET_LABELS.get(b, b))} ({bucket_counts.get(b, 0)})</a>'
        for b in bucket_order
        if bucket_counts.get(b, 0) > 0
    )

    macro_reader_html = ""
    clean_macro = [
        _finalize_html_paragraph(b, max_chars=240, max_sentences=2, ensure_terminal_punct=True)
        for b in (macro_shift or [])
        if b and str(b).strip()
    ]
    clean_macro = [b for b in clean_macro if b]
    if stream_key == STREAM_NEWS_RESEARCH and clean_macro:
        m_items = "".join(f"<li>{html.escape(b)}</li>" for b in clean_macro[:3])
        macro_reader_html = (
            f'<section class="macro-box">'
            f'<div class="kp-title" style="color:{accent};margin-top:0;">Today&#39;s Macro Shift</div>'
            f'<ul class="kp" style="margin-bottom:0;">{m_items}</ul>'
            f'</section>'
        )

    sections_out: List[str] = []
    item_idx = 0
    for bucket in bucket_order:
        b_items = [it for it in ordered_items if it.category == bucket]
        if not b_items:
            continue
        b_slug = BUCKET_SLUGS.get(bucket, bucket.lower())
        b_label = html.escape(BUCKET_LABELS.get(bucket, bucket))
        b_cnt = len(b_items)
        cards: List[str] = []

        for item in b_items:
            item_idx += 1
            safe_title = html.escape(strip_decorative_emojis(redact_untrusted_pii_and_tokens(item.title)) or "AI Intelligence Update")
            safe_src = html.escape(strip_decorative_emojis(redact_untrusted_pii_and_tokens(_format_clean_card_source_line(item))))
            safe_time = html.escape(_format_ist_timestamp(item.published_at))
            label_text = strip_decorative_emojis((item.verification_label or assign_verification_label(item)).replace("UNCONFIRMED", ""))
            pill_html = _truth_pill_html(label_text)
            score_val = int(getattr(item, "total_score", 0))
            score_pill = (
                f'<span class="score-pill">Signal {score_val}/100</span>'
                if score_val > 0
                else ""
            )

            what_clean = _finalize_html_paragraph(
                item.short_overview or item.full_content,
                max_chars=900,
                max_sentences=6,
                ensure_terminal_punct=True,
            )
            extra_ctx = strip_decorative_emojis(_reader_complementary_context(item, what_clean))
            ctx_html = (
                f'<p class="what sec-ctx">{html.escape(extra_ctx)}</p>'
                if extra_ctx
                else ""
            )
            breakdown_html = (
                f'<div class="kp-title">Full Breakdown</div>'
                f'<p class="what">{html.escape(what_clean)}</p>{ctx_html}'
            )

            specs = [strip_decorative_emojis(sp) for sp in _extract_hard_numbers_specs(item)]
            specs = [sp for sp in specs if sp]
            specs_html = ""
            if specs:
                spec_lis = "".join(f"<li>{html.escape(sp)}</li>" for sp in specs)
                specs_html = f'<div class="kp-title">Hard Numbers &amp; Specs</div><ul class="kp">{spec_lis}</ul>'

            kp_items = [
                strip_decorative_emojis(_clean_card_punctuation(strip_markdown_formatting(str(pt))))
                for pt in (item.key_points or [])
                if str(pt).strip()
            ]
            kp_items = [pt for pt in kp_items if pt]
            kp_html = ""
            if kp_items:
                li_tags = "".join(f"<li>{html.escape(pt)}</li>" for pt in kp_items[:4])
                kp_html = f'<div class="kp-title">Key Points &amp; Takeaways</div><ul class="kp">{li_tags}</ul>'

            impact_clean = _finalize_html_paragraph(item.real_impact_catch or "", max_chars=420, max_sentences=3, ensure_terminal_punct=True)
            why_clean = _finalize_html_paragraph(item.why_it_matters or "", max_chars=420, max_sentences=3, ensure_terminal_punct=True)
            impact_label = "Real Impact &amp; Catch:" if impact_clean else "Why it matters:"
            impact_body = impact_clean or why_clean
            reason_line = (
                f'<div class="score-reason"><strong>Score Breakdown ({int(item.evidence_score)}/60 Proof + {int(item.impact_score)}/40 Impact):</strong> '
                f'{html.escape(strip_decorative_emojis(redact_untrusted_pii_and_tokens(str(item.score_reason))))}</div>'
                if getattr(item, "score_reason", "")
                else ""
            )
            why_block = (
                f'<div class="why-box"><strong>{impact_label}</strong> {html.escape(impact_body)}{reason_line}</div>'
                if impact_body or reason_line
                else ""
            )

            corr_html = ""
            if item.corroborating_sources:
                outlets = []
                for cs in item.corroborating_sources[:3]:
                    c_src = html.escape(strip_decorative_emojis(clean_publisher_label(str(cs.get("source") or ""))))
                    c_href = _safe_href(cs.get("url"))
                    c_title = html.escape(strip_decorative_emojis(redact_untrusted_pii_and_tokens(str(cs.get("title") or "Source Link"))))
                    c_exc = html.escape(strip_decorative_emojis(_clean_card_punctuation(strip_markdown_formatting(redact_untrusted_pii_and_tokens(str(cs.get("excerpt") or ""))))))
                    link_part = (
                        f'<a href="{c_href}" target="_blank" rel="noopener">{c_title}</a>'
                        if c_href != "#"
                        else c_title
                    )
                    outlets.append(f'<li><strong>{c_src}</strong> ({link_part}): {c_exc}</li>')
                corr_html = f'<div class="corr"><div class="kp-title">Corroborating Sources</div><ul class="kp">{"".join(outlets)}</ul></div>'

            src_cta = html.escape(_context_source_label(item))
            href_source = _safe_href(item.url)
            links_extra = ""
            if item.primary_research_url and item.primary_research_url != item.url:
                prim_href = _safe_href(item.primary_research_url)
                prim_lbl = primary_research_cta_label(item.primary_research_url)
                links_extra = f'<a class="src-btn sec" href="{prim_href}" target="_blank" rel="noopener">{prim_lbl} &#8599;</a>'

            reader_headline = (
                f'<h3><a href="{href_source}" style="color:#111111;text-decoration:none;" '
                f'target="_blank" rel="noopener">{safe_title}</a></h3>'
                if href_source != "#"
                else f"<h3>{safe_title}</h3>"
            )
            cards.append(
                f'<article class="story" id="item-{item_idx}">'
                f'<div class="story-meta">{safe_src} &bull; {safe_time} {score_pill} {pill_html}</div>'
                f'{reader_headline}'
                f'{breakdown_html}'
                f'{specs_html}'
                f'{kp_html}'
                f'{why_block}'
                f'{corr_html}'
                f'<div class="story-actions">'
                f'<a class="src-btn" href="{href_source}" target="_blank" rel="noopener">{src_cta} &#8599;</a>'
                f'{links_extra}'
                f'</div></article>'
            )

        sections_out.append(
            f'<section class="chapter" id="sec-{b_slug}">'
            f'<div class="chapter-bar"><h2>{b_label}</h2><span>{b_cnt} {"story" if b_cnt == 1 else "stories"}</span></div>'
            f'{"".join(cards)}</section>'
        )

    safe_title = html.escape(f"{display_name} — Mobile Reader Edition")
    safe_date = html.escape(date_str)
    safe_slot = html.escape(slot_title)
    safe_id = html.escape(briefing_id)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="light only">
<title>{safe_title} ({safe_date})</title>
<style>
:root {{ color-scheme: light only; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; padding:0; background:#F3F2EE; color:#18181B; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif; line-height:1.6; }}
.wrap {{ max-width:740px; margin:0 auto; padding:20px 14px 48px; }}
.masthead {{ background:{masthead_bg}; border:1px solid #E5E2DC; border-top:4px solid {accent}; border-radius:12px; padding:22px 22px 18px; margin-bottom:20px; }}
.kicker-row {{ display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:11px; font-weight:700; letter-spacing:0.08em; color:#52525B; text-transform:uppercase; }}
h1 {{ margin:10px 0 6px; font-family:Georgia,'Times New Roman',serif; font-size:28px; line-height:1.2; color:#111111; }}
.sub {{ margin:0 0 12px; font-size:15px; color:#3F3F46; }}
.chips {{ display:flex; flex-wrap:wrap; gap:8px; }}
.chip {{ display:inline-block; padding:5px 11px; background:#FFFFFF; border:1px solid #E2E0D8; border-radius:6px; font-size:12.5px; font-weight:600; color:#1E293B; text-decoration:none; }}
.chapter {{ margin-bottom:24px; }}
.chapter-bar {{ display:flex; justify-content:space-between; align-items:center; background:#FFFFFF; border:1px solid #E5E2DC; border-left:4px solid {accent}; border-radius:8px; padding:10px 14px; margin-bottom:12px; }}
.chapter-bar h2 {{ margin:0; font-size:13px; letter-spacing:0.06em; text-transform:uppercase; color:#111111; }}
.chapter-bar span {{ font-size:12px; color:#52525B; font-weight:600; }}
.story {{ background:#FFFFFF; border:1px solid #E5E2DC; border-radius:10px; padding:18px 20px; margin-bottom:12px; }}
.story-meta {{ font-size:12px; color:#52525B; margin-bottom:8px; }}
.macro-box {{ background:#FAF9F6; border:1px solid #E5E2DC; border-left:4px solid {accent}; border-radius:10px; padding:14px 18px; margin-bottom:18px; }}
.score-pill {{ display:inline-block; margin-left:6px; padding:1px 6px; background:#F4F4F5; border:1px solid #D4D4D8; border-radius:4px; font-size:10.5px; font-weight:700; color:#27272A; }}
.score-reason {{ margin-top:6px; font-size:12.5px; color:#52525B; }}
.sec-ctx {{ color:#3F3F46; font-size:15px; }}
.story h3 {{ margin:0 0 10px; font-family:Georgia,'Times New Roman',serif; font-size:20px; line-height:1.3; color:#111111; }}
.what {{ margin:0 0 12px; font-size:16px; line-height:1.6; color:#27272A; }}
.why-box {{ margin:0 0 12px; padding:10px 12px; background:#FAF9F6; border-left:3px solid {accent}; border-radius:4px; font-size:14.5px; line-height:1.5; color:#18181B; }}
.kp-title {{ font-size:11.5px; font-weight:700; letter-spacing:0.05em; text-transform:uppercase; color:#52525B; margin:8px 0 4px; }}
.kp {{ margin:0 0 12px 18px; padding:0; font-size:14.5px; color:#27272A; }}
.kp li {{ margin-bottom:5px; }}
.story-actions {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }}
.src-btn {{ display:inline-block; padding:6px 12px; border-radius:6px; font-size:13px; font-weight:600; text-decoration:none; background:{accent}; color:#FFFFFF; border:1px solid {accent}; }}
.src-btn.sec {{ background:#FAF9F6; color:#18181B; border-color:#DFDDD5; }}
.foot {{ text-align:center; font-size:12px; color:#71717A; margin-top:28px; }}
.foot a {{ color:{accent}; text-decoration:none; font-weight:600; }}
@media (max-width:600px) {{
  .wrap {{ padding:10px 8px 36px; }}
  .masthead {{ padding:16px; }}
  h1 {{ font-size:23px; }}
  .story {{ padding:15px 14px; }}
  .story h3 {{ font-size:18.5px; }}
}}
</style>
</head>
<body>
<div class="wrap">
<header class="masthead">
<div class="kicker-row"><span>GLOBAL AI INTEL &bull; READER VIEW</span><span>{html.escape(dateline_str)}</span></div>
<h1>{html.escape(display_name)} Briefing</h1>
<p class="sub">{safe_slot} Edition &mdash; {safe_date} ({len(ordered_items)} {upd_word})</p>
<nav class="chips">{nav_chips}</nav>
</header>
{macro_reader_html}{"".join(sections_out)}
<footer class="foot">
<p><a href="../index.html">&larr; All Editions</a> &bull; Ref: {safe_id} &bull; Light Editorial Edition</p>
</footer>
</div>
</body>
</html>"""


def _prune_and_build_reader_index(
    reader_root: Path,
    *,
    prune_days: int = 14,
    ref_now: Optional[datetime] = None,
) -> None:
    """Prune old reader editions beyond prune_days (if >0) and rebuild clean index.html."""
    editions_dir = reader_root / "editions"
    editions_dir.mkdir(parents=True, exist_ok=True)
    (reader_root / ".nojekyll").write_text("", encoding="utf-8")

    today = (ref_now or datetime.now(timezone.utc)).date()
    entries: List[Tuple[str, str, str, str]] = []

    for html_file in sorted(editions_dir.glob("*.html"), reverse=True):
        m = re.match(r"^(\d{4}-\d{2}-\d{2})-(morning|evening)-(news|tools)\.html$", html_file.name)
        if not m:
            continue
        f_date_str, f_slot, f_slug = m.groups()
        if prune_days > 0:
            try:
                f_date = date.fromisoformat(f_date_str)
                if (today - f_date).days > prune_days:
                    html_file.unlink(missing_ok=True)
                    continue
            except ValueError:
                pass
        stream_name = "News & Research" if f_slug == "news" else "Tools & Workflows"
        slot_order = "1" if f_slot == "evening" else "0"
        entries.append((f"{f_date_str}-{slot_order}", f_date_str, f_slot.capitalize(), f"{stream_name}|{html_file.name}"))

    entries.sort(key=lambda r: (r[0], r[3]), reverse=True)
    items_html = []
    for _, d_str, s_lbl, rest in entries[:40]:
        stream_name, fname = rest.split("|", 1)
        accent = "#1E3A8A" if "News" in stream_name else "#0F766E"
        items_html.append(
            f'<a class="ed-card" href="editions/{html.escape(fname)}" style="border-left:4px solid {accent};">'
            f'<span class="ed-date">{html.escape(d_str)} &bull; {html.escape(s_lbl)}</span>'
            f'<strong class="ed-title">{html.escape(stream_name)}</strong>'
            f'</a>'
        )

    empty_msg = '<p class="empty">No archived editions generated yet.</p>' if not items_html else ""
    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="light only">
<title>Global AI Intel — Archive Index</title>
<style>
:root {{ color-scheme: light only; }}
body {{ margin:0; background:#F3F2EE; color:#18181B; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif; }}
.wrap {{ max-width:680px; margin:0 auto; padding:28px 16px 48px; }}
.head {{ background:#FAF9F6; border:1px solid #E5E2DC; border-top:4px solid #1E3A8A; border-radius:12px; padding:22px; margin-bottom:20px; }}
.kicker {{ font-size:11px; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:#52525B; }}
h1 {{ margin:8px 0 6px; font-family:Georgia,'Times New Roman',serif; font-size:26px; color:#111111; }}
.sub {{ margin:0; font-size:14.5px; color:#3F3F46; }}
.ed-card {{ display:block; background:#FFFFFF; border:1px solid #E5E2DC; border-radius:8px; padding:14px 16px; margin-bottom:10px; text-decoration:none; color:#111111; }}
.ed-date {{ display:block; font-size:12px; color:#52525B; margin-bottom:3px; }}
.ed-title {{ font-family:Georgia,'Times New Roman',serif; font-size:18px; color:#111111; }}
.empty {{ color:#52525B; font-size:14px; }}
</style>
</head>
<body>
<div class="wrap">
<header class="head">
<div class="kicker">GLOBAL AI INTEL &bull; MOBILE READER ARCHIVE</div>
<h1>Recent Editions</h1>
<p class="sub">Neutral, plain-English briefings across Frontier Labs, India AI, Security, Papers & Builder Tools.</p>
</header>
{"".join(items_html)}{empty_msg}
</div>
</body>
</html>"""
    (reader_root / "index.html").write_text(redact_untrusted_pii_and_tokens(index_html), encoding="utf-8")


def _esc_md_cell(text: str) -> str:
    return " ".join(str(text).replace("|", "\\|").split())


def _render_markdown(
    *,
    stream_key: str,
    briefing_id: str,
    slot_title: str,
    date_str: str,
    items: List[NewsItem],
    bucket_counts: Dict[str, int],
    archive_items: Optional[List[NewsItem]] = None,
    macro_shift: Optional[List[str]] = None,
) -> str:
    """Render complete two-layer Markdown document (top_edition + 100% full_archive_items)."""
    meta = STREAM_METADATA[stream_key]
    display_name = meta["display_name"]
    bucket_order: List[str] = meta["bucket_order"]
    rem_archive = list(archive_items or [])

    lines: List[str] = [
        f"# Global AI Intel — {display_name}",
        "",
        f"- **Edition:** {slot_title} ({date_str})",
        f"- **Briefing ID:** `{briefing_id}`",
        f"- **Top Edition Items (`top_edition`):** {len(items)}",
        f"- **Full Drive Archive Items (`full_archive_items`):** {len(rem_archive)} (Total Preserved: {len(items) + len(rem_archive)})",
        "",
    ]

    if stream_key == STREAM_NEWS_RESEARCH and macro_shift:
        lines.append("## Today's Macro Shift")
        lines.append("")
        for b in macro_shift[:3]:
            lines.append(f"- {b}")
        lines.append("")

    lines.extend([
        "## Layer 1 — Executive Index Table",
        "",
        "| # | Bucket | Score | Source | Published (UTC) | Title | Links |",
        "|---:|:---|---:|:---|:---|:---|:---|",
    ])

    ordered_items: List[NewsItem] = []
    for bucket in bucket_order:
        for item in items:
            if item.category == bucket:
                ordered_items.append(item)

    for idx, item in enumerate(ordered_items, start=1):
        bucket_label = _esc_md_cell(BUCKET_LABELS.get(item.category, item.category))
        score_cell = f"{int(getattr(item, 'total_score', 0))}/100" if int(getattr(item, "total_score", 0)) > 0 else "-"
        source_cell = _esc_md_cell(item.source)
        pub_cell = item.published_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
        title_cell = _esc_md_cell(item.title)
        links = [f"[Source]({item.url})"]
        if item.primary_research_url and item.primary_research_url != item.url:
            links.append(f"[Primary]({item.primary_research_url})")
        lines.append(
            f"| {idx} | {bucket_label} | {score_cell} | {source_cell} | {pub_cell} | {title_cell} | {' / '.join(links)} |"
        )

    lines.extend(["", "## Layer 2 — Full Untruncated Content (`top_edition`)", ""])

    grouped: Dict[str, List[NewsItem]] = {b: [] for b in bucket_order}
    for item in ordered_items:
        grouped.setdefault(item.category, []).append(item)

    for bucket in bucket_order:
        bucket_items = grouped.get(bucket) or []
        if not bucket_items:
            continue
        lines.append(f"### {BUCKET_LABELS.get(bucket, bucket)} ({bucket_counts.get(bucket, len(bucket_items))})")
        lines.append("")
        for item in bucket_items:
            pub_iso = item.published_at.astimezone(timezone.utc).isoformat()
            truth_label = item.verification_label or assign_verification_label(item)
            lines.append(f"#### {item.title}")
            lines.append("")
            if item.corroborating_sources:
                src_line = format_cluster_source_line(item.source, item.corroborating_sources)
                lines.append(f"- **Sources:** {src_line.removeprefix('Sources: ')}")
            else:
                lines.append(f"- **Source:** {item.source} (Tier {item.tier})")
            lines.append(f"- **Verification Label:** {truth_label}")
            if int(getattr(item, "total_score", 0)) > 0:
                lines.append(
                    f"- **Signal Score:** {int(item.total_score)}/100 "
                    f"(Evidence {int(item.evidence_score)}/60 + Impact {int(item.impact_score)}/40)"
                )
                if item.score_reason:
                    lines.append(f"- **Score Reason:** {item.score_reason}")
            lines.append(f"- **Published (UTC):** {pub_iso}")
            if item.author:
                lines.append(f"- **Author:** {item.author}")
            lines.append(f"- **URL:** {item.url}")
            if item.primary_research_url and item.primary_research_url != item.url:
                lines.append(f"- **Primary Research / Repo:** {item.primary_research_url}")
            impact_line = item.real_impact_catch or item.why_it_matters
            if impact_line:
                lines.append(f"- **Real Impact & Catch:** {impact_line}")
            if item.key_points:
                lines.append("- **Key Points:**")
                for kp in item.key_points:
                    lines.append(f"  - {kp}")
            lines.append("")
            lines.append("<details>")
            lines.append("<summary>Full Untruncated Text</summary>")
            lines.append("")
            lines.append(item.full_content or item.short_overview or item.title)
            if item.corroborating_sources:
                lines.append("")
                lines.append("#### Additional Context From Other Sources")
                lines.append("")
                for cs in item.corroborating_sources:
                    cs_src = cs.get("source") or "Secondary Outlet"
                    cs_title = cs.get("title") or item.title
                    cs_url = cs.get("url") or item.url
                    cs_pub = cs.get("published_at") or ""
                    cs_exc = cs.get("excerpt") or cs_title
                    lines.append(f"- **{cs_src}** ([{cs_title}]({cs_url}), {cs_pub}): {cs_exc}")
            lines.append("")
            lines.append("</details>")
            lines.append("")

    if rem_archive:
        lines.extend([
            "## Full Archive Items (`full_archive_items` — Remaining Admitted & Scored Raw Intelligence)",
            "",
        ])
        for idx, arc in enumerate(rem_archive, start=1):
            pub_iso = arc.published_at.astimezone(timezone.utc).isoformat()
            truth_label = arc.verification_label or assign_verification_label(arc)
            lines.append(f"### Archive #{idx}: {arc.title}")
            lines.append("")
            lines.append(f"- **Bucket:** {BUCKET_LABELS.get(arc.category, arc.category)}")
            lines.append(f"- **Source:** {arc.source} (Tier {arc.tier})")
            lines.append(f"- **Verification Label:** {truth_label}")
            if int(getattr(arc, "total_score", 0)) > 0:
                lines.append(
                    f"- **Signal Score:** {int(arc.total_score)}/100 "
                    f"(Evidence {int(arc.evidence_score)}/60 + Impact {int(arc.impact_score)}/40)"
                )
            if getattr(arc, "score_reason", ""):
                lines.append(f"- **Score Reason:** {arc.score_reason}")
            lines.append(f"- **Published (UTC):** {pub_iso}")
            lines.append(f"- **URL:** {arc.url}")
            if arc.primary_research_url and arc.primary_research_url != arc.url:
                lines.append(f"- **Primary Research / Repo:** {arc.primary_research_url}")
            lines.append("")
            lines.append(arc.full_content or arc.short_overview or arc.title)
            lines.append("")

    return "\n".join(lines)


def _render_json(
    *,
    stream_key: str,
    briefing_id: str,
    slot: str,
    date_str: str,
    items: List[NewsItem],
    bucket_counts: Dict[str, int],
    now: datetime,
    archive_items: Optional[List[NewsItem]] = None,
    macro_shift: Optional[List[str]] = None,
) -> str:
    """Render complete two-layer structured JSON export (top_edition + 100% full_archive_items)."""
    meta = STREAM_METADATA[stream_key]
    top_dicts = [item.to_dict() for item in items]
    archive_dicts = [item.to_dict() for item in (archive_items or [])]
    payload: Dict[str, Any] = {
        "briefing_id": briefing_id,
        "stream": stream_key,
        "stream_label": meta["display_name"],
        "slot": slot,
        "date": date_str,
        "generated_at": now.astimezone(timezone.utc).isoformat(),
        "count": len(top_dicts),
        "top_count": len(top_dicts),
        "archive_count": len(archive_dicts),
        "total_preserved_count": len(top_dicts) + len(archive_dicts),
        "bucket_counts": bucket_counts,
        "macro_shift": list(macro_shift or []) if stream_key == STREAM_NEWS_RESEARCH else [],
        "top_edition": top_dicts,
        "full_archive_items": archive_dicts,
        "items": top_dicts,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def format_dual_streams(
    items: List[NewsItem],
    *,
    slot: str,
    output_dir: Path,
    now: Optional[datetime] = None,
    notices: Optional[List[str]] = None,
    health_alerts: Optional[List[str]] = None,
    reader_dir: Optional[Path] = None,
    reader_base_url: str = DEFAULT_READER_BASE_URL,
    enable_reader_links: Optional[bool] = None,
    prune_reader_days: int = 14,
    archive_items: Optional[List[NewsItem]] = None,
    macro_shift: Optional[List[str]] = None,
) -> Dict[str, StreamBundle]:
    """Partition admitted items into Dual Streams and write Gmail HTML, Deep Reader View, 2-layer MD & JSON."""
    ref_now = now or datetime.now(timezone.utc)
    ist_now = ref_now.astimezone(timezone(timedelta(hours=5, minutes=30)))
    date_str = ist_now.strftime("%Y-%m-%d")
    slot_clean = slot.strip().lower()
    if slot_clean not in {"morning", "evening"}:
        raise ValueError(f"Unsupported slot {slot!r}; expected 'morning' or 'evening'")
    slot_title = slot_clean.capitalize()
    dateline_str = f"{ist_now.strftime('%b %d, %Y').upper()} \u00b7 {slot_title.upper()} EDITION"

    output_dir.mkdir(parents=True, exist_ok=True)
    effective_reader_root = reader_dir if reader_dir is not None else (output_dir / "reader")
    editions_dir = effective_reader_root / "editions"
    editions_dir.mkdir(parents=True, exist_ok=True)
    emit_reader_urls = is_reader_view_enabled() if enable_reader_links is None else enable_reader_links
    base_url = reader_base_url.rstrip("/")

    bundles: Dict[str, StreamBundle] = {}

    for stream_key, meta in STREAM_METADATA.items():
        stream_items = [item for item in items if item.stream == stream_key]
        for it in stream_items:
            if not it.verification_label:
                assign_verification_label(it)
        bucket_counts: Dict[str, int] = {}
        for item in stream_items:
            bucket_counts[item.category] = bucket_counts.get(item.category, 0) + 1

        # Deterministic bucket ordering + defensive canonical-URL dedup
        bucket_order: List[str] = meta["bucket_order"]
        ordered_items: List[NewsItem] = []
        seen_top_urls: Set[str] = set()
        for b in bucket_order:
            for it in stream_items:
                if it.category != b:
                    continue
                nu = normalize_url(it.url)
                if nu and nu in seen_top_urls:
                    continue
                if nu:
                    seen_top_urls.add(nu)
                ordered_items.append(it)
        bucket_counts = {}
        for item in ordered_items:
            bucket_counts[item.category] = bucket_counts.get(item.category, 0) + 1
        item_anchor_map = {id(it): idx for idx, it in enumerate(ordered_items, start=1)}

        top_ids = {id(it) for it in ordered_items}
        top_norm_urls = {normalize_url(it.url) for it in ordered_items if it.url}
        seen_archive_urls = set(top_norm_urls)
        stream_archive: List[NewsItem] = []
        for arc in archive_items or []:
            if arc.stream != stream_key:
                continue
            if id(arc) in top_ids:
                continue
            norm_u = normalize_url(arc.url)
            if norm_u and norm_u in seen_archive_urls:
                continue
            if norm_u:
                seen_archive_urls.add(norm_u)
            if not arc.verification_label:
                assign_verification_label(arc)
            stream_archive.append(arc)

        stream_macro = (
            list(macro_shift or []) if stream_key == STREAM_NEWS_RESEARCH else []
        )

        briefing_id = f"{meta['id_prefix']}-{date_str}-{slot_clean}"
        display_name = meta["display_name"]
        update_word = "Update" if len(ordered_items) == 1 else "Updates"
        subject = strip_decorative_emojis(
            redact_untrusted_pii_and_tokens(
                f"[Global AI Intel — {display_name}] {slot_title} ({date_str}) "
                f"— {len(ordered_items)} {update_word} [ID: {briefing_id}]"
            )
        )

        slug = meta["file_slug"]
        html_path = output_dir / f"briefing_{slug}_{date_str}_{slot_clean}.html"
        md_path = output_dir / f"briefing_{slug}_{date_str}_{slot_clean}.md"
        json_path = output_dir / f"briefing_{slug}_{date_str}_{slot_clean}.json"

        reader_filename = f"{date_str}-{slot_clean}-{slug}.html"
        reader_file_path = editions_dir / reader_filename
        reader_edition_url = (
            f"{base_url}/editions/{reader_filename}" if emit_reader_urls else None
        )

        html_content = redact_untrusted_pii_and_tokens(_render_html_within_budget(
            stream_key=stream_key,
            briefing_id=briefing_id,
            slot_title=slot_title,
            date_str=date_str,
            dateline_str=dateline_str,
            items=ordered_items,
            item_anchor_map=item_anchor_map,
            bucket_counts=bucket_counts,
            notices=notices,
            health_alerts=health_alerts,
            reader_edition_url=reader_edition_url,
            macro_shift=stream_macro,
        ))
        md_content = redact_untrusted_pii_and_tokens(_render_markdown(
            stream_key=stream_key,
            briefing_id=briefing_id,
            slot_title=slot_title,
            date_str=date_str,
            items=ordered_items,
            bucket_counts=bucket_counts,
            archive_items=stream_archive,
            macro_shift=stream_macro,
        ))
        json_content = redact_untrusted_pii_and_tokens(_render_json(
            stream_key=stream_key,
            briefing_id=briefing_id,
            slot=slot_clean,
            date_str=date_str,
            items=ordered_items,
            bucket_counts=bucket_counts,
            now=ref_now,
            archive_items=stream_archive,
            macro_shift=stream_macro,
        ))

        written_reader_path: Optional[Path] = None
        if ordered_items or stream_archive:
            html_path.write_bytes(html_content.encode("utf-8"))
            md_path.write_bytes(md_content.encode("utf-8"))
            json_path.write_bytes(json_content.encode("utf-8"))
            reader_html = redact_untrusted_pii_and_tokens(_render_reader_view_html(
                stream_key=stream_key,
                briefing_id=briefing_id,
                slot_title=slot_title,
                date_str=date_str,
                dateline_str=dateline_str,
                ordered_items=ordered_items,
                bucket_counts=bucket_counts,
                macro_shift=stream_macro,
            ))
            reader_file_path.write_bytes(reader_html.encode("utf-8"))
            written_reader_path = reader_file_path

        bundles[stream_key] = StreamBundle(
            stream_key=stream_key,
            display_name=display_name,
            subject=subject,
            briefing_id=briefing_id,
            item_count=len(ordered_items),
            bucket_counts=bucket_counts,
            html_content=html_content,
            markdown_content=md_content,
            json_content=json_content,
            html_path=html_path,
            markdown_path=md_path,
            json_path=json_path,
            reader_path=written_reader_path,
            reader_url=reader_edition_url,
        )

    _prune_and_build_reader_index(
        effective_reader_root,
        prune_days=prune_reader_days,
        ref_now=ref_now,
    )

    return bundles
