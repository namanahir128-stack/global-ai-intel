"""Dual-stream strict light-mode editorial HTML (<65KB), Markdown, and JSON formatter."""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src.decision_gate import assign_verification_label
from src.models import (
    BUCKET_GLOBAL_LABS,
    BUCKET_INDIA_AI,
    BUCKET_LABELS,
    BUCKET_RESEARCH_PAPERS,
    BUCKET_SECURITY_POLICY,
    BUCKET_TOOLS_WORKFLOWS,
    STREAM_NEWS_RESEARCH,
    STREAM_TOOLS_WORKFLOWS,
    NewsItem,
    format_cluster_source_line,
)
from src.security import strip_markdown_formatting, truncate_on_word_boundary

MAX_HTML_BYTES = 61_500  # Strict safety headroom below 62 KB (63,488 bytes) and Gmail clip limit

STREAM_METADATA: Dict[str, Dict[str, Any]] = {
    STREAM_NEWS_RESEARCH: {
        "display_name": "News & Research",
        "file_slug": "news",
        "id_prefix": "GAI-NEWS",
        "accent_color": "#1D4ED8",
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
        "bucket_order": [
            BUCKET_TOOLS_WORKFLOWS,
        ],
    },
}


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

    @property
    def html_bytes(self) -> int:
        return len(self.html_content.encode("utf-8"))

    @property
    def markdown_bytes(self) -> int:
        return len(self.markdown_content.encode("utf-8"))


def _safe_href(url: Optional[str]) -> str:
    """Permit only http/https links in HTML href attributes."""
    if not url:
        return "#"
    clean = str(url).strip()
    if clean.lower().startswith(("http://", "https://")):
        return html.escape(clean, quote=True)
    return "#"


def _build_preheader(display_name: str, slot_title: str, date_str: str, items: List[NewsItem], bucket_counts: Dict[str, int]) -> str:
    """Create a 50-100 character hidden Gmail preheader summarizing counts."""
    count = len(items)
    if display_name == "News & Research":
        parts = [
            f"{BUCKET_LABELS.get(b, b).split(' ')[0]} {bucket_counts[b]}"
            for b in STREAM_METADATA[STREAM_NEWS_RESEARCH]["bucket_order"]
            if bucket_counts.get(b, 0) > 0
        ]
        summary = ", ".join(parts) if parts else "Verified updates"
        text = f"{slot_title} briefing ({date_str}): {count} updates ({summary})."
    else:
        text = f"{slot_title} Tools briefing ({date_str}): {count} releases, repos & workflows."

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


def _render_html_shell(
    *,
    stream_key: str,
    briefing_id: str,
    slot_title: str,
    date_str: str,
    items_to_render: List[NewsItem],
    total_count: int,
    bucket_counts: Dict[str, int],
    overview_limit: int,
    truncated_notice: Optional[str],
    editorial_notices: Optional[List[str]] = None,
    health_alerts: Optional[List[str]] = None,
) -> str:
    """Render light-only table-based Gmail-safe HTML editorial sheet."""
    meta = STREAM_METADATA[stream_key]
    display_name = meta["display_name"]
    accent = meta["accent_color"]
    bucket_order: List[str] = meta["bucket_order"]
    preheader = _build_preheader(display_name, slot_title, date_str, items_to_render, bucket_counts)

    # Group visible items by bucket preserving order
    grouped: Dict[str, List[NewsItem]] = {b: [] for b in bucket_order}
    for item in items_to_render:
        grouped.setdefault(item.category, []).append(item)

    bucket_pills = " &middot; ".join(
        f"{html.escape(BUCKET_LABELS.get(b, b))}: {bucket_counts.get(b, 0)}"
        for b in bucket_order
        if bucket_counts.get(b, 0) > 0
    )

    sections_html: List[str] = []
    for bucket in bucket_order:
        bucket_items = grouped.get(bucket) or []
        if not bucket_items:
            continue
        bucket_label = html.escape(BUCKET_LABELS.get(bucket, bucket))
        bucket_total = bucket_counts.get(bucket, len(bucket_items))

        rows_html: List[str] = []
        for idx, item in enumerate(bucket_items):
            is_last = idx == len(bucket_items) - 1
            border_style = "border-bottom:1px solid #E4E4E7;" if not is_last else ""
            safe_title = html.escape(item.title)
            source_line = format_cluster_source_line(item.source, item.corroborating_sources)
            safe_source = html.escape(source_line)
            safe_time = html.escape(_format_ist_timestamp(item.published_at))
            label_text = (item.verification_label or assign_verification_label(item)).replace("UNCONFIRMED", "")
            safe_label = html.escape(label_text)
            overview_clean = strip_markdown_formatting(item.short_overview or item.full_content)
            overview_text = truncate_on_word_boundary(overview_clean, overview_limit)
            omit_overview = (
                not overview_text.strip()
                or (
                    not item.source.startswith("YouTube (")
                    and _is_title_repeat_overview(item.title, overview_text)
                )
            )
            overview_html = (
                ""
                if omit_overview
                else (
                    '<p style="margin:0 0 6px 0;font-size:16px;line-height:1.55;color:#18181B;text-align:left;">'
                    f"{html.escape(overview_text)}</p>"
                )
            )
            href_source = _safe_href(item.url)

            if len(item.url) > 140:
                headline_html = (
                    f'<h3 style="margin:0 0 6px 0;font-size:18px;line-height:1.35;'
                    f'font-weight:700;color:#111111;text-align:left;">{safe_title}</h3>'
                )
            else:
                headline_html = (
                    f'<h3 style="margin:0 0 6px 0;font-size:18px;line-height:1.35;'
                    f'font-weight:700;color:#111111;text-align:left;">'
                    f'<a href="{href_source}" style="color:#111111;text-decoration:none;">{safe_title}</a></h3>'
                )

            links_parts = [
                f'<a href="{href_source}" style="color:{accent};text-decoration:underline;font-weight:600;">Read Source</a>'
            ]
            if item.primary_research_url and item.primary_research_url != item.url:
                href_primary = _safe_href(item.primary_research_url)
                prim_label = "Paper" if "arxiv.org" in item.primary_research_url else "Paper / Repo"
                links_parts.append(
                    f'<a href="{href_primary}" style="color:{accent};text-decoration:underline;font-weight:600;">{prim_label}</a>'
                )

            links_row = " &bull; ".join(links_parts)
            badge_html = (
                f'<span style="display:inline-block;margin-left:6px;padding:1px 5px;'
                f'background-color:#F4F4F5;border:1px solid #E4E4E7;border-radius:3px;'
                f'font-size:11px;line-height:1.3;font-weight:600;letter-spacing:0.04em;'
                f'text-transform:uppercase;color:#3F3F46;">{safe_label}</span>'
            )

            rows_html.append(
                f'<tr><td style="padding:14px 0;{border_style}text-align:left;vertical-align:top;">'
                f'<div style="font-size:12px;line-height:1.4;color:#52525B;margin:0 0 6px 0;text-align:left;">'
                f'{safe_source} &bull; {safe_time} {badge_html}</div>'
                f'{headline_html}'
                f'{overview_html}'
                f'<div style="margin:0;font-size:14px;line-height:1.4;text-align:left;">{links_row}</div>'
                f'</td></tr>'
            )

        sections_html.append(
            f"""<tr>
<td style="padding: 24px 32px 8px 32px; background-color: #FFFFFF; text-align: left;" class="mobile-pad">
<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="100%">
<tr>
<td style="padding: 0 0 8px 0; border-bottom: 2px solid #E4E4E7; text-align: left;">
<h2 style="margin: 0; font-size: 13px; line-height: 1.4; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #52525B; text-align: left;">
{bucket_label} ({bucket_total})
</h2>
</td>
</tr>
{''.join(rows_html)}
</table>
</td>
</tr>"""
        )

    combined_notices: List[str] = [n for n in (editorial_notices or []) if n and n.strip()]
    if truncated_notice:
        combined_notices.append(truncated_notice)

    notice_html = ""
    if combined_notices:
        notice_blocks = "".join(
            f'<p style="margin: 0 0 8px 0; padding: 12px 16px; background-color: #F8F9FA; border-left: 3px solid {accent}; font-size: 14px; line-height: 1.5; color: #18181B; text-align: left;">'
            f"{html.escape(note)}</p>"
            for note in combined_notices
        )
        notice_html = f"""<tr>
<td style="padding: 12px 32px 0 32px; background-color: #FFFFFF; text-align: left;" class="mobile-pad">
{notice_blocks}
</td>
</tr>"""

    safe_subject_title = html.escape(f"{display_name} Briefing")
    safe_date_line = html.escape(f"{slot_title} Edition — {date_str} ({total_count} Updates)")
    safe_id = html.escape(briefing_id)

    clean_health_alerts = [a.strip() for a in (health_alerts or []) if a and a.strip()]
    health_footer_html = "".join(
        f'<p style="margin: 6px 0 0 0; font-size: 11px; line-height: 1.45; color: #71717A; text-align: left;">'
        f"{html.escape(alert)}</p>"
        for alert in clean_health_alerts
    )

    return f"""<!DOCTYPE html>
<html lang="en" xmlns="http://www.w3.org/1999/xhtml">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="light only">
<meta name="supported-color-schemes" content="light only">
<title>{safe_subject_title} — {html.escape(date_str)}</title>
<style>
:root {{
  color-scheme: light only;
  supported-color-schemes: light only;
}}
body, table, td {{
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
}}
@media only screen and (max-width: 640px) {{
  .email-container {{
    width: 100% !important;
  }}
  .mobile-pad {{
    padding-left: 20px !important;
    padding-right: 20px !important;
  }}
}}
</style>
</head>
<body bgcolor="#F8F9FA" style="margin: 0; padding: 0; background-color: #F8F9FA; color: #18181B; -webkit-text-size-adjust: 100%;">
<div style="display: none; max-height: 0; overflow: hidden; opacity: 0; mso-hide: all; font-size: 1px; line-height: 1px; color: #F8F9FA;">
{html.escape(preheader)}
</div>
<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="100%" bgcolor="#F8F9FA" style="background-color: #F8F9FA;">
<tr>
<td align="center" style="padding: 24px 12px;">
<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="620" class="email-container" bgcolor="#FFFFFF" style="width: 100%; max-width: 620px; background-color: #FFFFFF; border-top: 3px solid {accent};">
<tr>
<td style="padding: 28px 32px 16px 32px; background-color: #FFFFFF; border-bottom: 1px solid #E4E4E7; text-align: left;" class="mobile-pad">
<div style="font-size: 11px; line-height: 1.4; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #52525B; margin: 0 0 8px 0; text-align: left;">
GLOBAL AI INTEL &nbsp;&bull;&nbsp; {safe_id}
</div>
<h1 style="margin: 0 0 8px 0; font-size: 24px; line-height: 1.25; font-weight: 700; color: #111111; text-align: left;">
{safe_subject_title}
</h1>
<p style="margin: 0 0 10px 0; font-size: 15px; line-height: 1.5; color: #18181B; text-align: left;">
{safe_date_line}
</p>
<div style="font-size: 13px; line-height: 1.5; color: #52525B; text-align: left;">
{bucket_pills}
</div>
</td>
</tr>
{notice_html}
{''.join(sections_html)}
<tr>
<td style="padding: 24px 32px 28px 32px; background-color: #F8F9FA; border-top: 1px solid #E4E4E7; text-align: left;" class="mobile-pad">
<p style="margin: 0 0 6px 0; font-size: 13px; line-height: 1.5; color: #52525B; text-align: left;">
Full untruncated articles, abstracts, and machine-readable metadata are attached as Markdown (.md) and JSON (.json).
</p>
<p style="margin: 0; font-size: 12px; line-height: 1.5; color: #52525B; text-align: left;">
Global AI Intel &bull; Zero-LLM Factual Edition &bull; Ref: {safe_id}
</p>{health_footer_html}
</td>
</tr>
</table>
</td>
</tr>
</table>
</body>
</html>
"""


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

    # Trim one item at a time from whichever bucket currently has the most inline slots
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
    items: List[NewsItem],
    bucket_counts: Dict[str, int],
    notices: Optional[List[str]] = None,
    health_alerts: Optional[List[str]] = None,
) -> str:
    """Guarantee HTML output stays strictly under 62 KB with balanced per-bucket representation."""
    for overview_limit in (220, 140, 90):
        candidate = _render_html_shell(
            stream_key=stream_key,
            briefing_id=briefing_id,
            slot_title=slot_title,
            date_str=date_str,
            items_to_render=items,
            total_count=len(items),
            bucket_counts=bucket_counts,
            overview_limit=overview_limit,
            truncated_notice=None,
            editorial_notices=notices,
            health_alerts=health_alerts,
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
            items_to_render=subset,
            total_count=len(items),
            bucket_counts=bucket_counts,
            overview_limit=140,
            truncated_notice=notice,
            editorial_notices=notices,
            health_alerts=health_alerts,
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
        items_to_render=select_round_robin_subset(items, bucket_order, min_floor),
        total_count=len(items),
        bucket_counts=bucket_counts,
        overview_limit=80,
        truncated_notice="See attached .md and .json files for full untruncated briefing.",
        editorial_notices=notices,
        health_alerts=health_alerts,
    )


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
) -> str:
    """Render complete two-layer Markdown document with 100% untruncated content."""
    meta = STREAM_METADATA[stream_key]
    display_name = meta["display_name"]
    bucket_order: List[str] = meta["bucket_order"]

    lines: List[str] = [
        f"# Global AI Intel — {display_name}",
        "",
        f"- **Edition:** {slot_title} ({date_str})",
        f"- **Briefing ID:** `{briefing_id}`",
        f"- **Total Updates:** {len(items)}",
        "",
        "## Layer 1 — Executive Index Table",
        "",
        "| # | Bucket | Source | Published (UTC) | Title | Links |",
        "|---:|:---|:---|:---|:---|:---|",
    ]

    ordered_items: List[NewsItem] = []
    for bucket in bucket_order:
        for item in items:
            if item.category == bucket:
                ordered_items.append(item)

    for idx, item in enumerate(ordered_items, start=1):
        bucket_label = _esc_md_cell(BUCKET_LABELS.get(item.category, item.category))
        source_cell = _esc_md_cell(item.source)
        pub_cell = item.published_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
        title_cell = _esc_md_cell(item.title)
        links = [f"[Source]({item.url})"]
        if item.primary_research_url and item.primary_research_url != item.url:
            links.append(f"[Primary]({item.primary_research_url})")
        lines.append(
            f"| {idx} | {bucket_label} | {source_cell} | {pub_cell} | {title_cell} | {' / '.join(links)} |"
        )

    lines.extend(["", "## Layer 2 — Full Untruncated Content", ""])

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
            lines.append(f"- **Published (UTC):** {pub_iso}")
            if item.author:
                lines.append(f"- **Author:** {item.author}")
            lines.append(f"- **URL:** {item.url}")
            if item.primary_research_url and item.primary_research_url != item.url:
                lines.append(f"- **Primary Research / Repo:** {item.primary_research_url}")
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
) -> str:
    """Render complete structured JSON export with zero truncation."""
    meta = STREAM_METADATA[stream_key]
    payload = {
        "briefing_id": briefing_id,
        "stream": stream_key,
        "stream_label": meta["display_name"],
        "slot": slot,
        "date": date_str,
        "generated_at": now.astimezone(timezone.utc).isoformat(),
        "count": len(items),
        "bucket_counts": bucket_counts,
        "items": [item.to_dict() for item in items],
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
) -> Dict[str, StreamBundle]:
    """Partition admitted items into Dual Streams and write HTML, MD, and JSON files."""
    ref_now = now or datetime.now(timezone.utc)
    ist_now = ref_now.astimezone(timezone(timedelta(hours=5, minutes=30)))
    date_str = ist_now.strftime("%Y-%m-%d")
    slot_clean = slot.strip().lower()
    if slot_clean not in {"morning", "evening"}:
        raise ValueError(f"Unsupported slot {slot!r}; expected 'morning' or 'evening'")
    slot_title = slot_clean.capitalize()

    output_dir.mkdir(parents=True, exist_ok=True)
    bundles: Dict[str, StreamBundle] = {}

    for stream_key, meta in STREAM_METADATA.items():
        stream_items = [item for item in items if item.stream == stream_key]
        for it in stream_items:
            if not it.verification_label:
                assign_verification_label(it)
        bucket_counts: Dict[str, int] = {}
        for item in stream_items:
            bucket_counts[item.category] = bucket_counts.get(item.category, 0) + 1

        briefing_id = f"{meta['id_prefix']}-{date_str}-{slot_clean}"
        display_name = meta["display_name"]
        subject = (
            f"[Global AI Intel — {display_name}] {slot_title} ({date_str}) "
            f"— {len(stream_items)} Updates [ID: {briefing_id}]"
        )

        slug = meta["file_slug"]
        html_path = output_dir / f"briefing_{slug}_{date_str}_{slot_clean}.html"
        md_path = output_dir / f"briefing_{slug}_{date_str}_{slot_clean}.md"
        json_path = output_dir / f"briefing_{slug}_{date_str}_{slot_clean}.json"

        html_content = _render_html_within_budget(
            stream_key=stream_key,
            briefing_id=briefing_id,
            slot_title=slot_title,
            date_str=date_str,
            items=stream_items,
            bucket_counts=bucket_counts,
            notices=notices,
            health_alerts=health_alerts,
        )
        md_content = _render_markdown(
            stream_key=stream_key,
            briefing_id=briefing_id,
            slot_title=slot_title,
            date_str=date_str,
            items=stream_items,
            bucket_counts=bucket_counts,
        )
        json_content = _render_json(
            stream_key=stream_key,
            briefing_id=briefing_id,
            slot=slot_clean,
            date_str=date_str,
            items=stream_items,
            bucket_counts=bucket_counts,
            now=ref_now,
        )

        if stream_items:
            html_path.write_bytes(html_content.encode("utf-8"))
            md_path.write_bytes(md_content.encode("utf-8"))
            json_path.write_bytes(json_content.encode("utf-8"))

        bundles[stream_key] = StreamBundle(
            stream_key=stream_key,
            display_name=display_name,
            subject=subject,
            briefing_id=briefing_id,
            item_count=len(stream_items),
            bucket_counts=bucket_counts,
            html_content=html_content,
            markdown_content=md_content,
            json_content=json_content,
            html_path=html_path,
            markdown_path=md_path,
            json_path=json_path,
        )

    return bundles
