"""Pre-delivery strict invariant verification for generated dual-stream briefings."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from bs4 import BeautifulSoup

from src.dedup import normalize_url
from src.fetcher import is_sponsored_item, is_trivial_pr
from src.formatter import StreamBundle
from src.models import BUCKET_LABELS, NewsItem
from src.security import (
    UNTRUSTED_CONSUMER_EMAIL_RE,
    UNTRUSTED_SECRET_TOKEN_RE,
    UNTRUSTED_WINDOWS_USER_PATH_RE,
)

logger = logging.getLogger(__name__)

MAX_INLINE_HTML_BYTES = 63_488  # Strictly < 62 KB (safe headroom below Gmail clipping)

_RAW_MD_HEADING_RE = re.compile(r"(?:^|\s)(?:#{2,6}\s+|#\s+(?=[A-Za-z*]))")
_RAW_MD_BOLD_RE = re.compile(r"\*\*")
_TEST_PR_TAG_RE = re.compile(r"\[test\]", re.I)
_SPONSORED_BY_RE = re.compile(r"\bsponsored\s+by\b", re.I)
_BROKEN_ABBREV_TAIL_RE = re.compile(
    r"(?:(?:,\s*|\b(?:and|or|with|from|at|by|for)\s+)the\s+U\.(?:S|K)\.|"
    r"\b(?:e\.g|i\.e|vs|Dr|Mr|Mrs|Ms|Prof)\.)\s*$",
    re.I,
)
_LEAKED_BACKEND_TELEMETRY_RE = re.compile(
    r"(?:sticky\s+failover|remaining\s+chunks|\[internal\s+synthesis\s+telemetry\]|"
    r"decisions\s+api\s+fallback\s+triggered|deterministic\s+fallback\s+used\s+for|"
    r"skipped\s+gemini-[a-z0-9.-]+\s+for)",
    re.I,
)


def _check_unredacted_pii_or_secrets(surface: str, text: str, stream_key: str, failures: List[str]) -> None:
    """Block personal emails, local user paths, or secret-shaped tokens before CI commits or delivery."""
    if UNTRUSTED_CONSUMER_EMAIL_RE.search(text):
        failures.append(f"[{stream_key}] Unredacted personal email leaked into {surface}")
    if UNTRUSTED_WINDOWS_USER_PATH_RE.search(text):
        failures.append(f"[{stream_key}] Personal user path leaked into {surface}")
    if UNTRUSTED_SECRET_TOKEN_RE.search(text):
        failures.append(f"[{stream_key}] Secret-shaped token leaked into {surface}")


class QualityGuardError(RuntimeError):
    """Raised when generated HTML/MD/JSON output violates pre-delivery quality invariants."""

    def __init__(self, failures: List[str]) -> None:
        self.failures = list(failures)
        summary = "; ".join(failures[:6])
        if len(failures) > 6:
            summary = f"{summary} (+{len(failures) - 6} more)"
        super().__init__(f"Pre-delivery Quality Guard failed: {summary}")


@dataclass
class QualityReport:
    passed: bool
    streams_checked: List[str] = field(default_factory=list)
    failures: List[str] = field(default_factory=list)


def _check_html_structure(bundle: StreamBundle, failures: List[str]) -> None:
    """Validate HTML size ceiling, non-empty bucket rendering, labels, and Markdown cleanliness."""
    html_bytes = len(bundle.html_content.encode("utf-8"))
    if html_bytes >= MAX_INLINE_HTML_BYTES:
        failures.append(
            f"[{bundle.stream_key}] Inline HTML size {html_bytes} bytes >= {MAX_INLINE_HTML_BYTES} byte limit"
        )

    soup = BeautifulSoup(bundle.html_content, "lxml")

    # Anti-slop & light-only Gmail CSS verification
    low_html = bundle.html_content.lower()
    for banned_css in (
        "prefers-color-scheme: dark",
        "linear-gradient",
        "radial-gradient",
        "box-shadow",
        "backdrop-filter",
        "var(--",
    ):
        if banned_css in low_html:
            failures.append(f"[{bundle.stream_key}] Forbidden CSS construct in Gmail HTML: {banned_css!r}")
    if re.search(r"display\s*:\s*(?:flex|grid)\b|(?<![a-z-])gap\s*:", low_html):
        failures.append(f"[{bundle.stream_key}] Forbidden flex/grid/gap layout in Gmail HTML")
    for emoji in ("🚀", "✨", "🔥", "🤖", "⚡"):
        if emoji in bundle.html_content:
            failures.append(f"[{bundle.stream_key}] Forbidden decorative emoji in Gmail HTML: {emoji!r}")

    telemetry_leak = _LEAKED_BACKEND_TELEMETRY_RE.search(bundle.html_content)
    if telemetry_leak:
        failures.append(
            f"[{bundle.stream_key}] Backend telemetry leaked into Gmail HTML: {telemetry_leak.group(0)!r}"
        )
    _check_unredacted_pii_or_secrets("Gmail HTML", bundle.html_content, bundle.stream_key, failures)
    if bundle.reader_path is not None and bundle.reader_path.exists():
        reader_html = bundle.reader_path.read_text(encoding="utf-8", errors="ignore")
        reader_leak = _LEAKED_BACKEND_TELEMETRY_RE.search(reader_html)
        if reader_leak:
            failures.append(
                f"[{bundle.stream_key}] Backend telemetry leaked into Reader View HTML: {reader_leak.group(0)!r}"
            )
        _check_unredacted_pii_or_secrets("Reader View HTML", reader_html, bundle.stream_key, failures)
        reader_index = bundle.reader_path.parent.parent / "index.html"
        if reader_index.exists():
            _check_unredacted_pii_or_secrets(
                "Reader Index HTML",
                reader_index.read_text(encoding="utf-8", errors="ignore"),
                bundle.stream_key,
                failures,
            )

    # Verify every active bucket has at least 1 inline story card rendered
    heading_texts = [h2.get_text(" ", strip=True) for h2 in soup.find_all("h2")]
    for bucket, count in bundle.bucket_counts.items():
        if count <= 0:
            continue
        expected_label = BUCKET_LABELS.get(bucket, bucket)
        matched_heading = any(
            h.startswith(expected_label) or expected_label in h for h in heading_texts
        )
        if not matched_heading:
            failures.append(
                f"[{bundle.stream_key}] Active bucket {bucket} ({count} items) missing from inline HTML"
            )

    # Verify zero empty <p></p> tags in rendered HTML
    empty_p_count = sum(1 for p_el in soup.find_all("p") if not p_el.get_text(" ", strip=True))
    if empty_p_count > 0:
        failures.append(
            f"[{bundle.stream_key}] Rendered HTML contains {empty_p_count} empty <p></p> tag(s)"
        )

    # Check inline card overview <p> tags inside leaf card cells (ignoring container layout tables)
    story_paragraphs = []
    for td in soup.find_all("td"):
        if td.find("h3") and not td.find("table"):
            story_paragraphs.extend(td.find_all("p"))
    if not story_paragraphs:
        story_paragraphs = [
            p for p in soup.find_all("p")
            if "story" in (p.get("class") or []) or not p.find_parent("footer")
        ]

    for p_tag in story_paragraphs:
        text = p_tag.get_text(" ", strip=True)
        if _RAW_MD_HEADING_RE.search(text) or _RAW_MD_BOLD_RE.search(text):
            failures.append(
                f"[{bundle.stream_key}] Raw Markdown token leaked into HTML <p>: {text[:100]!r}"
            )
            break
        if text.endswith("...") or text.endswith("…"):
            failures.append(
                f"[{bundle.stream_key}] Mid-sentence ellipsis cutoff in HTML story <p>: {text[-60:]!r}"
            )
            break
        if _BROKEN_ABBREV_TAIL_RE.search(text):
            failures.append(
                f"[{bundle.stream_key}] Broken abbreviation fragment at end of HTML story <p>: {text[-60:]!r}"
            )
            break
        if re.search(r'(?:[^.]\.\.|[.!?]["”’]\.)\s*$', text):
            failures.append(
                f"[{bundle.stream_key}] Double punctuation glitch at end of HTML story <p>: {text[-50:]!r}"
            )
            break

    # Verify ZERO 'UNCONFIRMED' in badge spans
    for span in soup.find_all("span"):
        span_text = span.get_text(" ", strip=True)
        if "unconfirmed" in span_text.lower():
            failures.append(f"[{bundle.stream_key}] Forbidden 'UNCONFIRMED' HTML label: {span_text!r}")

    # Verify headline titles inside <h3> contain no sponsored-by or [Test] leaks
    for h3 in soup.find_all("h3"):
        h3_text = h3.get_text(" ", strip=True)
        if _SPONSORED_BY_RE.search(h3_text) or _TEST_PR_TAG_RE.search(h3_text):
            failures.append(
                f"[{bundle.stream_key}] Forbidden sponsored/[Test] headline leaked in HTML: {h3_text!r}"
            )


def _check_markdown_and_json(bundle: StreamBundle, failures: List[str]) -> None:
    """Validate Markdown labels, JSON labels, URL uniqueness, PII hygiene, and item-level noise guards."""
    _check_unredacted_pii_or_secrets("Markdown", bundle.markdown_content, bundle.stream_key, failures)
    _check_unredacted_pii_or_secrets("JSON", bundle.json_content, bundle.stream_key, failures)
    for line in bundle.markdown_content.splitlines():
        if line.startswith("- **Verification Label:**") and "unconfirmed" in line.lower():
            failures.append(f"[{bundle.stream_key}] Forbidden 'UNCONFIRMED' Markdown label: {line!r}")

    try:
        payload = json.loads(bundle.json_content)
    except (ValueError, json.JSONDecodeError) as exc:
        failures.append(f"[{bundle.stream_key}] Malformed JSON payload: {exc}")
        return

def _validate_json_item_list(
    rows: List[Any],
    *,
    stream_key: str,
    seen_urls: Dict[str, str],
    failures: List[str],
) -> None:
    for row in rows:
        if not isinstance(row, dict):
            continue
        title = str(row.get("title") or "")
        author = str(row.get("author") or "")
        source = str(row.get("source") or "")
        label = str(row.get("verification_label") or "")
        raw_url = str(row.get("url") or "")
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        collector = str(meta.get("collector") or "")

        if "unconfirmed" in label.lower():
            failures.append(f"[{stream_key}] Forbidden 'UNCONFIRMED' JSON label on {title!r}")

        prim_url = str(row.get("primary_research_url") or "")
        combined_urls = f"{raw_url} {prim_url}".lower()
        if (
            ("arxiv.org" in combined_urls or "huggingface.co/papers" in combined_urls)
            and label.strip().upper() == "RUMOR / SPECULATION"
        ):
            failures.append(
                f"[{stream_key}] Research paper mislabeled as RUMOR / SPECULATION: {title!r}"
            )

        norm_u = normalize_url(raw_url)
        if norm_u:
            if norm_u in seen_urls:
                failures.append(
                    f"[{stream_key}] Duplicate canonical URL {norm_u!r} "
                    f"({seen_urls[norm_u]!r} vs {title!r})"
                )
            else:
                seen_urls[norm_u] = title

        if is_sponsored_item(title, author):
            failures.append(
                f"[{stream_key}] Sponsored item leaked into stream: {title!r} (author={author!r})"
            )

        is_pr = collector == "github_prs" or source.startswith("GitHub Merged PR (")
        if _TEST_PR_TAG_RE.search(title) or (is_pr and is_trivial_pr(title.split(": ", 1)[-1])):
            failures.append(f"[{stream_key}] Trivial/[Test] PR leaked into stream: {title!r}")


def _check_markdown_and_json(bundle: StreamBundle, failures: List[str]) -> None:
    """Validate Markdown labels, JSON labels, URL uniqueness, PII hygiene, and item-level noise guards."""
    _check_unredacted_pii_or_secrets("Markdown", bundle.markdown_content, bundle.stream_key, failures)
    _check_unredacted_pii_or_secrets("JSON", bundle.json_content, bundle.stream_key, failures)
    for line in bundle.markdown_content.splitlines():
        if line.startswith("- **Verification Label:**") and "unconfirmed" in line.lower():
            failures.append(f"[{bundle.stream_key}] Forbidden 'UNCONFIRMED' Markdown label: {line!r}")

    try:
        payload = json.loads(bundle.json_content)
    except (ValueError, json.JSONDecodeError) as exc:
        failures.append(f"[{bundle.stream_key}] Malformed JSON payload: {exc}")
        return

    items = payload.get("items") if isinstance(payload, dict) else None
    top_edition = payload.get("top_edition") if isinstance(payload, dict) else None
    archive_rows = payload.get("full_archive_items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        failures.append(f"[{bundle.stream_key}] JSON payload missing items list")
        return

    seen_urls: Dict[str, str] = {}
    _validate_json_item_list(
        items,
        stream_key=bundle.stream_key,
        seen_urls=seen_urls,
        failures=failures,
    )
    if isinstance(top_edition, list) and top_edition != items:
        top_seen: Dict[str, str] = {}
        _validate_json_item_list(
            top_edition,
            stream_key=bundle.stream_key,
            seen_urls=top_seen,
            failures=failures,
        )
    if isinstance(archive_rows, list) and archive_rows:
        _validate_json_item_list(
            archive_rows,
            stream_key=bundle.stream_key,
            seen_urls=seen_urls,
            failures=failures,
        )


def validate_stream_bundle(bundle: StreamBundle) -> List[str]:
    """Validate one non-empty StreamBundle and return list of invariant violation descriptions."""
    if bundle.item_count <= 0:
        return []
    failures: List[str] = []
    _check_html_structure(bundle, failures)
    _check_markdown_and_json(bundle, failures)
    return failures


def validate_all_bundles(
    bundles: Mapping[str, StreamBundle],
    admitted_items: Optional[List[NewsItem]] = None,
) -> QualityReport:
    """Validate all non-empty stream bundles strictly before delivery; raise QualityGuardError on fail."""
    all_failures: List[str] = []
    checked: List[str] = []

    for item in admitted_items or []:
        urls_low = f"{item.url} {item.primary_research_url or ''}".lower()
        if (
            ("arxiv.org" in urls_low or "huggingface.co/papers" in urls_low)
            and (item.verification_label or "").strip().upper() == "RUMOR / SPECULATION"
        ):
            all_failures.append(
                f"[admitted_items] Research paper mislabeled as RUMOR / SPECULATION: {item.title!r}"
            )

    for stream_key, bundle in bundles.items():
        if bundle.item_count <= 0:
            continue
        checked.append(stream_key)
        all_failures.extend(validate_stream_bundle(bundle))

    if all_failures:
        for err in all_failures:
            logger.error("QualityGuard violation: %s", err)
        raise QualityGuardError(all_failures)

    return QualityReport(passed=True, streams_checked=checked, failures=[])
