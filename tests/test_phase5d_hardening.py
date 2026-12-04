"""Phase 5D tests: [ALERT] loop fix, backend telemetry banner ban, truth labels, org names & clickable H3s."""

from __future__ import annotations

import asyncio
import dataclasses
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.decision_gate import assign_verification_label
from src.formatter import format_dual_streams
from src.models import (
    BUCKET_GLOBAL_LABS,
    BUCKET_SECURITY_POLICY,
    BUCKET_TOOLS_WORKFLOWS,
    LABEL_EARLY_REPORT,
    LABEL_RUMOR_SPECULATION,
    NewsItem,
    STREAM_NEWS_RESEARCH,
)
from src.quality_guard import QualityGuardError, validate_all_bundles
from src.synthesizer import (
    _build_stream_prompt,
    normalize_org_name_typos,
    resolve_org_display_name,
)


def _item(
    *,
    title: str,
    url: str = "https://example.org/story",
    source: str = "The Hacker News",
    category: str = BUCKET_SECURITY_POLICY,
    tier: int = 2,
    short_overview: str = "",
    full_content: str = "",
) -> NewsItem:
    return NewsItem(
        title=title,
        url=url,
        primary_research_url=None,
        published_at=datetime(2026, 12, 4, 3, 0, tzinfo=timezone.utc),
        source=source,
        category=category,
        tier=tier,
        short_overview=short_overview or title,
        full_content=full_content or short_overview or title,
    )


def test_apps_script_alert_exclusion_in_archiver_and_stale_monitor() -> None:
    """DriveArchiver.gs must exclude [ALERT] emails from GMAIL_QUERY and inside both loops."""
    gs_text = (REPO_ROOT / "scripts" / "DriveArchiver.gs").read_text(encoding="utf-8")
    assert '-subject:"[ALERT]"' in gs_text
    assert '-subject:"Dispatch Failed"' in gs_text
    assert '-subject:"Drive Archival Stale"' in gs_text
    assert "function isAlertOrNonBriefingSubject_(subject)" in gs_text

    stale_fn = gs_text.split("function checkStaleUnarchivedEmails()", 1)[1].split(
        "function archiveDualStreams()", 1
    )[0]
    assert "isAlertOrNonBriefingSubject_(" in stale_fn

    archive_fn = gs_text.split("function archiveDualStreams()", 1)[1].split(
        "function archiveSingleMessage_", 1
    )[0]
    assert "isAlertOrNonBriefingSubject_(" in archive_fn
    assert "catchUpMissedDispatch_()" in archive_fn


def test_failover_banner_never_renders_in_emails_and_quality_guard_blocks_leaks(tmp_path: Path) -> None:
    """Backend sticky failover telemetry must stay out of HTML/Reader View and be rejected by QualityGuard."""
    now = datetime(2026, 12, 4, 3, 0, tzinfo=timezone.utc)
    story = _item(
        title="Qwen4-35B-A3B Released With 1M Context Window",
        url="https://huggingface.co/blog/qwen4",
        source="Hugging Face Blog",
        category=BUCKET_GLOBAL_LABS,
        tier=1,
        short_overview="Alibaba Qwen team released Qwen4-35B-A3B with ~3.8B active parameters and a 1M context window.",
    )
    bundles = format_dual_streams(
        [story],
        slot="morning",
        output_dir=tmp_path,
        now=now,
        notices=[
            "Sticky failover: skipped gemini-4-hydrogen for remaining chunks after HTTP 503.",
            "Decisions API fallback triggered (gemini-decision-1 HTTP 429)",
        ],
        reader_dir=tmp_path / "docs",
    )
    news_b = bundles[STREAM_NEWS_RESEARCH]
    low_html = news_b.html_content.lower()
    assert "sticky failover" not in low_html
    assert "gemini-4-hydrogen" not in low_html
    assert "gemini-3.5-flash-lite" not in low_html
    assert "http 503" not in low_html
    assert validate_all_bundles(bundles, [story]).passed is True

    # QualityGuard MUST reject leaked telemetry strings in either Gmail HTML or Reader View HTML
    for leaked_str in (
        "Sticky failover: skipped gemini-4-hydrogen for remaining chunks after HTTP 503.",
        "Routed remaining chunks after HTTP 429 on gemini-3.5-flash-lite",
    ):
        poisoned = news_b.html_content.replace("Alibaba Qwen team", leaked_str)
        with pytest.raises(QualityGuardError, match="Backend telemetry leaked"):
            validate_all_bundles({"news_research": dataclasses.replace(news_b, html_content=poisoned)})

    assert news_b.reader_path is not None and news_b.reader_path.exists()
    orig_reader = news_b.reader_path.read_text(encoding="utf-8")
    news_b.reader_path.write_text(
        orig_reader.replace("Alibaba Qwen team", "Sticky failover after HTTP 503"),
        encoding="utf-8",
    )
    with pytest.raises(QualityGuardError, match="Reader View HTML"):
        validate_all_bundles({"news_research": news_b})


def test_truth_label_confirmed_security_story_with_reportedly_not_speculation() -> None:
    """Confirmed security/investigative reporting with 'Reportedly' must NOT get false SPECULATION label."""
    perplexity = _item(
        title="Autonomous AI Hacker Targets Perplexity, Reportedly Breaches Two Other Companies",
        url="https://thehackernews.com/2026/12/perplexity-uncovers-autonomous-ai.html",
        source="The Hacker News",
        category=BUCKET_SECURITY_POLICY,
        short_overview="Perplexity disclosed that an autonomous AI hacking agent targeted its cloud infrastructure.",
        full_content="Perplexity confirmed and disclosed details of the late October autonomous LLM attack.",
    )
    assert assign_verification_label(perplexity) == LABEL_EARLY_REPORT

    actual_rumor = _item(
        title="Startup reportedly testing leaked hardware chip per unnamed sources",
        url="https://techmeme.com/rumor-chip",
        source="Techmeme",
        category=BUCKET_GLOBAL_LABS,
        short_overview="People familiar with the matter allege internal testing is underway.",
    )
    assert assign_verification_label(actual_rumor) == LABEL_RUMOR_SPECULATION


def test_org_slug_normalization_and_every_card_clickable_headline(tmp_path: Path) -> None:
    """Normalize 'anthropics/' -> 'Anthropic' and render clickable <h3> links even on >140-char URLs."""
    gh_item = _item(
        title="anthropics/anthropic-sdk-python v1.25.0",
        url="https://github.com/anthropics/anthropic-sdk-python/releases/tag/v1.25.0",
        source="GitHub Release (anthropics/anthropic-sdk-python)",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        short_overview="Anthropics released structured output streaming support. Anthropic's SDK added strict schema validation.",
    )
    assert resolve_org_display_name(gh_item) == "Anthropic"
    normalized = normalize_org_name_typos(gh_item.short_overview)
    assert "Anthropic released" in normalized
    assert "Anthropics released" not in normalized
    assert "Anthropic's SDK" in normalized

    prompt = _build_stream_prompt("tools_workflows", [gh_item])
    assert "Organization: Anthropic" in prompt
    assert "always write 'Anthropic' NEVER 'Anthropics'" in prompt
    assert "Gated DeltaNet" in prompt

    rigetti_long_url = (
        "https://www.fool.com/coverage/stock-market-today/2026/12/03/"
        "stock-market-today-dec-3-rigetti-computing-jumps-as-ai-security-warnings-boost-quantum-encryption-interest/"
    )
    assert len(rigetti_long_url) > 140
    rigetti_item = _item(
        title="Rigetti Computing Jumps as AI Security Warnings Boost Quantum Encryption Interest",
        url=rigetti_long_url,
        source="The Motley Fool",
        category=BUCKET_SECURITY_POLICY,
        short_overview="Rigetti Computing closed up 16.12% at $12.03 on Dec. 3, 2026 with 59.2 million shares traded.",
    )
    short_item = _item(
        title="OpenAI Publishes Alignment Measurement Framework",
        url="https://openai.com/index/how-we-measure-alignment",
        source="OpenAI News",
        category=BUCKET_GLOBAL_LABS,
        tier=1,
        short_overview="OpenAI detailed static evaluations, training monitoring, and adversarial auditing benchmarks.",
    )
    bundles = format_dual_streams(
        [short_item, rigetti_item],
        slot="morning",
        output_dir=tmp_path,
        now=datetime(2026, 12, 4, 3, 0, tzinfo=timezone.utc),
        reader_dir=tmp_path / "docs",
    )
    news_b = bundles[STREAM_NEWS_RESEARCH]
    gmail_soup = BeautifulSoup(news_b.html_content, "lxml")
    card_h3s = [td.find("h3") for td in gmail_soup.find_all("td") if td.find("h3") and not td.find("table")]
    assert len(card_h3s) == 2
    assert all(h3.find("a", href=True) is not None for h3 in card_h3s)

    assert news_b.reader_path is not None
    reader_soup = BeautifulSoup(news_b.reader_path.read_text(encoding="utf-8"), "lxml")
    reader_h3s = [art.find("h3") for art in reader_soup.select("article.story")]
    assert len(reader_h3s) == 2
    assert all(h3 is not None and h3.find("a", href=True) is not None for h3 in reader_h3s)
