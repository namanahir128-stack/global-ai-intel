"""Phase 5C hardening tests: Apps Script retry/catch-up, rich context, noise & IndiaAI guards, cutoffs, dedup, titles & CTA."""

from __future__ import annotations

import asyncio
import dataclasses
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.decision_gate import format_item_context, run_decision_gates
from src.dedup import deduplicate_items, is_intra_run_cluster_match
from src.fetcher import (
    FetchTelemetry,
    collect_hf_daily_papers,
    extract_arxiv_html_text,
    extract_web_article_text,
    has_india_ai_content,
    is_corporate_pr_fluff,
    is_non_ai_security_story,
    strip_publisher_title_suffix,
)
from src.formatter import format_dual_streams, primary_research_cta_label
from src.models import (
    BUCKET_GLOBAL_LABS,
    BUCKET_INDIA_AI,
    BUCKET_RESEARCH_PAPERS,
    BUCKET_SECURITY_POLICY,
    BUCKET_TOOLS_WORKFLOWS,
    LABEL_OFFICIAL_PRIMARY,
    NewsItem,
    STREAM_NEWS_RESEARCH,
    STREAM_TOOLS_WORKFLOWS,
)
from src.quality_guard import QualityGuardError, validate_all_bundles, validate_stream_bundle
from src.security import clean_text, preserve_complete_sentences
from src.synthesizer import MAX_CONTEXT_CHARS, pack_rich_context


def _make_item(
    *,
    title: str,
    url: str = "https://example.org/ai-update",
    primary_research_url: str | None = None,
    source: str = "TechCrunch AI",
    category: str = BUCKET_GLOBAL_LABS,
    tier: int = 2,
    short_overview: str = "",
    full_content: str = "",
    metadata: Dict[str, Any] | None = None,
    now: datetime | None = None,
) -> NewsItem:
    ref = now or datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    return NewsItem(
        title=title,
        url=url,
        primary_research_url=primary_research_url,
        published_at=ref,
        source=source,
        category=category,
        tier=tier,
        short_overview=short_overview or title,
        full_content=full_content or short_overview or title,
        metadata=dict(metadata or {}),
    )


def test_apps_script_retry_catchup_alert_dedup_and_clasp_ignores() -> None:
    """Verify DriveArchiver.gs & clasp config structure without touching live scripts."""
    gs_text = (REPO_ROOT / "scripts" / "DriveArchiver.gs").read_text(encoding="utf-8")
    assert "attempt <= 3" in gs_text
    assert "Utilities.sleep(10000)" in gs_text
    assert "Utilities.sleep(20000)" in gs_text
    assert "statusCode === 401 || statusCode === 403 || statusCode === 404 || statusCode === 422" in gs_text
    assert "last_alert_" in gs_text
    assert "catchUpMissedDispatch_()" in gs_text
    assert "function catchUpMissedDispatch_()" in gs_text
    # Ensure existing trigger handler entrypoints remain intact
    for fn_name in (
        "setupArchiveTrigger",
        "dispatchMorningRun",
        "dispatchEveningRun",
        "archiveDualStreams",
        "checkStaleUnarchivedEmails",
    ):
        assert f"function {fn_name}(" in gs_text

    # Ensure catch-up hook sits inside finally block of archiveDualStreams so empty Gmail still runs catch-up
    arch_body = gs_text.split("function archiveDualStreams()", 1)[1].split("function archiveSingleMessage_", 1)[0]
    assert "finally {" in arch_body
    assert arch_body.index("finally {") < arch_body.index("catchUpMissedDispatch_()")

    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".clasp.json", "scripts/.clasp.json", ".clasprc.json", "**/.clasprc.json"):
        assert pattern in gitignore_text

    claspignore_text = (REPO_ROOT / "scripts" / ".claspignore").read_text(encoding="utf-8")
    assert "**/*" in claspignore_text
    assert "!DriveArchiver.gs" in claspignore_text
    assert "!appsscript.json" in claspignore_text


def test_pack_rich_context_preserves_late_stats_and_currency() -> None:
    """pack_rich_context(<=3500) must retain late $ figures, multipliers, and benchmark %."""
    assert MAX_CONTEXT_CHARS == 3500
    assert "$2.5 billion" in clean_text("Startup raised $2.5 billion at $x+y$ scale.")

    filler = (
        "Executives and community contributors held multi-regional strategy meetings to coordinate upcoming "
        "developer events across several cloud ecosystems without disclosing quantitative figures yet. "
    ) * 35  # > 5500 chars of non-numeric filler
    rich_body = (
        "Opening release summary explains the architecture update for modern production inference clusters.\n\n"
        f"{filler}\n\n"
        "The company closed a $2.5 billion financing round to expand training clusters across regions.\n\n"
        "In production benchmarks, inference throughput jumped 3.5x faster while MMLU accuracy reached 87.31%."
    )
    assert len(rich_body) > 5500

    packed = pack_rich_context(rich_body, max_chars=3500)
    assert len(packed) <= 3500
    assert "Opening release summary" in packed
    assert "$2.5 billion" in packed
    assert "3.5x" in packed
    assert "87.31%" in packed

    sample = _make_item(title="Infra Launch", full_content=rich_body)
    gate_ctx = format_item_context(sample)
    assert "$2.5 billion" in gate_ctx and "3.5x" in gate_ctx and "87.31%" in gate_ctx


def test_formatter_no_abbreviation_splits_full_2_sentences_and_quality_guard_checks(tmp_path: Path) -> None:
    """Formatter must preserve U.S./v2.78.0/3.5x/87.31% and full 2-sentence what_happened without '...'."""
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    us_summary = (
        "NVIDIA CEO Jensen Huang joined leaders from Hugging Face, CrowdStrike, Palantir, and the U.S. Department of War "
        "for an agent security panel at GTC Washington, D.C. Testing with v2.78.0 delivered 3.5x faster throughput "
        "and hit 87.31% accuracy on safety checks."
    )
    preserved = preserve_complete_sentences(us_summary, max_chars=420, max_sentences=2, ensure_terminal_punct=False)
    assert preserved == us_summary
    assert not preserved.endswith("...")
    assert not preserved.endswith("the U.S.")

    item = _make_item(
        title="Agent Security Panel & Benchmark Results",
        url="https://blogs.nvidia.com/blog/agent-panel",
        source="NVIDIA Blog",
        category=BUCKET_GLOBAL_LABS,
        tier=1,
        short_overview=us_summary,
        full_content=us_summary,
        now=now,
    )
    bundles = format_dual_streams([item], slot="evening", output_dir=tmp_path, now=now)
    news_b = bundles[STREAM_NEWS_RESEARCH]
    assert "Department of War" in news_b.html_content
    assert "v2.78.0" in news_b.html_content
    assert "3.5x" in news_b.html_content
    assert "87.31%" in news_b.html_content
    assert validate_all_bundles(bundles, [item]).passed is True

    # Quality Guard must reject mid-sentence ellipsis or broken trailing 'the U.S.' in story <p>
    ellipsis_html = news_b.html_content.replace("safety checks.", "safety checks...")
    with pytest.raises(QualityGuardError, match="ellipsis"):
        validate_all_bundles({"news_research": dataclasses.replace(news_b, html_content=ellipsis_html)})

    broken_us_html = news_b.html_content.replace(
        "and the U.S. Department of War for an agent security panel at GTC Washington, D.C. "
        "Testing with v2.78.0 delivered 3.5x faster throughput and hit 87.31% accuracy on safety checks.",
        "and the U.S.",
    )
    with pytest.raises(QualityGuardError, match="abbreviation"):
        validate_all_bundles({"news_research": dataclasses.replace(news_b, html_content=broken_us_html)})


def test_model_variant_dedup_collapses_flint_aliases_only() -> None:
    """OpenRouter same-launch model aliases collapse while distinct models stay separate."""
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    flint_11 = _make_item(
        title="OpenRouter Model: Recursive: Flint 1.1 (free)",
        url="https://openrouter.ai/recursive/flint-1.1:free",
        source="OpenRouter Models",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        metadata={"collector": "openrouter"},
        now=now,
    )
    flint_latest = _make_item(
        title="OpenRouter Model: Recursive: Flint Latest (free)",
        url="https://openrouter.ai/recursive/flint-latest:free",
        source="OpenRouter Models",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        metadata={"collector": "openrouter"},
        now=now,
    )
    gemini_carbon = _make_item(
        title="OpenRouter Model: Google: Gemini Carbon",
        url="https://openrouter.ai/google/gemini-carbon",
        source="OpenRouter Models",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        metadata={"collector": "openrouter"},
        now=now,
    )
    gemini_neon = _make_item(
        title="OpenRouter Model: Google: Gemini Neon",
        url="https://openrouter.ai/google/gemini-neon",
        source="OpenRouter Models",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        metadata={"collector": "openrouter"},
        now=now,
    )
    assert is_intra_run_cluster_match(flint_11, flint_latest) is True
    assert is_intra_run_cluster_match(gemini_carbon, gemini_neon) is False

    admitted, _, stats = deduplicate_items(
        [flint_latest, flint_11, gemini_carbon, gemini_neon],
        {"items": []},
        now=now,
    )
    titles = [it.title for it in admitted]
    assert stats.skipped_cluster == 1
    assert len(admitted) == 3
    assert "OpenRouter Model: Recursive: Flint 1.1 (free)" in titles
    assert "OpenRouter Model: Recursive: Flint Latest (free)" not in titles
    assert "OpenRouter Model: Google: Gemini Carbon" in titles
    assert "OpenRouter Model: Google: Gemini Neon" in titles


def test_noise_rejection_and_india_ai_content_routing() -> None:
    """Reject Foxconn non-AI breach + PR customer fluff; route global YourStory AWS re:Invent out of IndiaAI."""
    foxconn_title = "Foxconn confirms security breach after hackers demand $15 million"
    foxconn_body = "Threat group WhiteArmor claimed it stole 55 GB of corporate files and demanded ransomware."
    assert is_non_ai_security_story(foxconn_title, foxconn_body, BUCKET_SECURITY_POLICY) is True
    assert is_non_ai_security_story(
        "Autonomous AI attack targeted Perplexity cloud credentials",
        "An AI hacking agent probed Bedrock credentials.",
        BUCKET_SECURITY_POLICY,
    ) is False

    pr_title = "How Leave a Nest’s CIO caught an outdated slide with his dot"
    pr_url = "https://openai.com/business/customer-stories/leave-a-nest"
    assert is_corporate_pr_fluff(pr_title, pr_url, "He also uses dot for Slack IT tickets.") is True

    ys_title = "Data infra is 'second child' of AI revolution: AWS agentic AI head"
    ys_body = "Speaking at AWS re:Invent 2026 in Las Vegas, executives discussed enterprise cloud bottlenecks."
    assert has_india_ai_content(ys_title, ys_body, "https://yourstory.com/2026/12/aws-agentic") is False
    assert has_india_ai_content(
        "IndiaAI Mission shortlists 12 domestic teams",
        "Presented to the Rajya Sabha in New Delhi.",
        "https://inc42.com/indiaai",
    ) is True

    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    candidates = [
        _make_item(title=foxconn_title, url="https://bleepingcomputer.com/foxconn", source="BleepingComputer", category=BUCKET_SECURITY_POLICY, full_content=foxconn_body, now=now),
        _make_item(title=pr_title, url=pr_url, source="OpenAI News", category=BUCKET_GLOBAL_LABS, tier=1, full_content="Caught an outdated seminar slide using dot in Slack.", now=now),
        _make_item(title=ys_title, url="https://yourstory.com/aws", source="YourStory", category=BUCKET_INDIA_AI, tier=2, full_content=ys_body, now=now),
        _make_item(title="IndiaAI Mission allocates 18,000 GPUs for domestic labs", url="https://inc42.com/indiaai", source="Inc42", category=BUCKET_INDIA_AI, tier=2, full_content="Bengaluru and MeitY teams lead rollout.", now=now),
    ]
    kept, tel = asyncio.run(run_decision_gates(candidates, history_entries=[], env={}))
    assert tel.mode == "deterministic_fallback"
    kept_titles = {it.title: it.category for it in kept}
    assert foxconn_title not in kept_titles
    assert pr_title not in kept_titles
    assert kept_titles[ys_title] == BUCKET_GLOBAL_LABS
    assert kept_titles["IndiaAI Mission allocates 18,000 GPUs for domestic labs"] == BUCKET_INDIA_AI


def test_title_suffix_stripping_cta_labels_hf_72h_and_meta_fallback(tmp_path: Path) -> None:
    """Verify title suffix stripping, GitHub Repo/arXiv Paper CTAs, meta fallback, and HF Daily 72h rule."""
    assert (
        strip_publisher_title_suffix(
            "IndiaAI Mission Shortlists 12 Teams for Indigenous AI Models: Minister Updates Rajya Sabha - DD News",
            "DD News",
        )
        == "IndiaAI Mission Shortlists 12 Teams for Indigenous AI Models: Minister Updates Rajya Sabha"
    )
    assert (
        strip_publisher_title_suffix(
            "UK AI Security Institute on AI self-improvement and human oversight | ETIH EdTech News - EdTech Innovation Hub",
            "EdTech Innovation Hub",
        )
        == "UK AI Security Institute on AI self-improvement and human oversight"
    )
    assert (
        strip_publisher_title_suffix(
            "S2W Extends Singapore Government AI Security Deal - THE ELEC, Korea Electronics Industry Media",
            "THE ELEC, Korea Electronics Industry Media",
        )
        == "S2W Extends Singapore Government AI Security Deal"
    )
    # Hyphenated product headlines without media suffix stay intact
    assert strip_publisher_title_suffix("DeepSeek-V3 - Open Weights Architecture Report") == "DeepSeek-V3 - Open Weights Architecture Report"

    assert primary_research_cta_label("https://github.com/pydantic/pydantic-ai") == "GitHub Repo"
    assert primary_research_cta_label("https://arxiv.org/abs/2612.01234") == "arXiv Paper"

    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    tool_card = _make_item(
        title="Show HN: Fast MCP Router for Local Agents",
        url="https://news.ycombinator.com/item?id=999",
        primary_research_url="https://github.com/org/fast-mcp-router",
        source="Hacker News",
        category=BUCKET_TOOLS_WORKFLOWS,
        short_overview="Open-source router cuts MCP latency by 3.5x across local agent sandboxes.",
        now=now,
    )
    paper_card = _make_item(
        title="Sparse Attention Scaling on Reasoning Benchmarks",
        url="https://huggingface.co/papers/2612.01234",
        primary_research_url="https://arxiv.org/abs/2612.01234",
        source="Hugging Face Daily Papers",
        category=BUCKET_RESEARCH_PAPERS,
        short_overview="Researchers report 87.31% MMLU with 2.4x lower KV cache memory.",
        now=now,
    )
    bundles = format_dual_streams([tool_card, paper_card], slot="evening", output_dir=tmp_path, now=now)
    tools_html = bundles[STREAM_TOOLS_WORKFLOWS].html_content
    news_html = bundles[STREAM_NEWS_RESEARCH].html_content
    assert "Repo / Paper" not in tools_html and "Repo / Paper" not in news_html
    assert "GitHub Repo &#8599;" in tools_html
    assert "arXiv Paper &#8599;" in news_html
    assert validate_stream_bundle(bundles[STREAM_TOOLS_WORKFLOWS]) == []

    # Check meta fallback & arXiv HTML extractor without PDF download
    def mock_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "ddnews.gov.in" in u:
            return httpx.Response(
                200,
                text='<html><head><meta name="description" content="Official PIB release detailing IndiaAI compute allocation for 12 indigenous teams across $1.2B mission budget."></head><body><div>Menu</div></body></html>',
            )
        if "arxiv.org/html/2612.01234" in u:
            return httpx.Response(
                200,
                text="<html><body><section><h2>1 Introduction</h2><p>We propose SparseV2 to cut long-context cost by 3.5x across 128K prompts.</p></section><section><h2>4 Results</h2><p>SparseV2 reaches 87.31% accuracy on benchmark suites.</p></section></body></html>",
            )
        if "huggingface.co/api/daily_papers" in u:
            return httpx.Response(
                200,
                json=[
                    {
                        "publishedAt": "2026-12-01T15:00:00.000Z",  # ~45-69h age: within 72h!
                        "paper": {
                            "id": "2612.01618",
                            "title": "Fresh Daily Paper Within 72h",
                            "summary": "Featured today with 26 upvotes and concrete 3.5x speedup.",
                            "submittedOnDailyAt": "2026-12-03T00:00:00.000Z",
                            "upvotes": 26,
                        },
                    },
                    {
                        "publishedAt": "2026-10-29T20:00:00.000Z",  # >72h stale paper!
                        "paper": {
                            "id": "2612.02459",
                            "title": "Stale Month-Old Paper",
                            "summary": "Should be rejected because original publishedAt exceeds 72h.",
                            "submittedOnDailyAt": "2026-12-03T00:00:00.000Z",
                            "upvotes": 999,
                        },
                    },
                ],
            )
        raise AssertionError(f"Unexpected URL requested (e.g. PDF!): {u}")

    async def _run_fetch_checks():
        # Bypass DNS resolution for synthetic test client only via public IP safe mock check
        import src.security as sec_mod
        orig_safe_url = sec_mod.is_safe_url

        async def _allow_mock_hosts(u: str):
            return (True, "ok")

        sec_mod.is_safe_url = _allow_mock_hosts
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
                meta_txt = await extract_web_article_text(client, "https://ddnews.gov.in/indiaai")
                arxiv_txt = await extract_arxiv_html_text(client, "https://arxiv.org/abs/2612.01234")
                hf_items = await collect_hf_daily_papers(
                    client,
                    {"enabled": True, "url": "https://huggingface.co/api/daily_papers", "limit": 6},
                    now=now,
                    lookback_hours=48,
                    telemetry=FetchTelemetry(),
                    sem=asyncio.Semaphore(2),
                )
                return meta_txt, arxiv_txt, hf_items
        finally:
            sec_mod.is_safe_url = orig_safe_url

    meta_txt, arxiv_txt, hf_items = asyncio.run(_run_fetch_checks())
    assert "$1.2B" in meta_txt and "12 indigenous teams" in meta_txt
    assert "3.5x" in arxiv_txt and "87.31%" in arxiv_txt
    assert len(hf_items) == 1
    assert hf_items[0].title == "Fresh Daily Paper Within 72h"
