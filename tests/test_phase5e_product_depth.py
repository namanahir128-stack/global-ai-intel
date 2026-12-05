"""Phase 5E tests: full hydration, clustering, 0-100 objective scoring, smart tools filters, 2-layer split & depth."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
from bs4 import BeautifulSoup

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.decision_gate import (
    DECISIONS_MODEL,
    GeminiDecisionClient,
    assign_verification_label,
    compute_and_attach_objective_score,
    curate_top_editions,
    is_low_signal_tool_item,
    is_micro_patch_release,
    run_decision_gates,
    score_signal_strength,
)
from src.dedup import deduplicate_items
from src.fetcher import (
    FetchTelemetry,
    _enrich_item_full_text,
    collect_github_trending,
    collect_openrouter_models,
    extract_github_readme,
    needs_full_text_hydration,
)
from src.formatter import format_dual_streams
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
    NewsItem,
    STREAM_NEWS_RESEARCH,
    STREAM_TOOLS_WORKFLOWS,
)
from src.quality_guard import QualityGuardError, validate_all_bundles
from src.synthesizer import (
    build_deterministic_macro_shift,
    normalize_clean_punctuation,
    synthesize_stream_briefs,
)


def _item(
    *,
    title: str,
    url: str = "https://example.org/item",
    primary_research_url: str | None = None,
    source: str = "TechCrunch AI",
    category: str = BUCKET_GLOBAL_LABS,
    tier: int = 2,
    short_overview: str = "",
    full_content: str = "",
    hours_ago: float = 2.0,
    metadata: Dict[str, Any] | None = None,
    now: datetime | None = None,
) -> NewsItem:
    ref = now or datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    return NewsItem(
        title=title,
        url=url,
        primary_research_url=primary_research_url,
        published_at=ref - timedelta(hours=hours_ago),
        source=source,
        category=category,
        tier=tier,
        short_overview=short_overview or title,
        full_content=full_content or short_overview or title,
        metadata=dict(metadata or {"collector": "rss"}),
    )


def test_objective_proof_scoring_ranks_corroborated_primary_over_thin_posts() -> None:
    """Part A (0-60) + Part B (0-40) must reward corroborated quantified primary releases over thin commentary."""
    now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    strong_primary = _item(
        title="Anthropic raises $1.5 billion enterprise AI infrastructure commitment",
        url="https://anthropic.com/news/enterprise-scale",
        source="Anthropic News",
        category=BUCKET_GLOBAL_LABS,
        tier=1,
        full_content=(
            "Anthropic signed a $1.5 billion enterprise deployment agreement improving agent tool accuracy to 89.4% "
            "and cutting latency 3.2x across production deployments. "
            + ("Verified benchmark methodology and enterprise rollout architecture details. " * 20)
        ),
        hours_ago=2.0,
        now=now,
    )
    strong_primary.corroborating_sources = [
        {"source": "Reuters", "url": "https://reuters.com/anthropic-deal", "excerpt": "Reuters confirmed the $1.5 billion commitment."},
        {"source": "TechCrunch AI", "url": "https://techcrunch.com/anthropic-deal", "excerpt": "Enterprise workloads expand globally."},
    ]

    thin_chatter = _item(
        title="Stock Market Today: Bitcoin drops as AI quantum commentary rattles markets",
        url="https://example-finance.org/bitcoin-commentary",
        source="Random Finance Blog",
        category=BUCKET_SECURITY_POLICY,
        tier=3,
        full_content="Traders debated Bitcoin drops while crypto selloff fears circulated today.",
        hours_ago=40.0,
        now=now,
    )

    ev_strong = compute_and_attach_objective_score(strong_primary, now=now)
    ev_thin = compute_and_attach_objective_score(thin_chatter, now=now)

    assert strong_primary.evidence_score >= 45
    assert strong_primary.impact_score >= 25
    assert ev_strong == strong_primary.evidence_score + strong_primary.impact_score
    assert ev_strong > ev_thin + 40
    assert "corroborated" in strong_primary.score_reason.lower()
    assert "$ deal/funding" in strong_primary.score_reason

    # Verify live 3-pillar GeminiDecisionClient batch integration for impact_score
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        answers = {}
        for qid in body["questions"]:
            if qid.startswith("c0_"):
                answers[qid] = {"confidence": 0.95, "noul": 0.95, "type": "noul"}
            else:
                answers[qid] = {"confidence": 0.90, "noul": 0.15, "type": "noul"}
        return httpx.Response(200, json={"model": DECISIONS_MODEL, "answers": answers})

    async def _score():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
            dc = GeminiDecisionClient(api_key="test-key", http_client=hc, pacing_seconds=0.0)
            return await score_signal_strength([strong_primary, thin_chatter], client=dc, now=now)

    calls = asyncio.run(_score())
    assert calls == 1
    assert strong_primary.impact_score >= 36
    assert thin_chatter.impact_score <= 10
    assert strong_primary.total_score > thin_chatter.total_score


def test_event_clustering_merges_conflicting_f5_zenity_deals_and_market_echoes(tmp_path: Path) -> None:
    """CTech ($900M) + TradingView ($700M) F5-Zenity cluster into 1 card & note conflict; 4 Bitcoin echoes collapse."""
    now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    f5_ctech = _item(
        title="F5 acquires AI security startup Zenity for $900M",
        url="https://ctech.calcalist.co.il/f5-zenity-900m",
        source="CTech",
        category=BUCKET_SECURITY_POLICY,
        tier=2,
        full_content="CTech reports US networking company F5 acquired Zenity for $900 million to protect enterprise AI agents.",
        now=now,
    )
    f5_tv = _item(
        title="F5 buys Zenity cybersecurity firm in $700M cash deal",
        url="https://www.tradingview.com/news/f5-zenity-700m",
        source="TradingView",
        category=BUCKET_SECURITY_POLICY,
        tier=2,
        full_content="TradingView sources cite a $700M valuation in F5's purchase of Zenity.",
        now=now,
    )

    btc_echoes = [
        _item(
            title=t,
            url=f"https://outlet{i}.org/btc-quantum-{i}",
            source=f"Outlet {i}",
            category=BUCKET_SECURITY_POLICY,
            tier=2,
            full_content="Bitcoin price fell sharply during AI quantum security selloff fears.",
            now=now,
        )
        for i, t in enumerate([
            "Bitcoin drops 5% as AI quantum security warnings spark selloff",
            "Crypto market today: BTC plunges on quantum computing threat worries",
            "Bitcoin slides further amid fears AI could crack wallets",
            "Market selloff: Bitcoin tumbles after quantum encryption paper",
        ])
    ]

    admitted, updated_hist, stats = deduplicate_items(
        [f5_ctech, f5_tv] + btc_echoes,
        {"items": []},
        now=now,
    )
    f5_kept = [it for it in admitted if "Zenity" in it.title]
    btc_kept = [it for it in admitted if "Bitcoin" in it.title or "BTC" in it.title]
    assert len(f5_kept) == 1
    assert len(btc_kept) == 1
    assert len(f5_kept[0].corroborating_sources) == 1
    assert "tradingview.com" in f5_kept[0].corroborating_sources[0]["url"]
    assert "$700M" in f5_kept[0].corroborating_sources[0]["excerpt"]

    # Deterministic synthesis explicitly preserves divergent $900M vs $700M catch
    asyncio.run(synthesize_stream_briefs([f5_kept[0]], env={}))
    assert "$900M" in f5_kept[0].real_impact_catch or "$900 million" in f5_kept[0].real_impact_catch
    assert "$700M" in f5_kept[0].real_impact_catch

    # Cross-run 48h history echo suppression blocks follow-up market commentary echoes
    btc_next_run = _item(
        title="Bitcoin drops again as Wall Street weighs quantum AI risks",
        url="https://outlet9.org/btc-echo-next",
        source="Outlet 9",
        category=BUCKET_SECURITY_POLICY,
        tier=2,
        now=now + timedelta(hours=6),
    )
    admitted2, _, stats2 = deduplicate_items([btc_next_run], updated_hist, now=now + timedelta(hours=6))
    assert admitted2 == []
    assert stats2.skipped_history == 1


def test_smart_tools_filter_business_reroute_and_news_noise() -> None:
    """Drop <5 commit micro-patches, Talk Python/PyCon/2019 archive plugs, <75 stars/day repos; keep flagship & security fixes."""
    now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)

    micro_lc_core = _item(
        title="langchain-ai/langchain langchain-core==1.9.1",
        url="https://github.com/langchain-ai/langchain/releases/tag/langchain-core==1.9.1",
        source="GitHub Release (langchain-ai/langchain)",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        full_content="Changes since langchain-core==1.9.0: * chore(core): fix retry timeout (#29100)",
        metadata={"collector": "github_releases_atom"},
        now=now,
    )
    micro_lc_openai = _item(
        title="langchain-ai/langchain langchain-openai==1.8.7",
        url="https://github.com/langchain-ai/langchain/releases/tag/langchain-openai==1.8.7",
        source="GitHub Release (langchain-ai/langchain)",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        full_content="Minor version cleanup bump (#29102).",
        metadata={"collector": "github_releases_atom"},
        now=now,
    )
    pytorch_trunk_test = _item(
        title="pytorch/pytorch trunk/8390904d99e0a02ab05901d9c975cc155502e0c2: [Test] Fix rms_norm skip",
        url="https://github.com/pytorch/pytorch/releases/tag/trunk%2F8390904d99e0a02ab05901d9c975cc155502e0c2",
        source="GitHub Release (pytorch/pytorch)",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        full_content="Fix rms_norm skip conditions.",
        metadata={"collector": "github_releases_atom", "tag": "trunk/8390904d99e0a02ab05901d9c975cc155502e0c2"},
        now=now,
    )
    pydantic_bleeding = _item(
        title="pydantic/pydantic-ai CLAI2 bleeding",
        url="https://github.com/pydantic/pydantic-ai/releases/tag/clai2-bleeding",
        source="GitHub Release (pydantic/pydantic-ai)",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        full_content="Rebuild dists from main.",
        metadata={"collector": "github_releases_atom", "tag": "clai2-bleeding"},
        now=now,
    )
    micro_security_keep = _item(
        title="langchain-ai/langchain langchain-core==1.9.2",
        url="https://github.com/langchain-ai/langchain/releases/tag/langchain-core==1.9.2",
        source="GitHub Release (langchain-ai/langchain)",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        full_content="Security fix for CVE-2026-44102 preventing serialization injection (#29155).",
        metadata={"collector": "github_releases_atom"},
        now=now,
    )
    sglang_keep = _item(
        title="sgl-project/sglang v0.6.0",
        url="https://github.com/sgl-project/sglang/releases/tag/v0.6.0",
        source="GitHub Release (sgl-project/sglang)",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        full_content="\n".join(f"* feat(kernel): optimization #{3000 + i}" for i in range(6)),
        metadata={"collector": "github_releases"},
        now=now,
    )
    talk_python_plug = _item(
        title="Episode #499 on Talk Python To Me — Web frameworks meetup",
        url="https://simonwillison.net/2026/Dec/4/talk-python/",
        source="Simon Willison",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        full_content="I joined Michael Kennedy on Talk Python To Me ahead of PyCon US deadlines.",
        now=now,
    )
    old_map_plug = _item(
        title="Map tiles revisited (Advent Day 4, 2019 archive)",
        url="https://simonwillison.net/2026/Dec/4/2019-map/",
        source="Simon Willison",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        full_content="Reposting my 2019 map archive notes for Advent Day 4.",
        now=now,
    )
    low_gh_trending = _item(
        title="user/tiny-wrapper — Minimal API wrapper",
        url="https://github.com/user/tiny-wrapper",
        source="GitHub Trending",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=2,
        full_content="Minimal API wrapper | 28 stars today",
        metadata={"collector": "github_trending", "stars_today": 28, "total_stars": 140},
        now=now,
    )
    high_gh_trending = _item(
        title="ChromeDevTools/chrome-devtools-mcp — MCP server for live Chrome DevTools automation",
        url="https://github.com/ChromeDevTools/chrome-devtools-mcp",
        source="GitHub Trending",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=2,
        full_content="Official MCP server for Chrome DevTools control | 210 stars today",
        metadata={"collector": "github_trending", "stars_today": 210, "total_stars": 3400},
        now=now,
    )
    anthropic_biz_deal = _item(
        title="Anthropic signs $1.5B enterprise AI services deal with global consulting partners",
        url="https://techcrunch.com/anthropic-1-5b-services",
        source="TechCrunch AI",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=2,
        full_content="Anthropic finalized a $1.5 billion multi-year enterprise services contract.",
        now=now,
    )
    anime_ckpt = _item(
        title="HotaruBreedAnima v4 Anime LoRA Checkpoint Released",
        url="https://huggingface.co/hotarubreedanima",
        source="Hugging Face Blog",
        category=BUCKET_GLOBAL_LABS,
        tier=1,
        full_content="Anime character LoRA finetune checkpoint for illustration rendering.",
        now=now,
    )
    campus_cheat = _item(
        title="Report finds university students caught cheating with ChatGPT rose 14%",
        url="https://example.org/campus-cheating",
        source="Techmeme",
        category=BUCKET_GLOBAL_LABS,
        tier=2,
        full_content="Academic dishonesty cases involving college students rose this semester.",
        now=now,
    )

    assert is_micro_patch_release(micro_lc_core) is True
    assert is_micro_patch_release(micro_lc_openai) is True
    assert is_micro_patch_release(micro_security_keep) is False
    assert is_micro_patch_release(sglang_keep) is False
    assert is_low_signal_tool_item(talk_python_plug) is True
    assert is_low_signal_tool_item(old_map_plug) is True
    assert is_low_signal_tool_item(low_gh_trending) is True
    assert is_low_signal_tool_item(pytorch_trunk_test) is True
    assert is_low_signal_tool_item(pydantic_bleeding) is True
    assert is_low_signal_tool_item(high_gh_trending) is False

    kept, _ = asyncio.run(
        run_decision_gates(
            [
                micro_lc_core,
                micro_lc_openai,
                pytorch_trunk_test,
                pydantic_bleeding,
                micro_security_keep,
                sglang_keep,
                talk_python_plug,
                old_map_plug,
                low_gh_trending,
                high_gh_trending,
                anthropic_biz_deal,
                anime_ckpt,
                campus_cheat,
            ],
            history_entries=[],
            env={},
            now=now,
        )
    )
    by_title = {it.title: it for it in kept}
    assert micro_lc_core.title not in by_title
    assert micro_lc_openai.title not in by_title
    assert pytorch_trunk_test.title not in by_title
    assert pydantic_bleeding.title not in by_title
    assert talk_python_plug.title not in by_title
    assert old_map_plug.title not in by_title
    assert low_gh_trending.title not in by_title
    assert anime_ckpt.title not in by_title
    assert campus_cheat.title not in by_title

    assert micro_security_keep.title in by_title
    assert sglang_keep.title in by_title
    assert high_gh_trending.title in by_title
    # Enterprise $1.5B business deal rerouted out of TOOLS_WORKFLOWS into GLOBAL_LABS
    assert by_title[anthropic_biz_deal.title].category == BUCKET_GLOBAL_LABS


def test_truth_labels_inc42_advisory_and_newsletter_digest_linking_arxiv() -> None:
    """Inc42 'reportedly' on regulatory advisory != SPECULATION; Latent Space linking arXiv != RESEARCH."""
    now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    inc42_npci = _item(
        title="NPCI & Aadhaar AI Identity Checks Reportedly Tightened Under New Fraud Advisory",
        url="https://inc42.com/buzz/npci-aadhaar-ai-advisory/",
        source="Inc42",
        category=BUCKET_INDIA_AI,
        tier=2,
        full_content="NPCI and Aadhaar ecosystem banks reportedly updated risk rules following an official fraud advisory.",
        now=now,
    )
    assert assign_verification_label(inc42_npci) == LABEL_EARLY_REPORT

    latent_digest = _item(
        title="[AINews] Top Frontier Reasoning & Tooling Roundup",
        url="https://www.latent.space/p/ainews-frontier-roundup",
        primary_research_url="https://arxiv.org/abs/2612.04444",
        source="Latent Space",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=1,
        full_content="Digest covering recent engineering workflows and referencing https://arxiv.org/abs/2612.04444.",
        now=now,
    )
    assert assign_verification_label(latent_digest) == LABEL_EARLY_REPORT

    actual_paper = _item(
        title="Efficient Sparse Attention Kernels",
        url="https://arxiv.org/abs/2612.04444",
        primary_research_url="https://arxiv.org/abs/2612.04444",
        source="arXiv cs.LG",
        category=BUCKET_RESEARCH_PAPERS,
        tier=2,
        now=now,
    )
    assert assign_verification_label(actual_paper) == LABEL_RESEARCH_PREPRINT


def test_two_layer_split_macro_shift_deep_gmail_reader_and_clean_punctuation(tmp_path: Path) -> None:
    """Gmail capped <=15 News (<=5 papers) / <=12 Tools <62KB with Macro Shift & clean punct; Drive retains 100%."""
    now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    items: List[NewsItem] = []

    for i in range(10):
        it = _item(
            title=f"Global Lab Breakthrough Model Release {i}",
            url=f"https://openai.com/news/breakthrough-{i}",
            source="OpenAI News",
            category=BUCKET_GLOBAL_LABS,
            tier=1,
            full_content=(
                f"OpenAI introduced model checkpoint {i} cutting latency by {15 + i}% across 128K contexts. "
                f"Enterprise API throughput improved {2 + (i % 3)}.5x on multi-step tool tasks. "
                f"Independent evaluations recorded 88.{i}% accuracy on coding suites. "
                "Developers can switch endpoints immediately via existing SDK clients."
            ),
            now=now,
        )
        it.verification_label = LABEL_OFFICIAL_PRIMARY
        compute_and_attach_objective_score(it, now=now)
        items.append(it)

    for i in range(10):
        paper = _item(
            title=f"Sparse Reasoning Architecture Paper {i}",
            url=f"https://arxiv.org/abs/2612.{20000 + i}",
            primary_research_url=f"https://arxiv.org/abs/2612.{20000 + i}",
            source="arXiv cs.LG",
            category=BUCKET_RESEARCH_PAPERS,
            tier=2,
            full_content=f"Research study {i} achieves 3.1x speedup with 45% lower KV cache memory on long documents.",
            now=now,
        )
        paper.verification_label = LABEL_RESEARCH_PREPRINT
        compute_and_attach_objective_score(paper, now=now)
        items.append(paper)

    for i in range(18):
        tool = _item(
            title=f"org/tool-{i} v2.{i}.0 — Fast AI Runner",
            url=f"https://github.com/org/tool-{i}/releases/tag/v2.{i}.0",
            primary_research_url=f"https://github.com/org/tool-{i}",
            source=f"GitHub Release (org/tool-{i})",
            category=BUCKET_TOOLS_WORKFLOWS,
            tier=1,
            full_content=f"Release v2.{i}.0 delivers 2.4x faster token streaming and adds strict schema checks.",
            metadata={"collector": "github_releases"},
            now=now,
        )
        tool.verification_label = LABEL_OFFICIAL_PRIMARY
        compute_and_attach_objective_score(tool, now=now)
        items.append(tool)

    top_items, archive_items = curate_top_editions(items, max_news=15, max_research_papers=5, max_tools=12)
    top_news = [it for it in top_items if it.stream == STREAM_NEWS_RESEARCH]
    top_tools = [it for it in top_items if it.stream == STREAM_TOOLS_WORKFLOWS]
    top_papers = [it for it in top_news if it.category == BUCKET_RESEARCH_PAPERS]

    assert len(top_news) == 15
    assert len(top_papers) <= 5
    assert len(top_tools) == 12
    assert len(top_items) + len(archive_items) == len(items)

    # Also test punctuation glitch cleaner
    assert normalize_clean_punctuation('F5 confirmed the deal.".') == 'F5 confirmed the deal."'
    assert normalize_clean_punctuation("Throughput jumped 3.2x..") == "Throughput jumped 3.2x."

    synth_tel = asyncio.run(synthesize_stream_briefs(top_items, env={}))
    assert len(synth_tel.macro_shift) == 3

    bundles = format_dual_streams(
        top_items,
        slot="evening",
        output_dir=tmp_path,
        now=now,
        archive_items=archive_items,
        macro_shift=synth_tel.macro_shift,
        reader_dir=tmp_path / "docs",
    )

    news_b = bundles[STREAM_NEWS_RESEARCH]
    tools_b = bundles[STREAM_TOOLS_WORKFLOWS]
    assert news_b.html_bytes < 62 * 1024
    assert tools_b.html_bytes < 62 * 1024
    assert "TODAY&#39;S MACRO SHIFT" in news_b.html_content
    assert "Real Impact &amp; Catch:" in news_b.html_content
    assert "Real Impact &amp; Catch:" in tools_b.html_content
    assert validate_all_bundles(bundles, top_items).passed is True

    # JSON and MD must preserve 100% of remaining raw items inside full_archive_items
    news_json = json.loads(news_b.json_content)
    tools_json = json.loads(tools_b.json_content)
    assert len(news_json["top_edition"]) == 15
    assert len(news_json["full_archive_items"]) == 5  # 20 total News - 15 top = 5 archived
    assert news_json["total_preserved_count"] == 20
    assert len(tools_json["top_edition"]) == 12
    assert len(tools_json["full_archive_items"]) == 6  # 18 total Tools - 12 top = 6 archived
    assert "## Full Archive Items (`full_archive_items`" in news_b.markdown_content

    # Deep Reader View contains structured sections
    assert news_b.reader_path is not None
    reader_html = news_b.reader_path.read_text(encoding="utf-8")
    assert "Full Breakdown" in reader_html
    assert "Hard Numbers &amp; Specs" in reader_html
    assert "Real Impact &amp; Catch:" in reader_html


def test_github_readme_short_rss_backfill_and_openrouter_full_metadata() -> None:
    """Hydrate <400-char/teaser RSS + GitHub Trending READMEs (stripping badges) + OpenRouter full specs."""
    now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)

    short_rss = _item(
        title="Dark Reading AI Supply Chain Compromise",
        url="https://www.darkreading.com/ai-supply-chain",
        source="Dark Reading",
        category=BUCKET_SECURITY_POLICY,
        short_overview="Attackers targeted model registries and Its",
        full_content="Attackers targeted model registries and Its",  # < 400 chars & dangling teaser word!
        now=now,
    )
    assert needs_full_text_hydration(short_rss) is True

    trending_html = """
    <html><body>
      <article class="Box-row">
        <h2><a href="/acme-ai/agent-router">acme-ai / agent-router</a></h2>
        <p>Fast semantic MCP router for multi-agent tool calls</p>
        <span itemprop="programmingLanguage">Python</span>
        <a href="/acme-ai/agent-router/stargazers">1,840</a>
        <span class="d-inline-block float-sm-right">195 stars today</span>
      </article>
    </body></html>
    """
    full_article_html = """
    <html><head>
      <script type="application/ld+json">
      {"@type":"NewsArticle","articleBody":"Researchers confirmed that attackers poisoned three enterprise AI plugins, impacting 42,000 developer workstations with automated credential harvesting across CI pipelines."}
      </script>
    </head><body><article><p>Short intro.</p></article></body></html>
    """
    readme_md = """
    <!-- header comment -->
    [![Build](https://img.shields.io/badge/build-passing-green)](https://ci.example.org)
    # Agent Router
    Agent Router routes Model Context Protocol tool calls across local and cloud LLM backends with 3.4x lower orchestration overhead and built-in retry circuit breakers.
    Installation requires Python 3.11+ and exposes an OpenAI-compatible proxy endpoint out of the box.
    """
    openrouter_payload = {
        "data": [
            {
                "id": "acme/open-reasoner-70b:free",
                "name": "Acme: Open Reasoner 70B (free)",
                "created": int(now.timestamp()) - 3600,
                "context_length": 131072,
                "description": (
                    "Open Reasoner 70B delivers sustained multi-step mathematical and software engineering performance "
                    "across 131K token contexts without degrading retrieval recall on dense repositories."
                ),
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"modality": "text->text"},
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "github.com/trending" in u:
            return httpx.Response(200, text=trending_html)
        if "darkreading.com/ai-supply-chain" in u:
            return httpx.Response(200, text=full_article_html)
        if "raw.githubusercontent.com/acme-ai/agent-router/HEAD/README.md" in u:
            return httpx.Response(404)
        if "raw.githubusercontent.com/acme-ai/agent-router/main/README.md" in u:
            return httpx.Response(200, text=readme_md)
        if "openrouter.ai/api/v1/models" in u:
            return httpx.Response(200, json=openrouter_payload)
        raise AssertionError(f"Unexpected request URL: {u}")

    async def _run_hydration():
        import src.security as sec_mod
        orig_safe = sec_mod.is_safe_url

        async def _allow(_u: str):
            return (True, "ok")

        sec_mod.is_safe_url = _allow
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                tel = FetchTelemetry()
                tr_items = await collect_github_trending(
                    client,
                    {"enabled": True, "languages": ["python"], "require_ai_filter": True},
                    now=now,
                    tools_keywords=["mcp", "agent", "llm"],
                    telemetry=tel,
                    sem=asyncio.Semaphore(2),
                )
                assert len(tr_items) == 1
                assert tr_items[0].metadata["stars_today"] == 195
                assert tr_items[0].metadata["total_stars"] == 1840

                await _enrich_item_full_text(client, short_rss, asyncio.Semaphore(2), telemetry=tel)
                await _enrich_item_full_text(client, tr_items[0], asyncio.Semaphore(2), telemetry=tel)

                or_items = await collect_openrouter_models(
                    client,
                    {"enabled": True, "url": "https://openrouter.ai/api/v1/models", "limit": 5},
                    now=now,
                    lookback_hours=48,
                    telemetry=tel,
                    sem=asyncio.Semaphore(2),
                )
                return tel, tr_items[0], or_items[0]
        finally:
            sec_mod.is_safe_url = orig_safe

    tel, hydrated_repo, or_item = asyncio.run(_run_hydration())
    assert tel.rss_backfilled_count == 1
    assert tel.github_readme_fetched_count == 1
    assert "42,000 developer workstations" in short_rss.full_content
    assert "3.4x lower orchestration overhead" in hydrated_repo.full_content
    assert "img.shields.io" not in hydrated_repo.full_content
    assert "131,072 token context" in or_item.full_content
    assert "Free tier" in or_item.full_content
    assert "without degrading retrieval recall" in or_item.full_content
