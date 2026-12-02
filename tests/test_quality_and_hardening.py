"""Phase 4C future-proof hardening, pre-delivery Quality Guard, and health-monitor tests."""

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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.decision_gate import (
    DEFAULT_429_DELAYS,
    DEFAULT_PACING_SECONDS,
    GeminiDecisionClient,
    assign_verification_label,
)
from src.dedup import (
    MAX_HISTORY_RECORDS,
    build_updated_history_state,
    deduplicate_items,
    load_seen_history,
    normalize_title,
    prune_seen_history,
    save_seen_history,
)
from src.fetcher import (
    _enrich_item_full_text,
    is_sparse_or_title_only_item,
    is_sponsored_item,
    is_trivial_pr,
)
from src.formatter import StreamBundle, format_dual_streams, select_round_robin_subset
from src.health import (
    format_health_footer_line,
    load_source_health,
    save_source_health,
    update_source_health,
    write_github_step_summary,
)
from src.main import run_pipeline, parse_args
from src.models import (
    BUCKET_GLOBAL_LABS,
    BUCKET_INDIA_AI,
    BUCKET_RESEARCH_PAPERS,
    BUCKET_SECURITY_POLICY,
    BUCKET_TOOLS_WORKFLOWS,
    LABEL_CORROBORATED,
    LABEL_EARLY_REPORT,
    LABEL_RESEARCH_PREPRINT,
    LABEL_RUMOR_SPECULATION,
    NewsItem,
    format_cluster_source_line,
)
from src.quality_guard import QualityGuardError, validate_all_bundles, validate_stream_bundle
from src.security import extract_clean_overview, strip_markdown_formatting, truncate_on_word_boundary


def _item(
    *,
    title: str = "Sample AI Signal",
    url: str = "https://example.org/ai-signal",
    source: str = "OpenAI News",
    category: str = BUCKET_GLOBAL_LABS,
    tier: int = 1,
    short_overview: str = "Verified technical release summary.",
    full_content: str = "Detailed technical overview describing new capabilities and benchmarks.",
    author: str = "",
    hours_ago: float = 2.0,
    now: datetime | None = None,
    metadata: Dict[str, Any] | None = None,
) -> NewsItem:
    ref = now or datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc)
    return NewsItem(
        title=title,
        url=url,
        primary_research_url=None,
        published_at=ref - timedelta(hours=hours_ago),
        source=source,
        category=category,
        tier=tier,
        short_overview=short_overview,
        full_content=full_content,
        author=author,
        metadata=metadata or {},
    )


def test_rate_limit_defaults_and_429_cross_window_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_PACING_SECONDS == 15.0
    assert DEFAULT_429_DELAYS == (20.0, 45.0, 65.0)

    recorded_sleeps: List[float] = []

    async def fake_sleep(seconds: float) -> None:
        recorded_sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            return httpx.Response(429, text="rate limit")
        return httpx.Response(
            200,
            json={
                "model": "gemini-decision-1",
                "answers": {
                    "q0": {"noul": 0.91, "confidence": 0.91},
                    "q1": {"noul": 0.88, "confidence": 0.88},
                },
            },
        )

    async def _run() -> Dict[str, Any]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = GeminiDecisionClient(api_key="test-key", http_client=http_client)
            client._calls_made = 1  # Trigger pre-call pacing too
            return await client.evaluate_batch(
                "Input block",
                [
                    {"id": "q0", "type": "noul", "instructions": "Keep?"},
                    {"id": "q1", "type": "noul", "instructions": "Keep?"},
                ],
            )

    res = asyncio.run(_run())
    assert attempts == 4
    assert res["q0"]["noul"] == 0.91
    assert recorded_sleeps == [15.0, 20.0, 45.0, 65.0]


def test_sponsored_cues_and_pr_noise_filters() -> None:
    assert is_sponsored_item("Endpoint Security (Sponsored by Specops Software)") is True
    assert is_sponsored_item("Model Launch", author="Partner Content Desk") is True
    assert is_sponsored_item("Paid Post: Enterprise GenAI Adoption") is True
    assert is_sponsored_item("Promoted: New Inference Platform") is True
    assert is_sponsored_item("Regular Engineering Article", author="Promoted Partner") is True
    assert is_sponsored_item("OpenAI researcher promoted to VP of Systems", author="TechCrunch") is False

    for bad_pr in (
        "[Test][KV Offload] Fix asynchronous cache barrier",
        "Scheduler fix [CI] skip Windows runner",
        "[Chore] bump ruff to 0.8.0",
        "Update README [Docs]",
        "Add unit test coverage for attention mask",
        "Fix flake in distributed tensor parallel test",
        'Revert "feat: add speculative decoding v2"',
    ):
        assert is_trivial_pr(bad_pr) is True, f"Expected trivial PR rejection: {bad_pr!r}"

    assert is_trivial_pr("[RFC] Implement FlashAttention-3 fused KV cache") is False


def test_four_outlet_soket_ai_merge_and_shortened_source_line(tmp_path: Path) -> None:
    now = datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc)
    outlets = [
        _item(
            title="Soket AI lands 27 million seed funding for IndiaAI foundation models - CXOToday.com",
            source="IndiaAI Updates (CXOToday.com)",
            category=BUCKET_INDIA_AI,
            tier=1,
            url="https://news.google.com/rss/articles/soket-cxo",
            metadata={"publisher_domain": "cxotoday.com"},
            now=now,
        ),
        _item(
            title="Bengaluru's Soket AI Raises 27 Mn In Seed Round | Business Standard",
            source="IndiaAI Updates (Business Standard)",
            category=BUCKET_INDIA_AI,
            tier=1,
            url="https://news.google.com/rss/articles/soket-bs",
            metadata={"publisher_domain": "business-standard.com"},
            now=now,
        ),
        _item(
            title="SoketAI raises 27M to scale sovereign IndiaAI models - BW Disrupt",
            source="IndiaAI Updates (BW Disrupt)",
            category=BUCKET_INDIA_AI,
            tier=1,
            url="https://news.google.com/rss/articles/soket-bw",
            metadata={"publisher_domain": "bwdisrupt.com"},
            now=now,
        ),
        _item(
            title="IndiaAI backs SoketAI 27 million funding round - Moneycontrol.com",
            source="IndiaAI Updates (BusinessLine)",
            category=BUCKET_INDIA_AI,
            tier=1,
            url="https://news.google.com/rss/articles/soket-bl",
            metadata={"publisher_domain": "thehindubusinessline.com"},
            now=now,
        ),
        _item(
            title="Soket AI lands 27 million financing from India AI mission, Bajaj and others to scale domestic models",
            source="IndiaAI Updates (Moneycontrol.com)",
            category=BUCKET_INDIA_AI,
            tier=1,
            url="https://news.google.com/rss/articles/soket-mc",
            metadata={"publisher_domain": "moneycontrol.com"},
            now=now,
        ),
        _item(
            title="IndiaAI Mission-backed startup Soket AI raises USD 27 million seed round to build sovereign AI",
            source="IndiaAI Updates (NDTV Profit)",
            category=BUCKET_INDIA_AI,
            tier=1,
            url="https://news.google.com/rss/articles/soket-ndtv",
            metadata={"publisher_domain": "ndtvprofit.com"},
            now=now,
        ),
        _item(
            title="Soket AI raises 27 Mn seed round",
            source="Entrackr",
            category=BUCKET_INDIA_AI,
            tier=2,
            url="https://entrackr.com/soket-27mn",
            now=now,
        ),
        _item(
            title="OpenAI unveils next-gen multimodal safety framework | Business Standard",
            source="Global Lab Watch",
            category=BUCKET_GLOBAL_LABS,
            tier=2,
            url="https://example.com/openai-safety",
            now=now,
        ),
    ]

    assert "business standard" not in normalize_title("Soket AI Raises 27 Mn | Business Standard")
    assert "moneycontrol" not in normalize_title("Soket AI Raises 27 Mn - Moneycontrol.com")

    admitted, _, stats = deduplicate_items(outlets, {"items": []}, now=now)
    assert len(admitted) == 2
    assert stats.merged_corroborations == 3

    soket = [it for it in admitted if "Soket" in it.title][0]
    expected_src = "Sources: IndiaAI Updates (CXOToday.com) + Business Standard + BW Disrupt + BusinessLine"
    assert format_cluster_source_line(soket.source, soket.corroborating_sources) == expected_src

    bundles = format_dual_streams(admitted, slot="morning", output_dir=tmp_path, now=now)
    news = bundles["news_research"]
    assert "Sources: CXOToday.com + Business Standard + BW Disrupt + BusinessLine" in news.html_content
    assert "2+ SOURCES" in news.html_content
    assert "IndiaAI Updates (Business Standard)" not in news.html_content
    assert validate_stream_bundle(news) == []


def test_hf_blog_backfill_markdown_strip_and_balanced_trim(tmp_path: Path) -> None:
    now = datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc)
    hf_item = _item(
        title="SmolAgents V2: Native Sandbox Tool Calling",
        url="https://huggingface.co/blog/smolagents-v2",
        source="Hugging Face Blog",
        category=BUCKET_GLOBAL_LABS,
        full_content="SmolAgents V2 Native Sandbox Tool Calling",  # Title-only & <60 chars
        short_overview="SmolAgents V2: Native Sandbox Tool Calling",
        now=now,
    )
    assert is_sparse_or_title_only_item(hf_item) is True

    reordered_item = _item(
        title="Open Source Inference Kernel Benchmark Suite",
        full_content="Benchmark Suite: Open Source Kernel Inference",
        now=now,
    )
    assert is_sparse_or_title_only_item(reordered_item) is True

    article_html = """
    <html><body><main>
      <div>Back to Articles Published Nov 30, 2026 Upvote 12 Follow</div>
      <p>📄 Tech Report | 🤗 Models | 💻 Code</p>
      <h2>Overview</h2>
      <p>**SmolAgents V2** introduces `sandboxed` Python execution across remote containers with zero local host side effects and full OpenTelemetry tracing.</p>
    </main></body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=article_html, headers={"content-type": "text/html"})

    async def _enrich() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            await _enrich_item_full_text(client, hf_item, asyncio.Semaphore(2))

    asyncio.run(_enrich())
    assert "Back to Articles" not in hf_item.full_content
    assert "Back to Articles" not in hf_item.short_overview
    assert "sandboxed" in hf_item.full_content
    assert "sandboxed Python execution" in hf_item.short_overview
    assert "##" not in hf_item.short_overview
    assert "**" not in hf_item.short_overview
    assert "`" not in hf_item.short_overview

    assert (
        strip_markdown_formatting("## Section\n- __Bold__ insight via [Spec](https://x.ai/s)")
        == "Section Bold insight via Spec"
    )
    assert truncate_on_word_boundary("Fast distributed kernel runtime built in Rust", 25).endswith("...")

    # Test largest-bucket trimming preserves ALL 4 SECURITY_POLICY items when trimmed from 65 -> 30
    items = (
        [_item(title=f"Global {i}", url=f"https://openai.com/g-{i}", category=BUCKET_GLOBAL_LABS, now=now) for i in range(40)]
        + [_item(title=f"Security {i}", url=f"https://cisa.gov/s-{i}", category=BUCKET_SECURITY_POLICY, now=now) for i in range(4)]
        + [_item(title=f"India {i}", url=f"https://inc42.com/i-{i}", category=BUCKET_INDIA_AI, now=now) for i in range(20)]
    )
    subset = select_round_robin_subset(items, [BUCKET_GLOBAL_LABS, BUCKET_INDIA_AI, BUCKET_SECURITY_POLICY], 30)
    sec_kept = [it for it in subset if it.category == BUCKET_SECURITY_POLICY]
    assert len(sec_kept) == 4


def test_quality_guard_passes_valid_and_blocks_defects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc)
    clean_items = [
        _item(title="OpenAI Release Notes", url="https://openai.com/news/r1", category=BUCKET_GLOBAL_LABS, now=now),
        _item(title="IndiaAI Sovereign Cluster", url="https://inc42.com/i1", category=BUCKET_INDIA_AI, tier=2, now=now),
        _item(title="NIST AI Security Guidance", url="https://cisa.gov/s1", category=BUCKET_SECURITY_POLICY, tier=2, now=now),
    ]
    bundles = format_dual_streams(clean_items, slot="morning", output_dir=tmp_path, now=now)
    report = validate_all_bundles(bundles, clean_items)
    assert report.passed is True
    assert report.streams_checked == ["news_research"]

    good_b = bundles["news_research"]

    # 1. Size breach
    oversized = dataclasses.replace(good_b, html_content="A" * 64_000)
    with pytest.raises(QualityGuardError, match="Inline HTML size"):
        validate_all_bundles({"news_research": oversized})

    # 2. Missing active bucket
    no_sec_html = good_b.html_content.replace("AI Security &amp; Policy", "Other Heading")
    with pytest.raises(QualityGuardError, match="SECURITY_POLICY"):
        validate_all_bundles({"news_research": dataclasses.replace(good_b, html_content=no_sec_html)})

    # 3. Raw Markdown token in card <p>
    md_html = good_b.html_content.replace("Verified technical release summary.", "## Heading **Bold**")
    with pytest.raises(QualityGuardError, match="Raw Markdown"):
        validate_all_bundles({"news_research": dataclasses.replace(good_b, html_content=md_html)})

    # 4. UNCONFIRMED label in JSON/HTML
    unconf_json = good_b.json_content.replace("OFFICIAL PRIMARY", "UNCONFIRMED")
    with pytest.raises(QualityGuardError, match="UNCONFIRMED"):
        validate_all_bundles({"news_research": dataclasses.replace(good_b, json_content=unconf_json)})

    # 5. Duplicate canonical URL
    parsed_j = json.loads(good_b.json_content)
    parsed_j["items"].append(dict(parsed_j["items"][0], title="Duplicate Story Variant"))
    with pytest.raises(QualityGuardError, match="Duplicate canonical URL"):
        validate_all_bundles({"news_research": dataclasses.replace(good_b, json_content=json.dumps(parsed_j))})

    # 6. Sponsored & [Test] leak + block SMTP delivery inside main.run_pipeline
    bad_json = json.loads(good_b.json_content)
    bad_json["items"][0]["title"] = "[Test] Sponsored by RogueCorp"
    with pytest.raises(QualityGuardError):
        validate_all_bundles({"news_research": dataclasses.replace(good_b, json_content=json.dumps(bad_json))})

    # Integration check: run_pipeline aborts with code 1 and never invokes deliver_streams on QualityGuardError
    import src.main as main_mod
    from src.decision_gate import GateTelemetry
    from src.fetcher import FetchTelemetry
    from src.synthesizer import SynthesisTelemetry

    deliver_called = False

    async def fake_fetch(*args, **kwargs):
        return [
            _item(
                title="Normal Item",
                url="https://openai.com/news/ok",
                short_overview="Clean summary",
                now=now,
            )
        ], FetchTelemetry()

    async def fake_gates(*args, **kwargs):
        return [
            _item(
                title="[Test] Bad PR Title Leak",
                url="https://github.com/vllm-project/vllm/pull/9",
                source="GitHub Merged PR (vllm-project/vllm)",
                category=BUCKET_TOOLS_WORKFLOWS,
                now=now,
            )
        ], GateTelemetry()

    async def fake_synth(*args, **kwargs):
        return SynthesisTelemetry(mode="deterministic", model_used="deterministic")

    def fake_deliver(*args, **kwargs):
        nonlocal deliver_called
        deliver_called = True
        raise AssertionError("deliver_streams must NEVER run after QualityGuardError")

    monkeypatch.setattr(main_mod, "fetch_all_sources", fake_fetch)
    monkeypatch.setattr(main_mod, "run_decision_gates", fake_gates)
    monkeypatch.setattr(main_mod, "synthesize_stream_briefs", fake_synth)
    monkeypatch.setattr(main_mod, "deliver_streams", fake_deliver)
    monkeypatch.setattr(main_mod, "REPO_ROOT", tmp_path)

    out_dir = tmp_path / "pipeline_out"
    hist_f = tmp_path / "seen.json"
    health_f = tmp_path / "health.json"
    args = parse_args([
        "--slot", "morning",
        "--config", str(REPO_ROOT / "config" / "sources.yaml"),
        "--state", str(hist_f),
        "--health-state", str(health_f),
        "--output-dir", str(out_dir),
    ])
    exit_code = asyncio.run(run_pipeline(args))
    assert exit_code == 1
    assert deliver_called is False


def test_source_health_3_fail_alert_and_self_healing_state(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    now = datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc)
    health_path = tmp_path / "source_health.json"
    health_path.write_text("{broken json!!!", encoding="utf-8")

    with caplog.at_level("WARNING"):
        state = load_source_health(health_path)
    assert state["sources"] == {}
    assert any("Corrupted" in rec.message for rec in caplog.records)

    statuses = {
        "Dead Feed": {
            "name": "Dead Feed",
            "url": "https://dead.example/rss",
            "category": BUCKET_GLOBAL_LABS,
            "ok": False,
            "optional_best_effort": False,
            "error": "HTTP 404",
        },
        "Reddit r/LocalLLaMA": {
            "name": "Reddit r/LocalLLaMA",
            "url": "https://www.reddit.com/r/LocalLLaMA/hot.json",
            "category": BUCKET_TOOLS_WORKFLOWS,
            "ok": False,
            "optional_best_effort": True,
            "error": "HTTP 403",
        },
    }

    flagged: List[Dict[str, Any]] = []
    for i in range(3):
        state, flagged = update_source_health(state, statuses, now=now + timedelta(hours=i))

    # Only non-optional source flagged at >= 3 fails; optional Reddit stays excluded
    assert len(flagged) == 1
    assert flagged[0]["name"] == "Dead Feed"
    assert flagged[0]["consecutive_failures"] == 3
    footer = format_health_footer_line(flagged)
    assert footer is not None and "Dead Feed (3x)" in footer and "Reddit" not in footer

    save_source_health(health_path, state)
    reloaded = load_source_health(health_path)
    assert reloaded["sources"]["Dead Feed"]["consecutive_failures"] == 3

    # Step summary check + footer inside formatted HTML
    summary_file = tmp_path / "step_summary.md"
    bundles = format_dual_streams(
        [_item(now=now)],
        slot="morning",
        output_dir=tmp_path / "out",
        now=now,
        health_alerts=[footer],
    )
    assert "Source Health Watch" in bundles["news_research"].html_content
    ok_sum = write_github_step_summary(
        slot="morning",
        dry_run=True,
        mode="live",
        fallback_active=False,
        api_calls=3,
        admitted=[_item(now=now)],
        bundles=bundles,
        quality_passed=True,
        failing_sources=flagged,
        summary_path=summary_file,
    )
    assert ok_sum is True
    md_sum = summary_file.read_text(encoding="utf-8")
    assert "Dead Feed" in md_sum and "`PASSED`" in md_sum

    # seen_history corrupted recovery + 2500 record cap pruning oldest first
    hist_path = tmp_path / "seen_history.json"
    hist_path.write_text("[not-a-dict", encoding="utf-8")
    recovered = load_seen_history(hist_path)
    assert recovered["items"] == []

    bulk_entries = [
        {"canonical_id": f"id-{idx}", "seen_at": (now - timedelta(minutes=2600 - idx)).isoformat()}
        for idx in range(2550)
    ]
    kept, pruned = prune_seen_history(bulk_entries, now=now, retention_days=14, max_entries=MAX_HISTORY_RECORDS)
    assert len(kept) == 2500
    assert pruned == 50
    # Oldest 50 (id-0..id-49) pruned, newest (id-2549) preserved
    kept_ids = {e["canonical_id"] for e in kept}
    assert "id-0" not in kept_ids
    assert "id-2549" in kept_ids

    saved_state = build_updated_history_state([_item(now=now)], recovered, now=now)
    save_seen_history(hist_path, saved_state)
    assert len(load_seen_history(hist_path)["items"]) == 1


def test_arxiv_security_paper_gets_research_preprint_not_rumor() -> None:
    now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    arxiv_sec = _item(
        title="Prompt Injection Attacks Can Leak Credentials in Multi-Tenant Agent Runtimes",
        url="https://arxiv.org/abs/2612.01234",
        source="arXiv cs.CR",
        category=BUCKET_SECURITY_POLICY,  # Even if routed to SECURITY_POLICY, arXiv still wins RESEARCH / PREPRINT
        tier=2,
        short_overview="We show adversarial tool prompts leak credentials and reportedly bypass sandboxes.",
        now=now,
    )
    assert assign_verification_label(arxiv_sec) == LABEL_RESEARCH_PREPRINT


def test_security_credential_leak_vs_explicit_rumor_label() -> None:
    now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    sec_report = _item(
        title="Cloud Audit Exposes Major Credential Leak Across Inference APIs",
        url="https://cyberscoop.com/credential-leak-audit",
        source="CyberScoop",
        category=BUCKET_SECURITY_POLICY,
        tier=2,
        short_overview="Researchers documented an exposed database causing an enterprise API key leak.",
        now=now,
    )
    rumor_report = _item(
        title="OpenAI reportedly testing new model per unnamed sources",
        url="https://example.com/rumor-next-model",
        source="Techmeme",
        category=BUCKET_GLOBAL_LABS,
        tier=2,
        short_overview="Sources familiar with internal evaluations noted unreleased checkpoint weights.",
        now=now,
    )
    assert assign_verification_label(sec_report) == LABEL_EARLY_REPORT
    assert assign_verification_label(rumor_report) == LABEL_RUMOR_SPECULATION


def test_formatter_omits_title_repeat_paragraph_without_empty_p(tmp_path: Path) -> None:
    from bs4 import BeautifulSoup

    now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    repeat_item = _item(
        title="Nvidia CEO Testifies on AI Export Controls - WJR-AM",
        url="https://news.google.com/rss/articles/nvidia-testifies",
        source="AI Leaders Radar (Google News) (WJR-AM)",
        category=BUCKET_SECURITY_POLICY,
        tier=2,
        short_overview="Nvidia CEO Testifies on AI Export Controls WJR-AM",
        full_content="Nvidia CEO Testifies on AI Export Controls - WJR-AM",
        now=now,
    )
    prose_item = _item(
        title="Sarvam launches voice model",
        url="https://inc42.com/sarvam-voice",
        source="Inc42",
        category=BUCKET_INDIA_AI,
        tier=2,
        short_overview="Sarvam launches voice model with 22 Indian languages and low-latency streaming support today.",
        now=now,
    )
    bundles = format_dual_streams([repeat_item, prose_item], slot="evening", output_dir=tmp_path, now=now)
    news_b = bundles["news_research"]
    soup = BeautifulSoup(news_b.html_content, "lxml")

    empty_ps = [p for p in soup.find_all("p") if not p.get_text(" ", strip=True)]
    assert empty_ps == []

    card_cells = [td for td in soup.find_all("td") if td.find("h3") and not td.find("table")]
    assert len(card_cells) == 2
    repeat_cell = [c for c in card_cells if "Nvidia CEO Testifies" in c.get_text()][0]
    prose_cell = [c for c in card_cells if "Sarvam launches voice model" in c.get_text()][0]
    assert repeat_cell.find("p") is None
    assert prose_cell.find("p") is not None
    assert "22 Indian languages" in prose_cell.find("p").get_text()
    assert validate_stream_bundle(news_b) == []


def test_quality_guard_rejects_arxiv_mislabeled_as_rumor(tmp_path: Path) -> None:
    now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    arxiv_item = _item(
        title="Sparse Attention Scaling on Long Sequences",
        url="https://arxiv.org/abs/2612.09999",
        source="arXiv cs.LG",
        category=BUCKET_RESEARCH_PAPERS,
        tier=2,
        now=now,
    )
    bundles = format_dual_streams([arxiv_item], slot="evening", output_dir=tmp_path, now=now)
    forced_json = bundles["news_research"].json_content.replace(
        LABEL_RESEARCH_PREPRINT, LABEL_RUMOR_SPECULATION
    )
    bad_bundle = dataclasses.replace(bundles["news_research"], json_content=forced_json)
    with pytest.raises(QualityGuardError, match="RUMOR / SPECULATION"):
        validate_all_bundles({"news_research": bad_bundle})

    arxiv_item.verification_label = LABEL_RUMOR_SPECULATION
    with pytest.raises(QualityGuardError, match="RUMOR / SPECULATION"):
        validate_all_bundles(bundles, [arxiv_item])
