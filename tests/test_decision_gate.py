"""Offline unit and negative-boundary tests for the Google Decisions API 4-Gate Engine."""

from __future__ import annotations

import asyncio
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
    DECISIONS_MODEL,
    DEFAULT_429_DELAYS,
    DEFAULT_PACING_SECONDS,
    GeminiDecisionClient,
    assign_verification_label,
    format_item_context,
    is_gate1_auto_bypass,
    run_decision_gates,
)
from src.formatter import format_dual_streams
from src.models import (
    BUCKET_GLOBAL_LABS,
    BUCKET_INDIA_AI,
    BUCKET_RESEARCH_PAPERS,
    BUCKET_TOOLS_WORKFLOWS,
    LABEL_CORROBORATED,
    LABEL_EARLY_REPORT,
    LABEL_OFFICIAL_PRIMARY,
    LABEL_RESEARCH_PREPRINT,
    LABEL_RUMOR_SPECULATION,
    STREAM_NEWS_RESEARCH,
    NewsItem,
    attach_corroborating_source,
)


def _item(
    *,
    title: str,
    source: str = "TechCrunch AI",
    category: str = BUCKET_GLOBAL_LABS,
    tier: int = 2,
    url: str = "https://example.org/news-1",
    full_content: str = "Detailed technical launch coverage covering weights, benchmarks, and API specs.",
    hours_ago: float = 3.0,
    metadata: Dict[str, Any] | None = None,
) -> NewsItem:
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    return NewsItem(
        title=title,
        url=url,
        primary_research_url=None,
        published_at=now - timedelta(hours=hours_ago),
        source=source,
        category=category,
        tier=tier,
        short_overview=full_content[:120],
        full_content=full_content,
        metadata=metadata or {"collector": "rss"},
    )


def test_decisions_batch_guard_never_sends_single_question() -> None:
    observed_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == "dummy-test-key"
        body = json.loads(request.content.decode("utf-8"))
        observed_payloads.append(body)
        q_ids = list(body["questions"].keys())
        assert 2 <= len(q_ids) <= 1000, f"Forbidden batch count {len(q_ids)}"
        answers = {qid: {"answer": True, "probability": 0.95} for qid in q_ids}
        return httpx.Response(200, json={"model": DECISIONS_MODEL, "answers": answers})

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = GeminiDecisionClient(
                api_key="dummy-test-key",
                http_client=http_client,
                pacing_seconds=0.0,
            )
            answers = await client.evaluate_batch(
                "Title: Test release",
                [{"id": "only_q", "type": "noul", "instructions": "Keep item?"}],
            )
            assert list(answers.keys()) == ["only_q"]

    asyncio.run(_run())
    assert len(observed_payloads) == 1
    assert observed_payloads[0]["model"] == "gemini-decision-1"
    assert "__calibration_probe__" in observed_payloads[0]["questions"]


def test_tier1_bypass_gates_1_to_4_filtering_and_routing() -> None:
    captured_requests: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        q_map = body["questions"]
        shared_text = body["input"]
        assert "Title:" in shared_text and "Excerpt:" in shared_text

        answers: Dict[str, Any] = {}
        for qid, q_spec in q_map.items():
            if qid == "__calibration_probe__":
                answers[qid] = {"answer": True}
                continue
            instr = q_spec["instructions"]
            if "ADMITTED as genuine AI/tech signal" in instr:
                assert "Anthropic launches Claude 4.7 frontier reasoning model" not in shared_text
                assert "IndiaAI Mission allocates 18,000" not in shared_text
                # Use exact live gemini-decision-1 wire payload shape (`noul` numeric probability)
                if f"[ITEM {qid}]" in shared_text and "30 Startups To Watch" in shared_text.split(f"[ITEM {qid}]", 1)[1].split("[ITEM ", 1)[0]:
                    answers[qid] = {"confidence": 0.91, "noul": 0.09, "type": "noul"}
                else:
                    answers[qid] = {"confidence": 0.92, "noul": 0.92, "type": "noul"}
            elif "fresh primary event" in instr:
                block = shared_text.split(f"[ITEM {qid}]", 1)[1].split("[ITEM ", 1)[0]
                is_fresh = "recap from two weeks ago" not in block.lower()
                answers[qid] = {"confidence": 0.89, "noul": 0.89 if is_fresh else 0.11, "type": "noul"}
            elif "Select the single best bucket" in instr:
                block = shared_text.split(f"[ITEM {qid}]", 1)[1].split("[ITEM ", 1)[0]
                if "Build an MCP Agent CLI step by step" in block:
                    answers[qid] = {
                        "confidence": 0.97,
                        "choice": BUCKET_TOOLS_WORKFLOWS,
                        "probabilities": {BUCKET_TOOLS_WORKFLOWS: 0.97, BUCKET_RESEARCH_PAPERS: 0.03},
                        "type": "choice",
                    }
                elif "IndiaAI" in block:
                    answers[qid] = {"confidence": 0.95, "choice": BUCKET_INDIA_AI, "type": "choice"}
                elif "Sovereign AI paper" in block:
                    answers[qid] = {"confidence": 0.94, "choice": BUCKET_RESEARCH_PAPERS, "type": "choice"}
                else:
                    answers[qid] = {"confidence": 0.93, "choice": BUCKET_GLOBAL_LABS, "type": "choice"}
            elif "semantic duplicate" in instr:
                answers[qid] = {"confidence": 0.91, "noul": 0.91, "type": "noul"}
            else:
                answers[qid] = {"confidence": 0.95, "noul": 0.95, "type": "noul"}
        return httpx.Response(200, json={"model": DECISIONS_MODEL, "answers": answers})

    # Build candidates spanning Tier-1 bypass, listicle noise, recycled recap, YT coding reroute, empty snippet, and Gate 4 semantic dup
    tier1_lab = _item(
        title="Anthropic launches Claude 4.7 frontier reasoning model",
        source="Anthropic News",
        category=BUCKET_GLOBAL_LABS,
        tier=1,
        url="https://anthropic.com/news/claude-4-7",
    )
    tier1_india = _item(
        title="IndiaAI Mission allocates 18,000 new GPUs for domestic foundation models",
        source="IndiaAI Updates",
        category=BUCKET_INDIA_AI,
        tier=1,
        url="https://indiaai.gov.in/gpu-expansion",
    )
    listicle_noise = _item(
        title="30 Startups To Watch In November 2026",
        source="Inc42",
        category=BUCKET_INDIA_AI,
        tier=2,
        url="https://inc42.com/30-startups",
    )
    recycled_recap = _item(
        title="Weekend commentary on model weights",
        source="TechCrunch AI",
        category=BUCKET_GLOBAL_LABS,
        tier=2,
        url="https://techcrunch.com/recap",
        full_content="This column offers a delayed recap from two weeks ago reviewing earlier model launches.",
    )
    yt_coding = _item(
        title="Build an MCP Agent CLI step by step (Andrej Karpathy)",
        source="YouTube (Andrej Karpathy)",
        category=BUCKET_RESEARCH_PAPERS,
        tier=1,
        url="https://www.youtube.com/watch?v=demo123",
        full_content="Hands-on live coding walkthrough building an MCP agent workflow in Python.",
        metadata={"collector": "youtube"},
    )
    empty_snippet = _item(
        title="Sovereign AI paper on sparse kernels",
        source="Hugging Face Daily Papers",
        category=BUCKET_RESEARCH_PAPERS,
        tier=2,
        url="https://huggingface.co/papers/2612.00011",
        full_content="",
    )
    # Gate 4 semantic duplicate overlapping 0.35..0.79 with tier1_lab ("Anthropic launches Claude 4.7 frontier reasoning model")
    semantic_dup = _item(
        title="Anthropic launches Claude 4.7 reasoning model globally",
        source="Techmeme",
        category=BUCKET_GLOBAL_LABS,
        tier=2,
        url="https://www.techmeme.com/claude-dup",
    )

    assert is_gate1_auto_bypass(tier1_lab) is True
    assert is_gate1_auto_bypass(tier1_india) is True
    assert is_gate1_auto_bypass(listicle_noise) is False

    async def _run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = GeminiDecisionClient(
                api_key="dummy-test-key",
                http_client=http_client,
                pacing_seconds=0.0,
            )
            return await run_decision_gates(
                [
                    tier1_lab,
                    tier1_india,
                    listicle_noise,
                    recycled_recap,
                    yt_coding,
                    empty_snippet,
                    semantic_dup,
                ],
                history_entries=[],
                client=client,
                batch_size=3,
            )

    admitted, telemetry = asyncio.run(_run())

    assert telemetry.mode == "live"
    assert telemetry.fallback_active is False
    assert telemetry.gate1_bypassed_tier1 == 2
    assert telemetry.gate1_dropped == 1
    assert telemetry.gate2_dropped == 1
    assert telemetry.gate3_rerouted >= 1
    assert telemetry.gate4_checked == 1
    assert telemetry.gate4_dropped == 1
    assert telemetry.gate4_merged == 1

    titles = {it.title for it in admitted}
    assert tier1_lab.title in titles
    assert tier1_india.title in titles
    assert yt_coding.title in titles
    assert empty_snippet.title in titles
    assert listicle_noise.title not in titles
    assert recycled_recap.title not in titles
    assert semantic_dup.title not in titles
    assert yt_coding.category == BUCKET_TOOLS_WORKFLOWS
    # Verify Gate 4 merged secondary Techmeme outlet onto tier1_lab instead of discarding context
    assert len(tier1_lab.corroborating_sources) == 1
    assert tier1_lab.corroborating_sources[0]["source"] == "Techmeme"
    assert tier1_lab.verification_label == LABEL_OFFICIAL_PRIMARY
    assert all(2 <= len(req["questions"]) <= 250 for req in captured_requests)


def test_negative_boundary_api_failures_trigger_clean_fallback_and_banner(tmp_path: Path) -> None:
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    items = [
        _item(title="OpenAI releases Agent Kit SDK", source="OpenAI News", tier=1),
        _item(title="30 Startups To Watch In December", source="Inc42", category=BUCKET_INDIA_AI, tier=2),
    ]

    # Case 1: Missing GEMINI_API_KEY
    admitted_missing, tel_missing = asyncio.run(
        run_decision_gates(items, history_entries=[], env={})
    )
    assert tel_missing.mode == "deterministic_fallback"
    assert tel_missing.fallback_active is True
    assert len(admitted_missing) == 1  # Listicle still dropped deterministically

    # Case 2: HTTP 429 rate limit
    def handler_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Quota exceeded"}})

    # Case 3: Timeout exception
    def handler_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Simulated API timeout", request=request)

    # Case 4: Malformed JSON response
    def handler_malformed(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{invalid json!!!")

    for handler_fn in (handler_429, handler_timeout, handler_malformed):
        async def _run_case(fn=handler_fn):
            transport = httpx.MockTransport(fn)
            async with httpx.AsyncClient(transport=transport) as http_client:
                client = GeminiDecisionClient(
                    api_key="dummy-key",
                    http_client=http_client,
                    max_retries=0,
                )
                return await run_decision_gates(items, history_entries=[], client=client)

        res_items, tel = asyncio.run(_run_case())
        assert tel.fallback_active is True
        assert tel.mode == "deterministic_fallback"
        assert len(res_items) == 1

    # Verify fallback notice renders cleanly inside light-mode HTML email (< 62 KB)
    bundles = format_dual_streams(
        admitted_missing,
        slot="evening",
        output_dir=tmp_path,
        now=now,
        notices=tel_missing.notices,
    )
    html_doc = bundles[STREAM_NEWS_RESEARCH].html_content
    assert bundles[STREAM_NEWS_RESEARCH].html_bytes < 62 * 1024
    assert "deterministic" in html_doc.lower()
    assert "prefers-color-scheme: dark" not in html_doc.lower()
    assert "linear-gradient" not in html_doc.lower()


def test_format_item_context_includes_required_metadata() -> None:
    sample = _item(title="Test Title", source="Hugging Face Blog", full_content="Detailed excerpt text.")
    ctx = format_item_context(sample)
    assert "Title: Test Title" in ctx
    assert "Source: Hugging Face Blog" in ctx
    assert "Published:" in ctx
    assert "Excerpt: Detailed excerpt text." in ctx


def test_250_batch_fits_4_gates_within_4_calls() -> None:
    call_sizes: List[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        q_ids = list(body["questions"].keys())
        call_sizes.append(len(q_ids))
        answers: Dict[str, Any] = {}
        for qid, q_spec in body["questions"].items():
            if q_spec["type"] == "choice":
                answers[qid] = {"confidence": 0.95, "choice": BUCKET_GLOBAL_LABS, "type": "choice"}
            else:
                answers[qid] = {"confidence": 0.90, "noul": 0.90, "type": "noul"}
        return httpx.Response(200, json={"model": DECISIONS_MODEL, "answers": answers})

    candidates = [
        _item(
            title=f"Org{i} publishes Engine{i} Compiler{i} Runtime{i} Spec{i}",
            source="TechCrunch AI",
            category=BUCKET_GLOBAL_LABS,
            tier=2,
            url=f"https://techcrunch.com/item-{i}",
        )
        for i in range(95)
    ]

    async def _run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = GeminiDecisionClient(
                api_key="dummy-key",
                http_client=http_client,
                pacing_seconds=0.0,
            )
            return await run_decision_gates(candidates, history_entries=[], client=client)

    admitted, telemetry = asyncio.run(_run())
    assert telemetry.mode == "live"
    assert telemetry.fallback_active is False
    assert telemetry.api_calls <= 4
    assert len(admitted) == 95
    assert all(2 <= sz <= 250 for sz in call_sizes)


def test_http_429_retry_after_succeeds_before_fallback() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": {"message": "Rate limited"}})
        body = json.loads(request.content.decode("utf-8"))
        answers = {qid: {"confidence": 0.94, "noul": 0.94, "type": "noul"} for qid in body["questions"]}
        return httpx.Response(200, json={"model": DECISIONS_MODEL, "answers": answers})

    async def _run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = GeminiDecisionClient(
                api_key="dummy-key",
                http_client=http_client,
                max_retries=2,
                pacing_seconds=0.0,
                retry_delays_429=(0.0, 0.0),
            )
            return await client.evaluate_batch(
                "Title: Test item",
                [
                    {"id": "q0", "type": "noul", "instructions": "Admit?"},
                    {"id": "q1", "type": "noul", "instructions": "Fresh?"},
                ],
            )

    res = asyncio.run(_run())
    assert attempts == 2
    assert res["q0"]["noul"] == 0.94


def test_gate4_history_drop_and_editorial_truth_labels(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        answers: Dict[str, Any] = {}
        for qid, q_spec in body["questions"].items():
            if q_spec["type"] == "choice":
                if qid == "__calibration_probe__":
                    answers[qid] = {"confidence": 0.90, "choice": BUCKET_GLOBAL_LABS, "type": "choice"}
                    continue
                block = body["input"].split(f"[ITEM {qid}]", 1)[1].split("[ITEM ", 1)[0]
                if "ArXiv Paper" in block:
                    answers[qid] = {"confidence": 0.95, "choice": BUCKET_RESEARCH_PAPERS, "type": "choice"}
                else:
                    answers[qid] = {"confidence": 0.95, "choice": BUCKET_GLOBAL_LABS, "type": "choice"}
            else:
                answers[qid] = {"confidence": 0.92, "noul": 0.92, "type": "noul"}
        return httpx.Response(200, json={"model": DECISIONS_MODEL, "answers": answers})

    # Already-seen history item (Jaccard 0.35..0.79 match -> Gate 4 drops without re-emitting)
    history = [
        {"title": "Google releases Gemini Pro benchmark update yesterday", "source": "Google AI Blog"}
    ]
    hist_repeat = _item(
        title="Google releases Gemini Pro benchmark update globally",
        source="TechCrunch AI",
        category=BUCKET_GLOBAL_LABS,
        tier=2,
        url="https://techcrunch.com/gemini-repeat",
    )
    official_item = _item(
        title="OpenAI launches frontier coding harness",
        source="OpenAI News",
        category=BUCKET_GLOBAL_LABS,
        tier=1,
        url="https://openai.com/index/harness",
    )
    corroborated_item = _item(
        title="Independent cloud lab announces sovereign GPU fabric",
        source="TechCrunch AI",
        category=BUCKET_GLOBAL_LABS,
        tier=2,
        url="https://techcrunch.com/gpu-fabric",
    )
    corroborating_copy = _item(
        title="Independent cloud lab announces sovereign GPU fabric infrastructure",
        source="The Verge AI",
        category=BUCKET_GLOBAL_LABS,
        tier=2,
        url="https://www.theverge.com/gpu-fabric",
        full_content="The Verge adds pricing breakdown and hardware timeline details.",
    )
    paper_item = _item(
        title="ArXiv Paper on Sparse Attention",
        source="arXiv cs.LG",
        category=BUCKET_RESEARCH_PAPERS,
        tier=2,
        url="https://arxiv.org/abs/2612.00100",
    )
    scoop_item = _item(
        title="Startups adopt inference caching across regional hubs",
        source="Entrackr",
        category=BUCKET_INDIA_AI,
        tier=2,
        url="https://entrackr.com/caching-adoption",
    )
    rumor_item = _item(
        title="Startup reportedly testing leaked hardware chip per unnamed sources",
        source="Wired AI",
        category=BUCKET_GLOBAL_LABS,
        tier=2,
        url="https://wired.com/leaked-chip",
    )

    async def _run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = GeminiDecisionClient(
                api_key="dummy-key",
                http_client=http_client,
                pacing_seconds=0.0,
            )
            return await run_decision_gates(
                [hist_repeat, official_item, corroborated_item, corroborating_copy, paper_item, scoop_item, rumor_item],
                history_entries=history,
                client=client,
            )

    admitted, tel = asyncio.run(_run())
    assert tel.gate4_history_dropped == 1
    assert tel.gate4_merged == 1
    assert hist_repeat not in admitted
    assert assign_verification_label(official_item) == LABEL_OFFICIAL_PRIMARY
    assert corroborated_item.verification_label == LABEL_CORROBORATED
    assert paper_item.verification_label == LABEL_RESEARCH_PREPRINT
    assert scoop_item.verification_label == LABEL_EARLY_REPORT
    assert rumor_item.verification_label == LABEL_RUMOR_SPECULATION

    # Verify Cluster-Merge HTML / MD / JSON rendering and ZERO "UNCONFIRMED" text
    bundles = format_dual_streams(admitted, slot="evening", output_dir=tmp_path)
    news_b = bundles[STREAM_NEWS_RESEARCH]
    assert "Sources: TechCrunch AI + The Verge AI" in news_b.html_content
    assert "#### Additional Context From Other Sources" in news_b.markdown_content
    assert "UNCONFIRMED" not in news_b.html_content.upper()
    assert "UNCONFIRMED" not in news_b.markdown_content.upper()
    assert "UNCONFIRMED" not in news_b.json_content.upper()


def test_live_pacing_and_429_backoff_cross_minute_window(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_PACING_SECONDS == 15.0
    assert DEFAULT_429_DELAYS == (20.0, 45.0, 65.0)

    recorded_sleeps: List[float] = []

    async def fake_sleep(secs: float) -> None:
        recorded_sleeps.append(secs)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            return httpx.Response(429, json={"error": {"message": "Quota"}})
        body = json.loads(request.content.decode("utf-8"))
        answers = {qid: {"confidence": 0.91, "noul": 0.91, "type": "noul"} for qid in body["questions"]}
        return httpx.Response(200, json={"model": DECISIONS_MODEL, "answers": answers})

    async def _run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = GeminiDecisionClient(
                api_key="dummy-key",
                http_client=http_client,
                max_retries=3,
                pacing_seconds=DEFAULT_PACING_SECONDS,
                retry_delays_429=DEFAULT_429_DELAYS,
            )
            return await client.evaluate_batch(
                "Title: Test item",
                [
                    {"id": "q0", "type": "noul", "instructions": "Admit?"},
                    {"id": "q1", "type": "noul", "instructions": "Fresh?"},
                ],
            )

    res = asyncio.run(_run())
    assert attempts == 4
    assert res["q0"]["noul"] == 0.91
    assert recorded_sleeps == [20.0, 45.0, 65.0]
