"""Phase 5A tests covering Gemini 4 Hydrogen synthesizer, Google News decoder, UI & Reader View."""

from __future__ import annotations

import asyncio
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

from src.deliver import build_email_message
from src.fetcher import decode_google_news_urls
from src.formatter import clean_publisher_label, format_dual_streams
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
    LABEL_RUMOR_SPECULATION,
    NewsItem,
    STREAM_NEWS_RESEARCH,
    STREAM_TOOLS_WORKFLOWS,
)
from src.quality_guard import QualityGuardError, validate_all_bundles
from src.synthesizer import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PACING_SECONDS,
    DEFAULT_PRIMARY_MODEL,
    MIN_MAX_OUTPUT_TOKENS,
    _build_stream_prompt,
    clean_source_snippet,
    deterministic_synthesize_item,
    synthesize_stream_briefs,
)


def _sample_item(
    *,
    title: str = "Anthropic ships MCP SDK v2",
    url: str = "https://github.com/modelcontextprotocol/servers/releases/tag/v2.0.0",
    source: str = "GitHub Release (modelcontextprotocol/servers)",
    category: str = BUCKET_TOOLS_WORKFLOWS,
    label: str = LABEL_OFFICIAL_PRIMARY,
    body: str = "Release notes include streaming transport support and strict schema checks by @dev1 in https://github.com/modelcontextprotocol/servers/pull/99.",
    now: datetime | None = None,
) -> NewsItem:
    ref = now or datetime(2026, 12, 2, 13, 0, tzinfo=timezone.utc)
    return NewsItem(
        title=title,
        url=url,
        primary_research_url=None,
        published_at=ref,
        source=source,
        category=category,
        tier=1,
        short_overview=body,
        full_content=body,
        verification_label=label,
    )


def test_synthesizer_non_thinking_one_call_per_stream_and_missing_id_fallback() -> None:
    seen_requests: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append({"url": str(request.url), "body": body})
        text_prompt = body["contents"][0]["parts"][0]["text"]
        if "News & Research" in text_prompt:
            # Return clean JSON for it_0, omit it_1 intentionally to test missing-id recovery
            out = {
                "it_0": {
                    "what_happened": "OpenAI released a new model checkpoint with faster tool execution. Independent labs verified lower latency.",
                    "why_it_matters": "Developers building agent workflows can cut response wait times across multi-step calls.",
                    "key_points": [
                        "Lower latency reported across tool-calling runs.",
                        "Zero emojis 🚀 and **clean** ## text!",
                    ],
                }
            }
        else:
            out = {
                "it_0": {
                    "what_happened": "MCP Servers v2 added streaming schema validation for tool connectors.",
                    "why_it_matters": "Teams deploying agent connectors get safer input checking before execution.",
                    "key_points": [
                        "Streaming transport added for JSON-RPC tools.",
                        "Schema checking rejects malformed arguments early.",
                    ],
                }
            }
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(out)}]}}]},
        )

    items = [
        _sample_item(
            title="OpenAI tool latency release",
            url="https://openai.com/news/tools",
            source="OpenAI News",
            category=BUCKET_GLOBAL_LABS,
            body="Detailed latency benchmarks from OpenAI launch notes.",
        ),
        _sample_item(
            title="IndiaAI launches compute grant portal",
            url="https://inc42.com/indiaai-grant",
            source="Inc42",
            category=BUCKET_INDIA_AI,
            body="Startups can apply directly for subsidized H100 cluster allocation.",
        ),
        _sample_item(),
    ]

    async def _run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await synthesize_stream_briefs(
                items,
                env={"GEMINI_API_KEY": "test-key"},
                http_client=client,
                pacing_seconds=0.0,
                retry_delay_seconds=0.0,
            )

    tel = asyncio.run(_run())
    assert tel.mode == "live"
    assert tel.model_used == DEFAULT_PRIMARY_MODEL
    assert tel.api_calls == 2
    assert tel.synthesized_count == 2
    assert tel.fallback_count == 1
    assert len(seen_requests) == 2

    # Both calls must target gemini-4-hydrogen with thinkingBudget=0 disabled
    for req in seen_requests:
        assert DEFAULT_PRIMARY_MODEL in req["url"]
        assert req["body"]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
        assert req["body"]["generationConfig"]["responseMimeType"] == "application/json"

    # Markdown & emoji sanitized cleanly on parsed output; missing item recovered deterministically
    assert "🚀" not in items[0].key_points[1]
    assert "**" not in items[0].key_points[1]
    assert items[0].why_it_matters.startswith("Developers building agent workflows")
    assert "subsidized H100 cluster allocation." in items[1].short_overview
    assert items[1].why_it_matters != ""
    assert len(items[1].key_points) >= 2


def test_synthesizer_429_model_fallback_and_total_outage_deterministic() -> None:
    calls: List[str] = []

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        body = json.loads(request.content.decode("utf-8"))
        if DEFAULT_PRIMARY_MODEL in url:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="quota exhausted")
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "it_0": {
                                                "what_happened": "Fallback model produced clean plain-English summary without raw markdown.",
                                                "why_it_matters": "Pipelines stay reliable during temporary primary rate limits.",
                                                "key_points": ["Key fact A.", "Key fact B."],
                                            }
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    item = _sample_item(category=BUCKET_GLOBAL_LABS, source="OpenAI News", url="https://openai.com/x")

    async def _run_fb():
        transport = httpx.MockTransport(fallback_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await synthesize_stream_briefs(
                [item],
                env={"GEMINI_API_KEY": "test-key"},
                http_client=client,
                pacing_seconds=0.0,
                retry_delay_seconds=0.0,
            )

    tel_fb = asyncio.run(_run_fb())
    assert tel_fb.mode == "live"
    assert tel_fb.model_used == DEFAULT_FALLBACK_MODEL
    assert any(DEFAULT_PRIMARY_MODEL in u for u in calls)
    assert any(DEFAULT_FALLBACK_MODEL in u for u in calls)

    # Total API outage -> deterministic fallback cleanly removes '@dev1 in https://...' PR clutter
    noisy_item = _sample_item(
        body="## What's Changed\n* Fix CUDA graph warmup by @dev1 in https://github.com/vllm/vllm/pull/42\n* Full Changelog: https://github.com/vllm/vllm/compare/a...b"
    )
    tel_outage = asyncio.run(synthesize_stream_briefs([noisy_item], env={}))
    assert tel_outage.mode == "deterministic"
    assert "@dev1" not in noisy_item.short_overview
    assert not noisy_item.short_overview.endswith("...")
    assert noisy_item.why_it_matters != ""
    assert len(noisy_item.key_points) >= 1

    # Context snippet truncation strictly capped <= 900 chars
    clipped = clean_source_snippet("Sentence with real technical substance. " * 40, max_chars=900)
    assert len(clipped) <= 900
    assert deterministic_synthesize_item(noisy_item)[0] != ""


def test_google_news_decoder_resolves_safe_urls_and_blocks_ssrf() -> None:
    items = [
        _sample_item(
            title="Real NYT Story",
            url="https://news.google.com/rss/articles/CBMiTest1?oc=5",
            source="AI Leaders Radar (Google News) (The New York Times)",
            category=BUCKET_GLOBAL_LABS,
        ),
        _sample_item(
            title="SSRF Poisoned Decode",
            url="https://news.google.com/rss/articles/CBMiTest2?oc=5",
            source="IndiaAI Updates (Bad)",
            category=BUCKET_INDIA_AI,
        ),
        _sample_item(
            title="Already Direct URL",
            url="https://openai.com/news/direct",
            source="OpenAI News",
            category=BUCKET_GLOBAL_LABS,
        ),
    ]

    async def fake_decoder(urls, **kwargs):
        assert len(urls) == 2
        return [
            {"success": True, "decoded_url": "https://www.nytimes.com/2026/12/02/tech/ai.html"},
            {"success": True, "decoded_url": "http://127.0.0.1/internal-secret"},
        ]

    decoded_n = asyncio.run(decode_google_news_urls(items, decoder_fn=fake_decoder))
    assert decoded_n == 1
    assert items[0].url == "https://www.nytimes.com/2026/12/02/tech/ai.html"
    assert items[0].metadata["publisher_domain"] == "nytimes.com"
    # SSRF internal host rejected cleanly, preserving original URL
    assert items[1].url.startswith("https://news.google.com/")


def test_editorial_ui_cards_jump_chips_reader_view_pruning_and_budget(tmp_path: Path) -> None:
    now = datetime(2026, 12, 2, 13, 0, tzinfo=timezone.utc)
    reader_root = tmp_path / "docs"
    editions_dir = reader_root / "editions"
    editions_dir.mkdir(parents=True)
    # Create stale 20-day-old file that must auto-prune when prune_reader_days=14
    stale_file = editions_dir / "2026-11-10-morning-news.html"
    stale_file.write_text("<html>stale</html>", encoding="utf-8")

    # 50-item stream stress check with synthesis fields populated
    items: List[NewsItem] = []
    specs = [
        (BUCKET_GLOBAL_LABS, "Frontier Labs Radar (Google News) (Reuters)", LABEL_OFFICIAL_PRIMARY, "https://reuters.com/ai"),
        (BUCKET_INDIA_AI, "IndiaAI Updates (Business Standard)", LABEL_CORROBORATED, "https://business-standard.com/ai"),
        (BUCKET_SECURITY_POLICY, "AI Security & Policy Advisories (BigGo Finance)", LABEL_EARLY_REPORT, "https://biggo.com/sec"),
        (BUCKET_RESEARCH_PAPERS, "arXiv cs.LG", LABEL_RESEARCH_PREPRINT, "https://arxiv.org/abs/2612.01001"),
        (BUCKET_GLOBAL_LABS, "Techmeme", LABEL_RUMOR_SPECULATION, "https://techmeme.com/rumor"),
    ]
    for i in range(50):
        cat, src, lbl, base_u = specs[i % len(specs)]
        it = NewsItem(
            title=f"AI Editorial Update {i}: Architecture & Deployment Benchmark",
            url=f"{base_u}-{i}",
            primary_research_url="https://arxiv.org/abs/2612.01001" if cat == BUCKET_RESEARCH_PAPERS else None,
            published_at=now - timedelta(minutes=i),
            source=src,
            category=cat,
            tier=1 if lbl == LABEL_OFFICIAL_PRIMARY else 2,
            short_overview=f"Concise plain-English explanation number {i} covering real system performance changes cleanly.",
            full_content=f"Full body number {i} covering real system performance.",
            why_it_matters=f"Helps builders evaluate deployment latency and reliability for workload {i}.",
            key_points=[f"Key metric #{i} improved by 12%.", "Grounded strictly in release notes."],
            verification_label=lbl,
        )
        items.append(it)

    # Also test Tools stream with single item -> singular '1 Update' + Release Notes CTA
    tool_item = _sample_item(now=now)
    tool_item.short_overview = "MCP Servers v2 added streaming schema checks for connectors."
    tool_item.why_it_matters = "Builders get safer validation before executing external tools."
    tool_item.key_points = ["Streaming transport enabled.", "Schema validation active."]

    bundles = format_dual_streams(
        items + [tool_item],
        slot="evening",
        output_dir=tmp_path / "out",
        now=now,
        reader_dir=reader_root,
        enable_reader_links=True,
        prune_reader_days=14,
    )

    news_b = bundles[STREAM_NEWS_RESEARCH]
    tools_b = bundles[STREAM_TOOLS_WORKFLOWS]

    # Strict 62 KB ceiling + pre-delivery Quality Guard pass even on 50 synthesized cards
    assert news_b.html_bytes < 62 * 1024
    assert tools_b.html_bytes < 62 * 1024
    assert validate_all_bundles(bundles, items + [tool_item]).passed is True

    # Verify singular '1 Update' across subject, header, preheader & deliver.py MIME plaintext
    assert "— 1 Update [ID:" in tools_b.subject
    assert "(1 Update)" in tools_b.html_content
    mime_msg = build_email_message(tools_b, sender="s@x.org", recipients=["r@x.org"])
    plain_parts = [
        part.get_payload(decode=True).decode("utf-8", errors="ignore")
        for part in mime_msg.walk()
        if part.get_content_type() == "text/plain"
    ]
    assert any("Total update: 1" in txt for txt in plain_parts)

    # Editorial UI tokens, zero anti-slop CSS/emojis, jump chips, pills & clean publishers
    nh = news_b.html_content
    assert "#F3F2EE" in nh
    assert "#1E3A8A" in nh
    assert "#FAF9F6" in nh
    assert "Georgia" in nh
    assert 'href="#sec-security-policy"' in nh
    assert "BigGo Finance" in nh and "AI Security & Policy Advisories (BigGo Finance)" not in nh
    assert "Why it matters:" in nh
    for pill in ("OFFICIAL", "EARLY REPORT", "RESEARCH", "SPECULATION"):
        assert pill in nh
    assert "Full Brief &#8599;" in nh
    assert "Read Paper &#8599;" in nh

    th = tools_b.html_content
    assert "#0F766E" in th
    assert "#F3FAF8" in th
    assert "pydantic" not in th and "modelcontextprotocol/servers" in th
    assert "Release Notes &#8599;" in th

    # Verify Gmail CSS lock (no flex/grid/gap/var/gradients/box-shadow/dark-mode)
    for html_doc in (nh, th):
        low = html_doc.lower()
        assert "var(--" not in low
        assert "display:flex" not in low and "display: flex" not in low
        assert "display:grid" not in low and "linear-gradient" not in low
        assert "box-shadow" not in low and "prefers-color-scheme: dark" not in low

    # Verify Reader View files, Key Points, 14-day pruning & index.html
    assert not stale_file.exists()
    assert news_b.reader_path is not None and news_b.reader_path.exists()
    r_soup = BeautifulSoup(news_b.reader_path.read_text(encoding="utf-8"), "lxml")
    assert r_soup.find(id="item-1") is not None
    assert "Key Points" in r_soup.get_text()
    assert (reader_root / ".nojekyll").exists()
    idx_text = (reader_root / "index.html").read_text(encoding="utf-8")
    assert "News &amp; Research" in idx_text and "Tools &amp; Workflows" in idx_text

    # Verify enable_reader_links=False suppresses Full Brief URLs cleanly (zero 404 risk)
    bundles_no_pages = format_dual_streams(
        [tool_item],
        slot="morning",
        output_dir=tmp_path / "out2",
        now=now,
        reader_dir=tmp_path / "docs2",
        enable_reader_links=False,
    )
    assert "Full Brief" not in bundles_no_pages[STREAM_TOOLS_WORKFLOWS].html_content
    assert "Release Notes &#8599;" in bundles_no_pages[STREAM_TOOLS_WORKFLOWS].html_content


def test_synthesizer_sticky_per_run_failover_and_15_item_batching(monkeypatch: pytest.MonkeyPatch) -> None:
    """503 on batch 1 triggers <=5s retry then sticky failover across remaining <=15-item chunks."""
    assert DEFAULT_BATCH_SIZE == 15
    assert DEFAULT_PACING_SECONDS == 4.0
    assert MIN_MAX_OUTPUT_TOKENS >= 8192

    sleeps: List[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("src.synthesizer.asyncio.sleep", fake_sleep)

    news_items = [
        _sample_item(
            title=f"Global Lab Story {i}",
            url=f"https://openai.com/news/story-{i}",
            source="OpenAI News",
            category=BUCKET_GLOBAL_LABS,
            body=f"Measured latency dropped 22% on benchmark {i}.",
        )
        for i in range(54)
    ]
    tools_items = [
        _sample_item(
            title=f"Tool Release v1.{i}.0",
            url=f"https://github.com/org/repo-{i}/releases/tag/v1.{i}.0",
            source=f"GitHub Release (org/repo-{i})",
            category=BUCKET_TOOLS_WORKFLOWS,
            body=f"Added schema validation option {i}.",
        )
        for i in range(25)
    ]
    all_items = news_items + tools_items

    def _ok_payload_for_prompt(prompt_text: str) -> Dict[str, Dict[str, Any]]:
        ids = []
        for line in prompt_text.splitlines():
            if line.startswith("[ID: it_"):
                ids.append(line.split("[ID: ", 1)[1].split("]", 1)[0])
        return {
            item_id: {
                "what_happened": f"Plain-English summary for {item_id}.",
                "why_it_matters": f"Clear practical takeaway for {item_id}.",
                "key_points": ["Measured 22% improvement.", "No raw jargon exposed."],
            }
            for item_id in ids
        }

    # Case A: healthy primary -> 6 chunks of <=15 items (15+15+15+9 News, 15+10 Tools)
    healthy_urls: List[str] = []

    def healthy_handler(request: httpx.Request) -> httpx.Response:
        healthy_urls.append(str(request.url))
        body = json.loads(request.content.decode("utf-8"))
        assert body["generationConfig"]["maxOutputTokens"] >= 8192
        prompt_text = body["contents"][0]["parts"][0]["text"]
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(_ok_payload_for_prompt(prompt_text))}]}}]},
        )

    async def _run_healthy():
        async with httpx.AsyncClient(transport=httpx.MockTransport(healthy_handler)) as client:
            return await synthesize_stream_briefs(all_items, env={"GEMINI_API_KEY": "k"}, http_client=client)

    tel_ok = asyncio.run(_run_healthy())
    assert tel_ok.mode == "live"
    assert tel_ok.model_used == DEFAULT_PRIMARY_MODEL
    assert tel_ok.api_calls == 6
    assert tel_ok.synthesized_count == 79
    assert tel_ok.fallback_count == 0
    assert len(healthy_urls) == 6
    assert sleeps == [4.0, 4.0, 4.0, 4.0, 4.0]

    # Case B: primary returns 503 on batch 1 -> <=5s backoff, sticky failover skips primary on chunks 2..6
    sleeps.clear()
    failover_calls: List[str] = []

    def sticky_503_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        failover_calls.append(url)
        body = json.loads(request.content.decode("utf-8"))
        assert body["generationConfig"]["maxOutputTokens"] >= 8192
        if DEFAULT_PRIMARY_MODEL in url:
            return httpx.Response(503, text="high demand")
        prompt_text = body["contents"][0]["parts"][0]["text"]
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(_ok_payload_for_prompt(prompt_text))}]}}]},
        )

    async def _run_sticky():
        async with httpx.AsyncClient(transport=httpx.MockTransport(sticky_503_handler)) as client:
            return await synthesize_stream_briefs(
                all_items,
                env={"GEMINI_API_KEY": "k"},
                http_client=client,
                retry_delay_seconds=12.0,  # verify primary short backoff clamps <= 5s
            )

    tel_sticky = asyncio.run(_run_sticky())
    assert tel_sticky.mode == "live"
    assert tel_sticky.model_used == DEFAULT_FALLBACK_MODEL
    assert tel_sticky.synthesized_count == 79
    assert tel_sticky.fallback_count == 0
    primary_hits = [u for u in failover_calls if DEFAULT_PRIMARY_MODEL in u]
    fallback_hits = [u for u in failover_calls if DEFAULT_FALLBACK_MODEL in u]
    # Primary hit ONLY for chunk 1 (1 initial + 1 short retry), NEVER re-hit on chunks 2..6
    assert len(primary_hits) == 2
    assert len(fallback_hits) == 6
    assert tel_sticky.api_calls == 8
    # Verify short primary backoff <= 5.0s plus 4.0s inter-batch pacing
    assert sleeps[0] <= 5.0
    assert sleeps[1:] == [4.0, 4.0, 4.0, 4.0, 4.0]
    assert tel_sticky.notices == []
    assert any("Sticky failover" in n for n in tel_sticky.internal_notices)


def test_synthesizer_prompt_jargon_translation_tone_and_zero_bias() -> None:
    sample = [
        _sample_item(
            title="Keyrings watermarking paper",
            url="https://mistral.ai/news/keyrings",
            source="Mistral AI News",
            category=BUCKET_GLOBAL_LABS,
            body="Uses Gumbel-max sampling, Gaussian-copula mixing, and PRF keys.",
        ),
        _sample_item(
            title="pydantic-ai v2.78.0",
            body="Updates for_run workspace attachment and BubblewrappedWorkspace error handling.",
        ),
    ]
    prompt = _build_stream_prompt(STREAM_NEWS_RESEARCH, sample)
    low = prompt.lower()
    # Jargon translation & plain English enforcement
    assert "plain everyday english" in low
    assert "translate" in low and "jargon" in low
    assert "gumbel-max" in low and "for_run" in low and "bubblewrappedworkspace" in low
    # Conversational but crisp cadence, zero slop/hype/bias
    assert "slightly conversational" in low
    assert "company x announced today" in low
    assert "huge" in low and "revolutionary" in low and "game-changer" in low
    assert "strictly neutral" in low
    assert "mistral says" in low and "researchers report" in low and "release notes state" in low

    # Also verify wrapped/normalized JSON keys and empty-map 1-retry recovery
    wrapped_calls = 0
    same_chunk = [
        sample[0],
        _sample_item(
            title="pydantic-ai v2.78.0",
            source="OpenAI News",
            url="https://openai.com/news/workspace",
            category=BUCKET_GLOBAL_LABS,
            body="Updates for_run workspace attachment and BubblewrappedWorkspace error handling.",
        ),
    ]

    def wrapped_handler(request: httpx.Request) -> httpx.Response:
        nonlocal wrapped_calls
        wrapped_calls += 1
        if wrapped_calls == 1:
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})
        payload = {
            "Tools & Workflows": {
                "[ID: it_0]": {
                    "what_happened": "Mistral AI added a subtle watermark that keeps output quality intact.",
                    "why_it_matters": "Platforms can trace AI text without degrading answers.",
                    "key_points": ["Hidden watermark avoids quality loss."],
                },
                "1": {
                    "what_happened": "Pydantic-AI v2.78.0 fixed workspace loading before tasks run.",
                    "why_it_matters": "Builders get predictable runs without silent sandbox errors.",
                    "key_points": ["Workspace attaches reliably at startup."],
                },
            }
        }
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]})

    async def _run_wrapped():
        async with httpx.AsyncClient(transport=httpx.MockTransport(wrapped_handler)) as client:
            return await synthesize_stream_briefs(
                same_chunk,
                env={"GEMINI_API_KEY": "k"},
                http_client=client,
                pacing_seconds=0.0,
                retry_delay_seconds=0.0,
            )

    tel_wrap = asyncio.run(_run_wrapped())
    assert wrapped_calls == 2
    assert tel_wrap.synthesized_count == 2
    assert tel_wrap.fallback_count == 0
    assert "watermark" in same_chunk[0].short_overview
    assert "Pydantic-AI" in same_chunk[1].short_overview
