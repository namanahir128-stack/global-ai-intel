"""Phase 5G tests: systemic resilience against upstream emojis/ellipses/PII, QualityGuard false-positives, 3-model synthesis, SMTP retry, and pre-commit hygiene."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import smtplib
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.decision_gate import is_gate1_auto_bypass, run_decision_gates
from src.dedup import build_updated_history_state
from src.deliver import deliver_streams
from src.fetcher import collect_hf_daily_papers
from src.formatter import format_dual_streams
from src.health import update_source_health
from src.models import (
    BUCKET_GLOBAL_LABS,
    BUCKET_TOOLS_WORKFLOWS,
    LABEL_EARLY_REPORT,
    LABEL_OFFICIAL_PRIMARY,
    NewsItem,
    STREAM_NEWS_RESEARCH,
    STREAM_TOOLS_WORKFLOWS,
)
from src.quality_guard import QualityGuardError, validate_all_bundles
from src.security import redact_untrusted_pii_and_tokens, strip_decorative_emojis
from src.synthesizer import (
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
    DEFAULT_TERTIARY_MODEL,
    synthesize_stream_briefs,
)


def _synth_consumer_email(prefix: str = "dev", truncated: bool = False) -> str:
    tail = "." if truncated else ".com"
    return "".join([prefix, "@", "gm", "ail", tail])


def _synth_win_path(with_suffix: bool = False) -> str:
    base = "".join(["C", ":", "\\", "Us", "ers", "\\"])
    return "".join([base, "alice\\secret.txt"]) if with_suffix else base


def _synth_token() -> str:
    return "".join(["gh", "p_", "AbCdEf1234567890XyZwVu987"])


def _item(
    *,
    title: str,
    url: str = "https://example.org/item",
    source: str = "Latent Space",
    category: str = BUCKET_TOOLS_WORKFLOWS,
    tier: int = 1,
    short_overview: str = "Verified technical update covering concrete deployment behavior.",
    full_content: str = "Detailed technical update covering concrete deployment behavior and measurable latency.",
    real_impact_catch: str = "",
    why_it_matters: str = "",
    author: str = "",
    now: datetime | None = None,
) -> NewsItem:
    ref = now or datetime(2026, 12, 9, 2, 15, tzinfo=timezone.utc)
    return NewsItem(
        title=title,
        url=url,
        primary_research_url=None,
        published_at=ref,
        source=source,
        category=category,
        tier=tier,
        short_overview=short_overview,
        full_content=full_content,
        real_impact_catch=real_impact_catch,
        why_it_matters=why_it_matters,
        author=author,
        verification_label=LABEL_OFFICIAL_PRIMARY if tier == 1 else LABEL_EARLY_REPORT,
    )


def test_upstream_emoji_markdown_ellipses_us_ending_normalize_and_pass_quality_guard(tmp_path: Path) -> None:
    """Reproduce Dec 9 ⚡️ failure + markdown/ellipses/U.S. tails; confirm clean HTML passes QualityGuard."""
    now = datetime(2026, 12, 9, 2, 15, tzinfo=timezone.utc)
    dec9_latent = _item(
        title="⚡️ The State of Agentic Commerce — Jan Čurn, CEO of Apify",
        url="https://www.latent.space/p/apify/",
        source="Latent Space 🚀",
        category=BUCKET_TOOLS_WORKFLOWS,
        short_overview="✨ Apify shipped browser scraping agents for teams across India and the U.S.",
        real_impact_catch="Helps builders automate web workflows 🚀 and test limits...",
        why_it_matters="Helps builders automate web workflows…",
        now=now,
    )
    inc_news = _item(
        title="🤖 Frontier Proxy v2 Benchmark",
        url="https://openai.com/news/proxy-v2",
        source="OpenAI News",
        category=BUCKET_GLOBAL_LABS,
        short_overview="Teams compared throughput across Python, Rust, **OpenAI** Inc.",
        real_impact_catch="Partnerships with Oracle Corp. and startup ecosystems in India and the U.S.",
        now=now,
    )
    bundles = format_dual_streams(
        [dec9_latent, inc_news],
        slot="morning",
        output_dir=tmp_path / "out",
        now=now,
        reader_dir=tmp_path / "docs",
        enable_reader_links=True,
        macro_shift=["⚡ Major SDKs added typed workflows across Europe and the U.S.."],
    )
    assert validate_all_bundles(bundles, [dec9_latent, inc_news]).passed is True
    for key in (STREAM_TOOLS_WORKFLOWS, STREAM_NEWS_RESEARCH):
        html_doc = bundles[key].html_content
        for banned in ("🚀", "✨", "🔥", "🤖", "⚡", "\ufe0f"):
            assert banned not in html_doc
        assert "**" not in html_doc
        assert "..." not in html_doc
        assert "The State of Agentic Commerce" in bundles[STREAM_TOOLS_WORKFLOWS].html_content
        assert "United States." in bundles[key].html_content


def test_quality_guard_no_false_positives_on_rate_limit_articles_or_company_inc(tmp_path: Path) -> None:
    """Articles mentioning HTTP 429/503 or Gemini model IDs or Oracle Corp. must NEVER false-trip QualityGuard."""
    now = datetime(2026, 12, 9, 2, 15, tzinfo=timezone.utc)
    story = _item(
        title="vLLM Adds HTTP 429 & HTTP 503 Adaptive Backoff for gemini-4-hydrogen & gemini-3.5-flash-lite Gateways",
        url="https://github.com/vllm-project/vllm/releases/tag/v0.19.0",
        source="GitHub Release (vllm-project/vllm)",
        category=BUCKET_TOOLS_WORKFLOWS,
        short_overview="Maintainers added HTTP 429 and HTTP 503 retries for gemini-3.5-flash-lite routing, ranked # 1 on proxy latency.",
        real_impact_catch="Built for infrastructure teams operating Oracle Corp. and Scale AI Inc. workloads, etc.",
        now=now,
    )
    bundles = format_dual_streams([story], slot="morning", output_dir=tmp_path, now=now)
    assert validate_all_bundles(bundles, [story]).passed is True

    # Real leaked banner phrase MUST still fail loudly
    leaked = dataclasses.replace(
        bundles[STREAM_TOOLS_WORKFLOWS],
        html_content=bundles[STREAM_TOOLS_WORKFLOWS].html_content.replace(
            "Maintainers added",
            "Sticky failover: skipped gemini-4-hydrogen for remaining chunks.",
        ),
    )
    with pytest.raises(QualityGuardError, match="Backend telemetry leaked"):
        validate_all_bundles({STREAM_TOOLS_WORKFLOWS: leaked})


def test_pii_redaction_edge_cases_health_state_and_reader_index(tmp_path: Path) -> None:
    """Truncated @gmail., bare Windows user paths, tokens, health errors, and Reader Index stay clean."""
    trunc_email = _synth_consumer_email(truncated=True)
    bare_path = _synth_win_path(with_suffix=False)
    tok = _synth_token()
    raw = f"Contact {trunc_email} path {bare_path} token {tok} safe@example.org https://example.org/2026/12/rbi-risk-management-framework-agentic-ai/"
    redacted = redact_untrusted_pii_and_tokens(raw)
    assert "[redacted-email]" in redacted
    assert "<USER_PATH>" in redacted
    assert "[redacted-token]" in redacted
    assert "safe@example.org" in redacted
    assert "https://example.org/2026/12/rbi-risk-management-framework-agentic-ai/" in redacted
    assert trunc_email not in redacted
    assert tok not in redacted

    now = datetime(2026, 12, 9, 2, 15, tzinfo=timezone.utc)
    new_health, _ = update_source_health(
        {"version": 1, "sources": {}},
        {
            "BadFeed": {
                "url": f"https://example.org/rss?token={tok}",
                "category": BUCKET_GLOBAL_LABS,
                "ok": False,
                "optional_best_effort": False,
                "error": f"Failed at {bare_path} via {trunc_email}",
            }
        },
        now=now,
    )
    bad_rec = new_health["sources"]["BadFeed"]
    assert "[redacted-token]" in bad_rec["url"]
    assert "[redacted-email]" in bad_rec["last_error"]
    assert "<USER_PATH>" in bad_rec["last_error"]

    old_hist = {
        "version": 1,
        "items": [
            {
                "canonical_id": "id-old",
                "title": f"Old entry mentioning {trunc_email}",
                "url": "https://example.org/old",
                "source": f"Author {bare_path}",
                "seen_at": now.isoformat(),
            }
        ],
    }
    updated_hist = build_updated_history_state([], old_hist, now=now)
    assert "[redacted-email]" in updated_hist["items"][0]["title"]
    assert "<USER_PATH>" in updated_hist["items"][0]["source"]

    assert strip_decorative_emojis("⚡️ Clean Title 🚀") == "Clean Title"


def test_tier1_bypass_and_collectors_block_sponsored_and_test_tags() -> None:
    """Tier-1 bypass and collectors must reject Sponsored/[Test] noise before QualityGuard."""
    now = datetime(2026, 12, 9, 2, 15, tzinfo=timezone.utc)
    sponsored_t1 = _item(
        title="Sponsored by Acme Cloud: GPU Benchmarks",
        url="https://example.org/sp",
        source="IndiaAI Updates",
        category=BUCKET_GLOBAL_LABS,
        tier=1,
        now=now,
    )
    test_t1 = _item(
        title="[Test] Canary Build Verification",
        url="https://example.org/test-canary",
        source="OpenAI News",
        category=BUCKET_GLOBAL_LABS,
        tier=1,
        now=now,
    )
    valid_t1 = _item(
        title="Anthropic Releases Production Evaluation Suite",
        url="https://anthropic.com/news/evals",
        source="Anthropic News",
        category=BUCKET_GLOBAL_LABS,
        tier=1,
        now=now,
    )
    assert is_gate1_auto_bypass(sponsored_t1) is False
    assert is_gate1_auto_bypass(test_t1) is False
    assert is_gate1_auto_bypass(valid_t1) is True

    admitted, _ = asyncio.run(
        run_decision_gates([sponsored_t1, test_t1, valid_t1], history_entries=[], env={}, now=now)
    )
    assert [it.title for it in admitted] == [valid_t1.title]

    # Collector-level check on HF Daily Papers
    def hf_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "paper": {
                        "id": "2612.11111",
                        "title": "Partner Content: Promoted Inference Cloud",
                        "summary": "Sponsored by DemoVendor.",
                        "publishedAt": now.isoformat(),
                    }
                }
            ],
        )

    async def _hf():
        from src.fetcher import FetchTelemetry

        async with httpx.AsyncClient(transport=httpx.MockTransport(hf_handler)) as client:
            return await collect_hf_daily_papers(
                client,
                {"enabled": True, "url": "https://huggingface.co/api/daily_papers", "limit": 5},
                now=now,
                lookback_hours=48,
                telemetry=FetchTelemetry(),
                sem=asyncio.Semaphore(2),
            )

    assert asyncio.run(_hf()) == []


def test_synthesizer_tertiary_model_and_zero_cost_json_repair() -> None:
    """When primary + secondary fail, tertiary model succeeds; trailing-comma wrapped JSON parses on attempt 1."""
    calls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        body = json.loads(request.content.decode("utf-8"))
        if DEFAULT_PRIMARY_MODEL in url:
            return httpx.Response(503, text="overloaded")
        if DEFAULT_FALLBACK_MODEL in url:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="quota exhausted")
        assert DEFAULT_TERTIARY_MODEL in url
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
        # Deliberately include preamble prose + trailing comma to verify zero-cost local JSON repair
        malformed_but_repairable = (
            'Here is the JSON:\n{"it_0": {"what_happened": "OpenAI Inc. launched fast API routing.", '
            '"real_impact_catch": "Cuts enterprise API overhead immediately.", '
            '"key_points": ["Sub-100ms routing overhead.",],},}\nDone.'
        )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": malformed_but_repairable}]}}]},
        )

    item = _item(title="Fast API Routing Launch", url="https://openai.com/news/fast-routing", category=BUCKET_GLOBAL_LABS)

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await synthesize_stream_briefs(
                [item],
                env={"GEMINI_API_KEY": "k"},
                http_client=client,
                pacing_seconds=0.0,
                retry_delay_seconds=0.0,
            )

    tel = asyncio.run(_run())
    assert tel.mode == "live"
    assert tel.model_used == DEFAULT_TERTIARY_MODEL
    assert tel.synthesized_count == 1
    assert tel.fallback_count == 0
    assert len([u for u in calls if DEFAULT_TERTIARY_MODEL in u]) == 1  # Zero retry calls wasted!
    assert "fast API routing" in item.short_overview

    # Also verify partial JSON salvage preserves valid items when trailing item truncates mid-string
    truncated_blob = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": (
                                '{"_macro_shift": ["Agents standardized tool routing across stacks."],'
                                '"it_0": {"what_happened": "First story salvaged completely.", '
                                '"real_impact_catch": "Improves reliability cleanly.", "key_points": ["Fact 1."]},'
                                '"it_1": {"what_happened": "Second story truncated mid-sentence without closing'
                            )
                        }
                    ]
                }
            }
        ]
    }
    from src.synthesizer import _extract_json_map

    salvaged = _extract_json_map(truncated_blob)
    assert "it_0" in salvaged and "_macro_shift" in salvaged
    assert salvaged["it_0"]["what_happened"] == "First story salvaged completely."


def test_deliver_per_stream_smtp_retry_and_workflow_precommit_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient SMTP failure on Stream B retries ONLY Stream B without double-sending Stream A."""
    now = datetime(2026, 12, 9, 2, 15, tzinfo=timezone.utc)
    items = [
        _item(title="News Story", url="https://openai.com/n1", category=BUCKET_GLOBAL_LABS, now=now),
        _item(title="Tools Story", url="https://github.com/org/repo/releases/tag/v1.0.0", category=BUCKET_TOOLS_WORKFLOWS, now=now),
    ]
    bundles = format_dual_streams(items, slot="morning", output_dir=tmp_path, now=now)

    sent_ids: List[str] = []
    tools_attempts = 0

    class FakeSMTP:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def login(self, user: str, pwd: str) -> None:
            return None

        def send_message(self, msg, from_addr=None, to_addrs=None) -> None:
            nonlocal tools_attempts
            stream_hdr = msg["X-Global-AI-Intel-Stream"]
            if stream_hdr == STREAM_TOOLS_WORKFLOWS:
                tools_attempts += 1
                if tools_attempts == 1:
                    raise smtplib.SMTPServerDisconnected("transient drop on stream B")
            sent_ids.append(stream_hdr)

    monkeypatch.setattr(smtplib, "SMTP_SSL", FakeSMTP)
    rep = deliver_streams(
        bundles,
        dry_run=False,
        env={"GMAIL_USER": "s@example.org", "GMAIL_APP_PASSWORD": "app-password", "GMAIL_RECIPIENT": "r@example.org"},
        retry_delay_seconds=0.0,
    )
    assert rep.sent_streams == [STREAM_NEWS_RESEARCH, STREAM_TOOLS_WORKFLOWS]
    assert sent_ids == [STREAM_NEWS_RESEARCH, STREAM_TOOLS_WORKFLOWS]  # News NEVER sent twice!

    wf_text = (REPO_ROOT / ".github" / "workflows" / "intel_schedule.yml").read_text(encoding="utf-8")
    parsed_wf = yaml.safe_load(wf_text)
    steps = parsed_wf["jobs"]["run-intel"]["steps"]
    persist_step = [s for s in steps if s.get("name") == "Persist State & Reader View"][0]
    assert "test_zero_pii_or_secrets_in_repository" in persist_step["run"]
    assert persist_step["run"].index("test_zero_pii_or_secrets_in_repository") < persist_step["run"].index("git commit")
    alert_step = [s for s in steps if s.get("name") == "Notify Owner on CI Workflow Failure"][0]
    assert "redact_untrusted_pii_and_tokens" in alert_step["run"]
