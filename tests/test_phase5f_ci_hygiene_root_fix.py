"""Phase 5F regression tests: untrusted PII/token redaction at ingestion, formatting, state, and QualityGuard + CI alert."""

from __future__ import annotations

import asyncio
import dataclasses
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dedup import build_history_entry
from src.fetcher import extract_github_readme
from src.formatter import format_dual_streams
from src.models import (
    BUCKET_TOOLS_WORKFLOWS,
    LABEL_OFFICIAL_PRIMARY,
    NewsItem,
    STREAM_TOOLS_WORKFLOWS,
)
from src.quality_guard import QualityGuardError, validate_all_bundles
from src.security import redact_untrusted_pii_and_tokens, sanitize_untrusted_text


def _synth_gmail(user: str) -> str:
    host = "".join(["gm", "ail", ".com"])
    return "".join([user, "@", host])


def _synth_win_path(sep: str, suffix: str) -> str:
    return sep.join(["C:", "Users", suffix])


def test_untrusted_pii_and_token_redaction_preserves_urls_and_test_domains() -> None:
    """Third-party consumer emails, Windows user paths, and key tokens must be redacted; safe URLs stay intact."""
    synthetic_gmail = _synth_gmail("maintainer.demo")
    synthetic_win_path = _synth_win_path("\\", "alice_dev\\project\\main.py")
    synthetic_sk = "".join(["s", "k", "-", "A1b2C3d4E5" * 3])
    raw = (
        f"Contact mailto:{synthetic_gmail} or visit https://omlx.ai/me for docs. "
        f"Debug path {synthetic_win_path} with sample key {synthetic_sk}. "
        "Normal test domain maintainer@example.com stays readable."
    )
    sanitized = sanitize_untrusted_text(raw)
    assert "".join(["@", "gm", "ail", "."]) not in sanitized.lower()
    assert "[redacted-email]" in sanitized
    assert "alice_dev" not in sanitized
    assert "<USER_PATH>" in sanitized
    assert "".join(["s", "k", "-"]) not in sanitized
    assert "[redacted-token]" in sanitized
    assert "https://omlx.ai/me" in sanitized
    assert "maintainer@example.com" in sanitized


def test_github_readme_extraction_redacts_contact_email_and_nav_bars() -> None:
    """Fetched GitHub READMEs must never carry maintainer email or middot menu clutter downstream."""
    synthetic_email = _synth_gmail("author.omlx")
    readme_md = (
        f"# oMLX\n"
        f"{synthetic_email} · https://omlx.ai/me\n"
        "Install · Quickstart · Features · Models · CLI Configuration · Benchmarks\n\n"
        "oMLX delivers continuous batching and tiered KV caching on Apple Silicon GPUs with 2.4x faster throughput.\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if "HEAD/README.md" in str(request.url):
            return httpx.Response(200, text=readme_md)
        return httpx.Response(404)

    async def _run() -> str:
        import src.security as sec_mod
        orig = sec_mod.is_safe_url

        async def _allow(_u: str):
            return (True, "ok")

        sec_mod.is_safe_url = _allow
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await extract_github_readme(client, "https://github.com/org/omlx")
        finally:
            sec_mod.is_safe_url = orig

    cleaned = asyncio.run(_run())
    assert "".join(["@", "gm", "ail", "."]) not in cleaned.lower()
    assert "CLI Configuration" not in cleaned
    assert "2.4x faster throughput" in cleaned


def test_formatter_and_history_redact_external_pii_and_quality_guard_blocks_raw_leaks(tmp_path: Path) -> None:
    """Formatter, docs/ Reader HTML, state history, and QualityGuard defend against external PII leaks."""
    now = datetime(2026, 12, 8, 4, 0, tzinfo=timezone.utc)
    leaked_mail = _synth_gmail("thirdparty")
    leaked_path = _synth_win_path("/", "contributor/work/app.py")
    item = NewsItem(
        title="Fast Local LLM Runtime Released",
        url="https://github.com/org/local-llm",
        primary_research_url="https://github.com/org/local-llm",
        published_at=now,
        source="GitHub Trending",
        category=BUCKET_TOOLS_WORKFLOWS,
        tier=2,
        short_overview=f"Fast runtime for local models. Support contact {leaked_mail}.",
        full_content=f"Runs local models cleanly. Stack trace referenced {leaked_path} and {leaked_mail}.",
        verification_label=LABEL_OFFICIAL_PRIMARY,
        real_impact_catch="Helps macOS developers run models locally with minimal setup.",
        key_points=["Supports Apple Silicon GPUs cleanly."],
    )

    gmail_marker = "".join(["@", "gm", "ail", "."])
    hist_entry = build_history_entry(item, seen_at=now)
    assert gmail_marker not in str(hist_entry).lower()

    bundles = format_dual_streams(
        [item],
        slot="morning",
        output_dir=tmp_path / "out",
        now=now,
        reader_dir=tmp_path / "docs",
    )
    tb = bundles[STREAM_TOOLS_WORKFLOWS]
    assert gmail_marker not in tb.html_content.lower()
    assert gmail_marker not in tb.markdown_content.lower()
    assert gmail_marker not in tb.json_content.lower()
    assert tb.reader_path is not None
    reader_html = tb.reader_path.read_text(encoding="utf-8")
    assert gmail_marker not in reader_html.lower()
    assert "contributor" not in reader_html
    assert validate_all_bundles(bundles, [item]).passed is True

    # Verify QualityGuard rejects unredacted email in Reader View HTML if ever injected directly
    tb.reader_path.write_text(
        reader_html.replace("[redacted-email]", leaked_mail),
        encoding="utf-8",
    )
    with pytest.raises(QualityGuardError, match="Reader View HTML"):
        validate_all_bundles({"tools_workflows": tb})

    # Verify QualityGuard rejects unredacted token in Gmail HTML
    poisoned_sk = "".join(["s", "k", "-", "Z9x8C7v6B5" * 3])
    bad_html = tb.html_content.replace("[redacted-email]", poisoned_sk)
    with pytest.raises(QualityGuardError, match="Gmail HTML"):
        validate_all_bundles(
            {"tools_workflows": dataclasses.replace(tb, html_content=bad_html, reader_path=None)}
        )


def test_workflow_owner_failure_alert_is_valid_yaml_and_never_uses_bcc() -> None:
    """Workflow YAML must send [ALERT] only on non-dry-run failures and strictly to GMAIL_RECIPIENT."""
    wf_text = (REPO_ROOT / ".github" / "workflows" / "intel_schedule.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(wf_text)
    steps = wf["jobs"]["run-intel"]["steps"]
    alert_steps = [s for s in steps if s.get("name") == "Notify Owner on CI Workflow Failure"]
    assert len(alert_steps) == 1
    alert = alert_steps[0]
    assert "failure()" in alert["if"]
    assert "dry_run" in alert["if"]
    assert "BCC_RECIPIENTS" not in str(alert)
    assert "GMAIL_RECIPIENT" in str(alert["env"])
    assert "[ALERT] Global AI Intel CI Workflow Failed" in alert["run"]
