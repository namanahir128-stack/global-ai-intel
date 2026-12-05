"""CLI entrypoint orchestrating collection, dedup, 4-gate routing, formatting, and delivery."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import yaml

# Allow direct invocation via `python src/main.py` as well as module execution
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.decision_gate import GateTelemetry, assign_verification_labels, curate_top_editions, run_decision_gates
from src.dedup import (
    build_updated_history_state,
    deduplicate_items,
    load_seen_history,
    prune_seen_history,
    save_seen_history,
)
from src.deliver import DeliveryError, deliver_streams
from src.fetcher import FetchTelemetry, fetch_all_sources
from src.formatter import StreamBundle, format_dual_streams
from src.health import (
    format_health_footer_line,
    load_source_health,
    save_source_health,
    update_source_health,
    write_github_step_summary,
)
from src.models import BUCKET_LABELS, NewsItem
from src.quality_guard import QualityGuardError, QualityReport, validate_all_bundles
from src.synthesizer import SynthesisTelemetry, synthesize_stream_briefs


def load_env_file(env_path: Path) -> None:
    """Load simple KEY=VALUE lines from local .env without overwriting existing env vars."""
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML pipeline configuration."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root structure in {config_path}")
    return data


def _resolve_timezone() -> timezone:
    """Resolve APP_TIMEZONE via zoneinfo, falling back safely to IST (+05:30)."""
    tz_name = os.environ.get("APP_TIMEZONE", "Asia/Kolkata").strip() or "Asia/Kolkata"
    if tz_name.upper() == "UTC":
        return timezone.utc
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(tz_name)  # type: ignore[return-value]
    except Exception:
        return timezone(timedelta(hours=5, minutes=30))


def default_slot_for_ist(now: datetime) -> str:
    """Return 'morning' before 14:00 local APP_TIMEZONE (default IST), otherwise 'evening'."""
    local_now = now.astimezone(_resolve_timezone())
    return "morning" if local_now.hour < 14 else "evening"


def _print_telemetry(
    *,
    slot: str,
    dry_run: bool,
    telemetry: FetchTelemetry,
    dedup_stats: Any,
    gate_telemetry: GateTelemetry,
    admitted: List[NewsItem],
    bundles: Dict[str, StreamBundle],
    failing_sources: List[Dict[str, Any]] | None = None,
    quality_report: QualityReport | None = None,
    synth_telemetry: SynthesisTelemetry | None = None,
    top_items: List[NewsItem] | None = None,
    archive_items: List[NewsItem] | None = None,
) -> None:
    """Print structured execution metrics and diagnostics."""
    print("=" * 72)
    print(f"GLOBAL AI INTEL — RUN TELEMETRY (slot={slot}, dry_run={dry_run})")
    print("=" * 72)
    print(
        f"Sources: {telemetry.sources_succeeded}/{telemetry.sources_attempted} succeeded, "
        f"{len(telemetry.sources_failed)} hard-failed, "
        f"{len(telemetry.sources_soft_warned)} soft-warned (optional/best-effort)"
    )
    if telemetry.sources_failed:
        print("Hard-Failed Sources:")
        for fail in telemetry.sources_failed:
            code_tag = f"HTTP {fail.status_code}" if fail.status_code else "Error"
            print(f"  - [{fail.category}] {fail.name} ({code_tag}): {fail.url} -> {fail.reason}")
    if telemetry.sources_soft_warned:
        print("Soft-Warned Optional Sources:")
        for warn in telemetry.sources_soft_warned:
            code_tag = f"HTTP {warn.status_code}" if warn.status_code else "Warn"
            print(f"  - [{warn.category}] {warn.name} ({code_tag}): {warn.reason}")

    print(
        f"Collector Funnel: raw={telemetry.raw_candidates}, "
        f"old_48h={telemetry.filtered_old}, "
        f"non_ai_filtered={telemetry.filtered_relevance}, "
        f"trivial_nightly_excluded={telemetry.filtered_trivial_patch}, "
        f"balanced_candidates={telemetry.admitted_count}, "
        f"google_news_decoded={telemetry.google_news_decoded}, "
        f"rss_backfilled={telemetry.rss_backfilled_count}, "
        f"github_readme_fetched={telemetry.github_readme_fetched_count}"
    )
    print(
        f"Deterministic Dedup (14d): after_dedup={dedup_stats.admitted_count}, "
        f"skipped_history={dedup_stats.skipped_history}, "
        f"skipped_cluster={dedup_stats.skipped_cluster}, "
        f"merged_corroborations={dedup_stats.merged_corroborations}, "
        f"pruned_old_state={dedup_stats.history_pruned}"
    )
    print(
        f"Decision Engine ({gate_telemetry.mode}, fallback_active={gate_telemetry.fallback_active}): "
        f"api_calls={gate_telemetry.api_calls}, "
        f"in={gate_telemetry.input_count}, "
        f"gate1_tier1_bypass={gate_telemetry.gate1_bypassed_tier1}, "
        f"gate1_drop={gate_telemetry.gate1_dropped}, "
        f"gate2_drop={gate_telemetry.gate2_dropped}, "
        f"gate3_rerouted={gate_telemetry.gate3_rerouted}, "
        f"gate4_checked={gate_telemetry.gate4_checked}, "
        f"gate4_drop={gate_telemetry.gate4_dropped} "
        f"(merged={gate_telemetry.gate4_merged}, history={gate_telemetry.gate4_history_dropped}), "
        f"out={gate_telemetry.output_count}"
    )
    if gate_telemetry.fallback_active:
        print(f"Decision Fallback Notice: {gate_telemetry.fallback_reason}")
    if synth_telemetry is not None:
        print(
            f"Synthesis Engine ({synth_telemetry.mode}): "
            f"model_used={synth_telemetry.model_used}, "
            f"api_calls={synth_telemetry.api_calls}, "
            f"synthesized_count={synth_telemetry.synthesized_count}, "
            f"fallback_count={synth_telemetry.fallback_count}, "
            f"elapsed_s={synth_telemetry.elapsed_s}"
        )
        for internal_note in synth_telemetry.internal_notices:
            print(f"  [Internal Synthesis Telemetry] {internal_note}")

    print("Bucket Breakdown (Post-Gate Final Admitted):")
    bucket_counts: Dict[str, int] = {}
    for item in admitted:
        bucket_counts[item.category] = bucket_counts.get(item.category, 0) + 1
    for bucket, label in BUCKET_LABELS.items():
        print(f"  - {bucket} ({label}): {bucket_counts.get(bucket, 0)}")

    print("Editorial Truth Labels (Deterministic):")
    label_counts: Dict[str, int] = {}
    for item in admitted:
        lbl = item.verification_label or "(unset)"
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
    for lbl, cnt in sorted(label_counts.items()):
        print(f"  - {lbl}: {cnt}")

    if top_items is not None:
        top_news_n = sum(1 for x in top_items if x.category != "TOOLS_WORKFLOWS")
        top_papers_n = sum(1 for x in top_items if x.category == "RESEARCH_PAPERS")
        top_tools_n = sum(1 for x in top_items if x.category == "TOOLS_WORKFLOWS")
        rem_n = len(archive_items or [])
        print(
            f"Two-Layer Edition Split: top_news={top_news_n} (research_papers={top_papers_n}), "
            f"top_tools={top_tools_n}, full_archive_remaining={rem_n}, "
            f"total_preserved_in_drive={len(top_items) + rem_n}"
        )

    print("Output Streams:")
    for key, bundle in bundles.items():
        status_note = "EMPTY (skipped)" if bundle.item_count == 0 else "READY"
        disk_html = bundle.html_path.stat().st_size if bundle.html_path.exists() else bundle.html_bytes
        print(
            f"  - {key}: {bundle.item_count} items | {status_note} | "
            f"HTML={disk_html} bytes | MD={bundle.markdown_bytes} bytes | "
            f"Subject={bundle.subject}"
        )

    if failing_sources:
        print("Source Health Watch (>= 3 consecutive failures, non-optional):")
        for rec in failing_sources:
            print(
                f"  - {rec.get('name')}: {rec.get('consecutive_failures')} consecutive fails "
                f"({rec.get('last_error')})"
            )

    if quality_report is not None:
        status_str = "PASSED" if quality_report.passed else "FAILED"
        print(
            f"Quality Guard: {status_str} (checked={','.join(quality_report.streams_checked) or 'none'})"
        )


async def run_pipeline(args: argparse.Namespace) -> int:
    """Execute end-to-end Global AI Intel pipeline."""
    load_env_file(REPO_ROOT / ".env")
    now = datetime.now(timezone.utc)
    slot = args.slot or default_slot_for_ist(now)

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path

    state_path = Path(args.state)
    if not state_path.is_absolute():
        state_path = REPO_ROOT / state_path

    health_path = Path(args.health_state)
    if not health_path.is_absolute():
        health_path = REPO_ROOT / health_path

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir

    config = load_config(config_path)
    settings = config.get("settings") or {}
    retention_days = int(settings.get("retention_days", 14))
    github_token = os.environ.get("GITHUB_TOKEN", "").strip() or None

    candidates, telemetry = await fetch_all_sources(
        config,
        now=now,
        github_token=github_token,
        enrich_full_text=not args.skip_enrich,
    )

    health_state = load_source_health(health_path)
    updated_health, failing_sources = update_source_health(
        health_state,
        telemetry.source_statuses,
        now=now,
    )
    health_footer = format_health_footer_line(failing_sources)
    health_alerts = [health_footer] if health_footer else None

    history_state = load_seen_history(state_path)
    active_entries, _ = prune_seen_history(
        list(history_state.get("items") or []),
        now=now,
        retention_days=retention_days,
    )

    deduped, _, dedup_stats = deduplicate_items(
        candidates,
        history_state,
        now=now,
        retention_days=retention_days,
    )

    admitted, gate_telemetry = await run_decision_gates(
        deduped,
        active_entries,
        now=now,
        score_impact=True,
    )
    assign_verification_labels(admitted)
    top_items, archive_items = curate_top_editions(admitted)
    synth_telemetry = await synthesize_stream_briefs(top_items)
    synth_summary_str = (
        f"`{synth_telemetry.model_used}` (`mode={synth_telemetry.mode}`, "
        f"`synthesized={synth_telemetry.synthesized_count}`, "
        f"`fallback={synth_telemetry.fallback_count}`, `elapsed_s={synth_telemetry.elapsed_s}`)"
    )
    if synth_telemetry.internal_notices:
        synth_summary_str += f" — {'; '.join(synth_telemetry.internal_notices)}"

    updated_state = build_updated_history_state(
        admitted,
        history_state,
        now=now,
        retention_days=retention_days,
    )

    reader_target_dir = (output_dir / "reader") if args.dry_run else (REPO_ROOT / "docs")
    combined_notices = list(gate_telemetry.notices) + list(synth_telemetry.notices)

    bundles = format_dual_streams(
        top_items,
        slot=slot,
        output_dir=output_dir,
        now=now,
        notices=combined_notices,
        health_alerts=health_alerts,
        reader_dir=reader_target_dir,
        prune_reader_days=0 if args.dry_run else 14,
        archive_items=archive_items,
        macro_shift=synth_telemetry.macro_shift,
    )

    quality_report: QualityReport
    try:
        quality_report = validate_all_bundles(bundles, top_items)
    except QualityGuardError as exc:
        failed_report = QualityReport(passed=False, failures=exc.failures)
        _print_telemetry(
            slot=slot,
            dry_run=args.dry_run,
            telemetry=telemetry,
            dedup_stats=dedup_stats,
            gate_telemetry=gate_telemetry,
            admitted=admitted,
            bundles=bundles,
            failing_sources=failing_sources,
            quality_report=failed_report,
            synth_telemetry=synth_telemetry,
            top_items=top_items,
            archive_items=archive_items,
        )
        write_github_step_summary(
            slot=slot,
            dry_run=args.dry_run,
            mode=gate_telemetry.mode,
            fallback_active=gate_telemetry.fallback_active,
            api_calls=gate_telemetry.api_calls,
            admitted=admitted,
            bundles=bundles,
            quality_passed=False,
            failing_sources=failing_sources,
            synthesis_summary=synth_summary_str,
            google_news_decoded=telemetry.google_news_decoded,
        )
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    _print_telemetry(
        slot=slot,
        dry_run=args.dry_run,
        telemetry=telemetry,
        dedup_stats=dedup_stats,
        gate_telemetry=gate_telemetry,
        admitted=admitted,
        bundles=bundles,
        failing_sources=failing_sources,
        quality_report=quality_report,
        synth_telemetry=synth_telemetry,
        top_items=top_items,
        archive_items=archive_items,
    )

    try:
        report = deliver_streams(bundles, dry_run=args.dry_run)
    except DeliveryError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    write_github_step_summary(
        slot=slot,
        dry_run=args.dry_run,
        mode=gate_telemetry.mode,
        fallback_active=gate_telemetry.fallback_active,
        api_calls=gate_telemetry.api_calls,
        admitted=admitted,
        bundles=bundles,
        quality_passed=True,
        failing_sources=failing_sources,
        synthesis_summary=synth_summary_str,
        google_news_decoded=telemetry.google_news_decoded,
    )

    if args.dry_run:
        print(
            f"[DRY RUN] Bypassed SMTP send ({len(report.dry_run_streams)} non-empty streams). "
            f"State files preserved unchanged: {state_path}, {health_path}"
        )
    else:
        save_seen_history(state_path, updated_state)
        save_source_health(health_path, updated_health)
        print(
            f"Delivery complete: sent={report.sent_streams}, "
            f"skipped_empty={report.skipped_empty_streams}, "
            f"to={report.to_count}, bcc={report.bcc_count}. "
            f"Updated state saved to {state_path} & {health_path}"
        )

    return 0


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Global AI Intel dual-stream briefing pipeline.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate output files without sending emails or mutating state/seen_history.json.",
    )
    parser.add_argument(
        "--slot",
        choices=["morning", "evening"],
        default=None,
        help="Briefing slot ('morning' or 'evening'). Auto-detected in IST if omitted.",
    )
    parser.add_argument(
        "--config",
        default="config/sources.yaml",
        help="Path to YAML source configuration.",
    )
    parser.add_argument(
        "--state",
        default="state/seen_history.json",
        help="Path to rolling 14-day deduplication JSON state.",
    )
    parser.add_argument(
        "--health-state",
        default="state/source_health.json",
        help="Path to persistent per-source health tracking JSON state.",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory for generated HTML, Markdown, and JSON briefing artifacts.",
    )
    parser.add_argument(
        "--skip-enrich",
        action="store_true",
        help="Skip secondary PDF/README/article full-text enrichment fetch.",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    raise SystemExit(main())
