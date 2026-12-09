"""Persistent dead-feed health monitor and GitHub Actions Step Summary reporter."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from src.models import BUCKET_LABELS, NewsItem
from src.security import redact_untrusted_pii_and_tokens

logger = logging.getLogger(__name__)

FAILURE_ALERT_THRESHOLD = 3


def load_source_health(path: Path) -> Dict[str, Any]:
    """Load source health tracking JSON safely with corrupted-JSON auto-recovery."""
    default_state: Dict[str, Any] = {
        "version": 1,
        "last_updated": None,
        "sources": {},
    }
    if not path.exists():
        return default_state

    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return default_state
        data = json.loads(raw)
        if not isinstance(data, dict):
            logger.warning("Corrupted source_health JSON at %s (expected dict); resetting cleanly.", path)
            return default_state
        sources = data.get("sources")
        if not isinstance(sources, dict):
            logger.warning("Invalid 'sources' map in source_health at %s; resetting cleanly.", path)
            sources = {}
        return {
            "version": int(data.get("version", 1)),
            "last_updated": data.get("last_updated"),
            "sources": sources,
        }
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning("Corrupted or unreadable source_health at %s (%s); resetting cleanly.", path, exc)
        return default_state


def save_source_health(path: Path, state: Dict[str, Any]) -> None:
    """Atomically persist source_health state in UTF-8 via temp-file replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".source_health_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def update_source_health(
    state: Dict[str, Any],
    source_statuses: Mapping[str, Mapping[str, Any]],
    *,
    now: Optional[datetime] = None,
    failure_threshold: int = FAILURE_ALERT_THRESHOLD,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Update per-source failure counters and return non-optional sources failing >= threshold times."""
    ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    existing = dict(state.get("sources") or {})
    updated_sources: Dict[str, Dict[str, Any]] = {}

    for name, rec in existing.items():
        if isinstance(rec, dict):
            updated_sources[str(name)] = dict(rec)

    for src_name, status in source_statuses.items():
        prev = dict(updated_sources.get(src_name) or {})
        optional = bool(status.get("optional_best_effort", False))
        ok = bool(status.get("ok", False))
        err = str(status.get("error") or "")

        url_clean = redact_untrusted_pii_and_tokens(str(status.get("url") or prev.get("url") or ""))
        err_clean = redact_untrusted_pii_and_tokens(err)
        if ok:
            updated_sources[src_name] = {
                "name": src_name,
                "url": url_clean,
                "category": str(status.get("category") or prev.get("category") or ""),
                "optional_best_effort": optional,
                "consecutive_failures": 0,
                "last_error": "",
                "last_ok_at": ref_now,
                "last_failed_at": prev.get("last_failed_at"),
            }
        else:
            prev_fails = int(prev.get("consecutive_failures") or 0)
            updated_sources[src_name] = {
                "name": src_name,
                "url": url_clean,
                "category": str(status.get("category") or prev.get("category") or ""),
                "optional_best_effort": optional,
                "consecutive_failures": prev_fails + 1,
                "last_error": err_clean,
                "last_ok_at": prev.get("last_ok_at"),
                "last_failed_at": ref_now,
            }

    failing_non_optional = [
        rec
        for rec in updated_sources.values()
        if not bool(rec.get("optional_best_effort", False))
        and int(rec.get("consecutive_failures") or 0) >= failure_threshold
    ]
    failing_non_optional.sort(
        key=lambda r: (-int(r.get("consecutive_failures") or 0), str(r.get("name") or ""))
    )

    new_state = {
        "version": int(state.get("version", 1)),
        "last_updated": ref_now,
        "sources": updated_sources,
    }
    return new_state, failing_non_optional


def format_health_footer_line(failing_sources: List[Dict[str, Any]], max_items: int = 5) -> Optional[str]:
    """Format a compact, understated email footer watch line when >=3-fail non-optional sources exist."""
    if not failing_sources:
        return None
    parts = [
        f"{rec.get('name')} ({int(rec.get('consecutive_failures') or 0)}x)"
        for rec in failing_sources[:max_items]
    ]
    extra = f" +{len(failing_sources) - max_items} more" if len(failing_sources) > max_items else ""
    return f"Source Health Watch (>=3 consecutive fails): {', '.join(parts)}{extra}."


def write_github_step_summary(
    *,
    slot: str,
    dry_run: bool,
    mode: str,
    fallback_active: bool,
    api_calls: int,
    admitted: List[NewsItem],
    bundles: Mapping[str, Any],
    quality_passed: bool,
    failing_sources: List[Dict[str, Any]],
    summary_path: Optional[Path] = None,
    synthesis_summary: Optional[str] = None,
    google_news_decoded: Optional[int] = None,
) -> bool:
    """Append concise Markdown run telemetry table to $GITHUB_STEP_SUMMARY when configured."""
    target = summary_path
    if target is None:
        raw_env = (os.environ.get("GITHUB_STEP_SUMMARY") or "").strip()
        if not raw_env:
            return False
        target = Path(raw_env)

    bucket_counts: Dict[str, int] = {}
    for item in admitted:
        bucket_counts[item.category] = bucket_counts.get(item.category, 0) + 1

    lines: List[str] = [
        "### Global AI Intel — Pipeline Run Summary",
        "",
        "| Metric | Value |",
        "|:---|:---|",
        f"| Slot | `{slot}` (`dry_run={dry_run}`) |",
        f"| Decision Engine | `{mode}` (`fallback_active={fallback_active}`, `api_calls={api_calls}`) |",
    ]
    if synthesis_summary:
        lines.append(f"| Synthesis Engine | {synthesis_summary} |")
    if google_news_decoded is not None:
        lines.append(f"| Google News Decoded URLs | `{google_news_decoded}` |")
    lines.extend([
        f"| Quality Guard | `{'PASSED' if quality_passed else 'FAILED'}` |",
        f"| Total Admitted | `{len(admitted)}` |",
        "",
        "#### Bucket Breakdown",
        "",
        "| Bucket | Admitted |",
        "|:---|---:|",
    ])
    for bucket, label in BUCKET_LABELS.items():
        lines.append(f"| {label} (`{bucket}`) | {bucket_counts.get(bucket, 0)} |")

    lines.extend(["", "#### Output Streams", "", "| Stream | Items | Inline HTML Size |", "|:---|---:|---:|"])
    for key, b in bundles.items():
        lines.append(f"| `{key}` | {b.item_count} | {b.html_bytes:,} bytes |")

    if failing_sources:
        lines.extend(
            [
                "",
                "#### Source Health Watch (>= 3 consecutive failures)",
                "",
                "| Source | Failures | Last Error |",
                "|:---|---:|:---|",
            ]
        )
        for rec in failing_sources:
            lines.append(
                f"| {rec.get('name')} | {int(rec.get('consecutive_failures') or 0)} | `{str(rec.get('last_error') or '')[:90]}` |"
            )
    else:
        lines.extend(["", "All monitored non-optional sources healthy (`0` sources with `>= 3` consecutive failures)."])

    lines.append("")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return True
