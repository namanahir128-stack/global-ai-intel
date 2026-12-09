"""Gmail SMTP SSL dual-stream delivery with strict env credentials and non-zero failure."""

from __future__ import annotations

import logging
import os
import smtplib
import ssl
import time
from dataclasses import dataclass, field
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Dict, List, Mapping, Optional

from src.formatter import StreamBundle

logger = logging.getLogger(__name__)

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465


class DeliveryError(RuntimeError):
    """Raised when live SMTP delivery fails or required credentials are missing."""


@dataclass
class DeliveryReport:
    sent_streams: List[str] = field(default_factory=list)
    skipped_empty_streams: List[str] = field(default_factory=list)
    dry_run_streams: List[str] = field(default_factory=list)
    to_count: int = 0
    bcc_count: int = 0


def _clean_env_value(val: Optional[str]) -> str:
    return (val or "").strip()


def _parse_recipients(raw_recipient: str, *, var_name: str = "GMAIL_RECIPIENT") -> List[str]:
    recipients: List[str] = []
    seen_lower: set[str] = set()
    for raw_addr in raw_recipient.split(","):
        addr = raw_addr.strip()
        if not addr:
            continue
        if "\r" in addr or "\n" in addr:
            raise DeliveryError(f"Invalid header newline in {var_name}")
        if "@" not in addr or " " in addr:
            raise DeliveryError(f"Invalid email address syntax in {var_name}: {addr!r}")
        key = addr.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            recipients.append(addr)
    return recipients


def resolve_bcc_recipients(raw_bcc: str, primary_recipients: List[str]) -> List[str]:
    """Parse, validate, and deduplicate optional BCC recipients excluding primary To."""
    if not raw_bcc.strip():
        return []
    primary_lower = {addr.lower() for addr in primary_recipients}
    parsed = _parse_recipients(raw_bcc, var_name="BCC_RECIPIENTS")
    return [addr for addr in parsed if addr.lower() not in primary_lower]


def build_email_message(
    bundle: StreamBundle,
    *,
    sender: str,
    recipients: List[str],
) -> MIMEMultipart:
    """Build MIME mixed + alternative email with inline HTML and .md/.json attachments."""
    if "\r" in bundle.subject or "\n" in bundle.subject:
        raise DeliveryError("Invalid newline character in email subject")

    msg = MIMEMultipart("mixed")
    msg["Subject"] = bundle.subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg["X-Global-AI-Intel-Stream"] = bundle.stream_key
    msg["X-Global-AI-Intel-ID"] = bundle.briefing_id

    alt_part = MIMEMultipart("alternative")
    unit_word = "update" if bundle.item_count == 1 else "updates"
    plain_text = (
        f"{bundle.subject}\n\n"
        f"Total {unit_word}: {bundle.item_count}\n"
        "Please view this email in an HTML-capable client, or open the attached "
        f"{bundle.markdown_path.name} and {bundle.json_path.name} files for the full untruncated briefing.\n"
    )
    alt_part.attach(MIMEText(plain_text, "plain", "utf-8"))
    alt_part.attach(MIMEText(bundle.html_content, "html", "utf-8"))
    msg.attach(alt_part)

    md_attachment = MIMEApplication(bundle.markdown_content.encode("utf-8"), _subtype="markdown")
    md_attachment.add_header(
        "Content-Disposition",
        "attachment",
        filename=bundle.markdown_path.name,
    )
    msg.attach(md_attachment)

    json_attachment = MIMEApplication(bundle.json_content.encode("utf-8"), _subtype="json")
    json_attachment.add_header(
        "Content-Disposition",
        "attachment",
        filename=bundle.json_path.name,
    )
    msg.attach(json_attachment)

    return msg


def deliver_streams(
    bundles: Dict[str, StreamBundle],
    *,
    dry_run: bool = False,
    env: Optional[Mapping[str, str]] = None,
    retry_delay_seconds: float = 3.0,
) -> DeliveryReport:
    """Send non-empty stream emails via Gmail SMTP SSL (:465) with per-stream reconnect retry."""
    report = DeliveryReport()
    non_empty: List[StreamBundle] = []

    for stream_key, bundle in bundles.items():
        if bundle.item_count <= 0:
            msg = f"Skipping empty stream: {stream_key}"
            logger.info(msg)
            print(msg)
            report.skipped_empty_streams.append(stream_key)
            continue
        non_empty.append(bundle)

    if dry_run:
        for bundle in non_empty:
            report.dry_run_streams.append(bundle.stream_key)
        return report

    if not non_empty:
        return report

    environ = env if env is not None else os.environ
    gmail_user = _clean_env_value(environ.get("GMAIL_USER"))
    gmail_password = _clean_env_value(environ.get("GMAIL_APP_PASSWORD")).replace(" ", "")
    raw_recipient = _clean_env_value(environ.get("GMAIL_RECIPIENT"))

    missing = [
        name
        for name, val in (
            ("GMAIL_USER", gmail_user),
            ("GMAIL_APP_PASSWORD", gmail_password),
            ("GMAIL_RECIPIENT", raw_recipient),
        )
        if not val
    ]
    if missing:
        raise DeliveryError(
            f"Missing required environment variables for live delivery: {', '.join(missing)}"
        )

    recipients = _parse_recipients(raw_recipient, var_name="GMAIL_RECIPIENT")
    if not recipients:
        raise DeliveryError("GMAIL_RECIPIENT parsed to empty recipient list")

    bcc_recipients = resolve_bcc_recipients(_clean_env_value(environ.get("BCC_RECIPIENTS")), recipients)
    envelope_recipients = recipients + bcc_recipients
    report.to_count = len(recipients)
    report.bcc_count = len(bcc_recipients)

    ssl_context = ssl.create_default_context()
    pending = list(non_empty)
    last_exc: Optional[Exception] = None

    for attempt in range(2):
        try:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=30, context=ssl_context) as server:
                server.login(gmail_user, gmail_password)
                while pending:
                    bundle = pending[0]
                    message = build_email_message(
                        bundle,
                        sender=gmail_user,
                        recipients=recipients,
                    )
                    server.send_message(message, from_addr=gmail_user, to_addrs=envelope_recipients)
                    report.sent_streams.append(bundle.stream_key)
                    pending.pop(0)
            return report
        except DeliveryError:
            raise
        except (smtplib.SMTPException, OSError) as exc:
            last_exc = exc
            if attempt == 0 and pending:
                logger.warning("Transient SMTP failure on remaining streams %s (%s); retrying once cleanly.", [b.stream_key for b in pending], exc)
                if retry_delay_seconds > 0:
                    time.sleep(retry_delay_seconds)
                continue
            break

    raise DeliveryError(f"Gmail SMTP delivery failed: {last_exc}") from last_exc
