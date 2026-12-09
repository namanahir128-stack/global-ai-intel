"""Security guards (SSRF protection, safe HTTP fetching) and UTF-8/HTML/LaTeX sanitizers."""

from __future__ import annotations

import asyncio
import html
import ipaddress
import re
import socket
import unicodedata
from typing import Any, Optional, Tuple
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "169.254.169.254",
}

DEFAULT_MAX_BYTES = 2_097_152  # 2 MB
DEFAULT_MAX_REDIRECTS = 3
NAT64_PREFIX = ipaddress.ip_network("64:ff9b::/96")

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\u180e\ufeff]")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

UNTRUSTED_CONSUMER_EMAIL_RE = re.compile(
    r"(?:mailto:)?[A-Za-z0-9._%+-]+@(?:gmail|googlemail|yahoo|outlook|hotmail)\.(?:[A-Za-z0-9.-]+)?",
    re.I,
)
UNTRUSTED_WINDOWS_USER_PATH_RE = re.compile(
    r"[A-Za-z]:[/\\]{1,2}Users[/\\][^\s\"'<>|]*",
    re.I,
)
UNTRUSTED_SECRET_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-(?:ant|proj|svcacct|live|test)-[A-Za-z0-9_-]{16,}|"
    r"sk-[A-Za-z0-9]{20,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|"
    r"AIza[0-9A-Za-z_-]{30,}"
    r")"
)
DECORATIVE_EMOJI_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u23E9-\u23FA\u2B00-\u2BFF🚀✨🔥🤖⚡]+(?:\ufe0f|\u200d[\U0001F300-\U0001FAFF\u2600-\u27BF]|\ufe0f)*"
)


def strip_decorative_emojis(text: Any) -> str:
    """Remove decorative emojis and variation selectors cleanly while preserving line breaks."""
    if text is None:
        return ""
    raw = text if isinstance(text, str) else str(text)
    cleaned = DECORATIVE_EMOJI_RE.sub("", raw).replace("\ufe0f", "")
    lines = [MULTI_SPACE_RE.sub(" ", ln).strip() for ln in cleaned.split("\n")]
    return "\n".join(lines).strip()


def redact_untrusted_pii_and_tokens(text: str) -> str:
    """Scrub external consumer emails, personal Windows user paths, and token-shaped strings from fetched text."""
    if not text:
        return ""
    cleaned = UNTRUSTED_CONSUMER_EMAIL_RE.sub("[redacted-email]", text)
    cleaned = UNTRUSTED_WINDOWS_USER_PATH_RE.sub("<USER_PATH>", cleaned)
    cleaned = UNTRUSTED_SECRET_TOKEN_RE.sub("[redacted-token]", cleaned)
    return cleaned

DEFAULT_HEADERS = {
    "User-Agent": (
        "GlobalAIIntel/1.0 (+https://github.com/topics/artificial-intelligence)"
    ),
    "Accept": "application/rss+xml, application/atom+xml, application/xml, application/json, text/html;q=0.9, */*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class SecurityError(ValueError):
    """Raised when a URL or payload violates SSRF or content safety checks."""


class HttpFetchError(RuntimeError):
    """Raised when a remote HTTP fetch returns an error status or payload error."""

    def __init__(self, status_code: Optional[int], message: str) -> None:
        self.status_code = status_code
        super().__init__(message)


def is_ip_private_or_reserved(ip_str: str) -> bool:
    """Return True if an IP address (or NAT64/mapped embedded IPv4) is private/reserved."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return True

    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            return is_ip_private_or_reserved(str(ip_obj.ipv4_mapped))
        if ip_obj in NAT64_PREFIX:
            embedded_v4 = ipaddress.IPv4Address(int(ip_obj) & 0xFFFFFFFF)
            return is_ip_private_or_reserved(str(embedded_v4))

    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def _resolve_host_ips(hostname: str) -> list[str]:
    """Resolve hostname to IPv4/IPv6 addresses synchronously."""
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    return list({info[4][0].split("%")[0] for info in infos if info[4]})


async def is_safe_url(url: str) -> Tuple[bool, str]:
    """Validate URL scheme, hostname, and resolved IP addresses against SSRF."""
    if not url or not isinstance(url, str):
        return False, "empty URL"

    try:
        parsed = urlparse(url.strip())
    except ValueError as exc:
        return False, f"invalid URL syntax: {exc}"

    if parsed.scheme.lower() not in {"http", "https"}:
        return False, f"disallowed scheme: {parsed.scheme!r}"

    if parsed.username or parsed.password:
        return False, "embedded credentials in URL are forbidden"

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return False, "missing hostname"

    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(
        (".local", ".internal", ".localhost", ".lan", ".home")
    ):
        return False, f"blocked hostname: {hostname}"

    # Direct IP literal check
    try:
        ipaddress.ip_address(hostname)
        if is_ip_private_or_reserved(hostname):
            return False, f"private or reserved IP literal: {hostname}"
        return True, "ok"
    except ValueError:
        pass

    ips: list[str] = []
    last_dns_exc: Optional[OSError] = None
    for attempt in range(2):
        try:
            ips = await asyncio.to_thread(_resolve_host_ips, hostname)
            last_dns_exc = None
            break
        except OSError as exc:
            last_dns_exc = exc
            if attempt == 0:
                await asyncio.sleep(0.25)

    if last_dns_exc is not None:
        return False, f"DNS resolution failed for {hostname}: {last_dns_exc}"

    if not ips:
        return False, f"no DNS records for {hostname}"

    for ip_addr in ips:
        if is_ip_private_or_reserved(ip_addr):
            return False, f"DNS resolved to non-public IP {ip_addr}"

    return True, "ok"


async def safe_fetch_bytes(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    headers: Optional[dict[str, str]] = None,
    timeout: Optional[float] = None,
) -> Tuple[bytes, str, int]:
    """Fetch URL safely with SSRF checks, redirect validation, and 1 timeout retry."""
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            current_url = url.strip()
            req_headers = {**DEFAULT_HEADERS, **(headers or {})}

            for _ in range(max_redirects + 1):
                safe, reason = await is_safe_url(current_url)
                if not safe:
                    raise SecurityError(f"SSRF blocked URL {current_url!r}: {reason}")

                kwargs: dict[str, Any] = {
                    "headers": req_headers,
                    "follow_redirects": False,
                }
                if timeout is not None:
                    kwargs["timeout"] = timeout

                async with client.stream("GET", current_url, **kwargs) as resp:
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        location = resp.headers.get("location")
                        if not location:
                            raise HttpFetchError(
                                resp.status_code,
                                f"Redirect status {resp.status_code} missing Location header",
                            )
                        current_url = urljoin(current_url, location)
                        continue

                    if resp.status_code >= 400:
                        raise HttpFetchError(
                            resp.status_code,
                            f"HTTP {resp.status_code} for {current_url}",
                        )

                    content_length = resp.headers.get("content-length")
                    if content_length and content_length.isdigit():
                        if int(content_length) > max_bytes:
                            raise SecurityError(
                                f"Response size {content_length} exceeds limit {max_bytes}"
                            )

                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in resp.aiter_bytes(chunk_size=16_384):
                        total += len(chunk)
                        if total > max_bytes:
                            raise SecurityError(
                                f"Streamed response exceeded {max_bytes} bytes"
                            )
                        chunks.append(chunk)

                    return b"".join(chunks), str(resp.url), resp.status_code

            raise SecurityError(f"Exceeded maximum redirects ({max_redirects}) for {url}")
        except HttpFetchError as exc:
            last_exc = exc
            if exc.status_code == 429 and attempt == 0:
                await asyncio.sleep(1.5)
                continue
            raise
        except (httpx.TimeoutException, httpx.RemoteProtocolError) as exc:
            last_exc = exc
            if attempt == 0:
                await asyncio.sleep(0.5)
                continue
            raise

    assert last_exc is not None
    raise last_exc


async def safe_fetch_text(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    headers: Optional[dict[str, str]] = None,
    timeout: Optional[float] = None,
) -> Tuple[str, str]:
    """Fetch remote URL and decode safely as UTF-8 text."""
    raw_bytes, final_url, _ = await safe_fetch_bytes(
        client,
        url,
        max_bytes=max_bytes,
        max_redirects=max_redirects,
        headers=headers,
        timeout=timeout,
    )
    text = raw_bytes.decode("utf-8", errors="replace")
    return text, final_url


async def safe_fetch_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    headers: Optional[dict[str, str]] = None,
    timeout: Optional[float] = None,
) -> Any:
    """Fetch remote URL safely and parse JSON."""
    import json

    req_headers = {"Accept": "application/json", **(headers or {})}
    text, _ = await safe_fetch_text(
        client,
        url,
        max_bytes=max_bytes,
        headers=req_headers,
        timeout=timeout,
    )
    return json.loads(text)


def sanitize_untrusted_text(text: Any, max_length: Optional[int] = None) -> str:
    """Normalize UTF-8 text, strip zero-width/control chars without mid-word slice."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    # Drop lone UTF-16 surrogates safely
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH_RE.sub("", text)
    text = CONTROL_CHAR_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines = [MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()
    cleaned = redact_untrusted_pii_and_tokens(cleaned)

    if max_length is not None and max_length > 0 and len(cleaned) > max_length:
        cleaned = truncate_on_word_boundary(cleaned, max_length)

    return cleaned


_LATEX_SIMPLE_MAP = {
    r"\alpha": "alpha",
    r"\beta": "beta",
    r"\gamma": "gamma",
    r"\delta": "delta",
    r"\epsilon": "epsilon",
    r"\theta": "theta",
    r"\lambda": "lambda",
    r"\mu": "mu",
    r"\sigma": "sigma",
    r"\pi": "pi",
    r"\omega": "omega",
    r"\times": "x",
    r"\cdot": "*",
    r"\leq": "<=",
    r"\geq": ">=",
    r"\neq": "!=",
    r"\approx": "~=",
    r"\rightarrow": "->",
    r"\leftarrow": "<-",
    r"\infty": "infinity",
    r"\%": "%",
}


def latex_to_text(text: str) -> str:
    """Convert common inline/display LaTeX snippets into readable plain text."""
    if not text:
        return ""
    result = text
    for macro, replacement in _LATEX_SIMPLE_MAP.items():
        result = result.replace(macro, replacement)
    result = re.sub(r"\\(?:textbf|textit|emph|mathrm|mathbf|text)\{([^{}]*)\}", r"\1", result)
    result = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1/\2)", result)
    result = re.sub(r"\$\$([^$]+)\$\$", r"\1", result)
    # Strip paired inline LaTeX math ($...$) while preserving currency like $2.5 billion or $15M
    result = re.sub(r"\$(?!\s*\d)([^$\n]{1,120})\$", r"\1", result)
    result = re.sub(r"\\[a-zA-Z]+", "", result)
    result = result.replace("{", "").replace("}", "")
    return result


def strip_boilerplate(text: str) -> str:
    """Remove repetitive feed prefixes such as arXiv announcement headers."""
    if not text:
        return ""
    cleaned = re.sub(
        r"^arXiv:\S+\s+Announce Type:\s*\w+(?:-\w+)?\s*Abstract:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"^Comments:\s*[^\n]+\n?",
        "",
        cleaned,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    return cleaned.strip()


def clean_html(raw_html: str) -> str:
    """Convert untrusted HTML fragments into clean readable multi-paragraph text."""
    if not raw_html:
        return ""

    if "<" not in raw_html and ">" not in raw_html:
        return sanitize_untrusted_text(html.unescape(raw_html))

    soup = BeautifulSoup(raw_html, "lxml")
    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()

    for br in soup.find_all(["br", "hr"]):
        br.replace_with("\n")

    block_tags = ("p", "div", "li", "h1", "h2", "h3", "h4", "blockquote", "pre", "tr")
    for tag in soup.find_all(block_tags):
        if tag.name == "li":
            tag.insert_before("\n- ")
        else:
            tag.insert_before("\n")
        tag.insert_after("\n")

    extracted = soup.get_text(separator=" ")
    extracted = html.unescape(extracted)
    return sanitize_untrusted_text(extracted)


def clean_text(raw_text: str) -> str:
    """Decode HTML entities, flatten LaTeX, remove boilerplate, and sanitize UTF-8."""
    if not raw_text:
        return ""
    step1 = html.unescape(raw_text)
    if "<" in step1 and ">" in step1:
        step1 = clean_html(step1)
    step2 = latex_to_text(step1)
    step3 = strip_boilerplate(step2)
    return sanitize_untrusted_text(step3)


def truncate_on_word_boundary(text: str, max_chars: int) -> str:
    """Shorten text to <= max_chars strictly at a sentence or word boundary."""
    normalized = " ".join(sanitize_untrusted_text(text).split())
    if len(normalized) <= max_chars:
        return normalized

    if max_chars <= 10:
        return normalized[:max_chars].strip()

    # Prefer ending cleanly at a sentence boundary within max_chars
    window = normalized[:max_chars]
    best_sentence_end = -1
    for punct in (". ", "! ", "? "):
        idx = window.rfind(punct)
        if idx > int(max_chars * 0.45):
            best_sentence_end = max(best_sentence_end, idx + 1)

    if best_sentence_end != -1:
        return normalized[:best_sentence_end].strip()

    # Fall back to last complete word boundary before ellipsis
    limit = max_chars - 3
    if limit <= 0:
        return normalized[:max_chars]

    if limit < len(normalized) and not normalized[limit].isspace():
        cut = normalized.rfind(" ", 0, limit)
    else:
        cut = limit

    if cut <= 0:
        # Single giant token (e.g., unbroken URL); cut cleanly without raising
        return normalized[:limit] + "..."

    candidate = normalized[:cut].rstrip(" ,;:-")
    return f"{candidate}..."


_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HEADING_RE = re.compile(r"(?:^|\s)#{1,6}\s+")
_MD_STYLE_RE = re.compile(r"(\*\*|__|\*|~~|`+)")


_ABBREV_RE = re.compile(
    r"(?:^|[\s(\"'\[])(?:(?:[A-Za-z]\.){2,}|(?:mr|mrs|ms|dr|prof|sr|jr|inc|corp|ltd|co|vs|etc|fig|eq|sec|no|st|jan|feb|mar|apr|aug|sept|sep|oct|nov|dec|approx|est|al)\.)\s*$",
    re.I,
)


def split_sentences_safe(text: str) -> list[str]:
    """Split text into complete sentences without breaking abbreviations or decimals."""
    normalized = " ".join((text or "").split()).strip()
    if not normalized:
        return []
    sentences: list[str] = []
    start = 0
    for m in re.finditer(r"[.!?][\"”’)\]]*(?=\s+)", normalized):
        end_idx = m.end()
        prefix_slice = normalized[max(0, m.start() - 24) : end_idx]
        if m.group(0).startswith(".") and _ABBREV_RE.search(prefix_slice):
            continue
        seg = normalized[start:end_idx].strip()
        if seg:
            sentences.append(seg)
        start = end_idx
        while start < len(normalized) and normalized[start].isspace():
            start += 1
    tail = normalized[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def preserve_complete_sentences(
    text: str,
    *,
    max_chars: int = 420,
    max_sentences: Optional[int] = None,
    ensure_terminal_punct: bool = True,
) -> str:
    """Keep full complete sentences without mid-word/mid-sentence '...' or abbreviation splits."""
    cleaned = " ".join(sanitize_untrusted_text(text).split()).strip()
    if not cleaned:
        return ""
    if cleaned.endswith(("...", "…")):
        cleaned = re.sub(r"(?:\.{3,}|…)+$", "", cleaned).rstrip(" ,;:-")
        if cleaned and cleaned[-1] not in ".!?" and not _ABBREV_RE.search(cleaned):
            sents = split_sentences_safe(cleaned)
            if len(sents) > 1:
                cleaned = " ".join(sents[:-1]).strip()
            else:
                cleaned = f"{cleaned}."

    sentences = split_sentences_safe(cleaned)
    if not sentences:
        return re.sub(r"(?:\.{2,}|…)+$", ".", cleaned)

    picked: list[str] = []
    for sent in sentences:
        if max_sentences is not None and len(picked) >= max_sentences:
            break
        candidate = " ".join(picked + [sent])
        if len(candidate) <= max_chars:
            picked.append(sent)
        elif not picked:
            # Allow a single complete sentence slightly over budget instead of chopping mid-sentence
            if len(sent) <= max(max_chars + 160, 560):
                picked.append(sent)
            else:
                cut = sent.rfind(" ", 0, max_chars)
                trimmed = (sent[:cut] if cut > 0 else sent[:max_chars]).rstrip(" ,;:-")
                picked.append(trimmed if not ensure_terminal_punct or trimmed.endswith((".", "!", "?")) else f"{trimmed}.")
            break
        else:
            break

    result = " ".join(picked).strip()
    if result.endswith(("...", "…")):
        result = re.sub(r"(?:\.{3,}|…)+$", "", result).rstrip(" ,;:-")
        if result and result[-1] not in ".!?":
            result = f"{result}."
    elif ensure_terminal_punct and result and result[-1] not in ".!?":
        result = f"{result}."
    return result


def strip_markdown_formatting(text: str) -> str:
    """Remove Markdown tokens (#, **, __, `, links, rules, list prefixes) cleanly into plain prose."""
    if not text:
        return ""
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = re.sub(r"(?m)^\s*[-=*_]{3,}\s*$", " ", cleaned)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s*", "", cleaned)
    cleaned = _MD_HEADING_RE.sub(" ", cleaned)
    cleaned = re.sub(r"(?m)^\s*(?:[>*+-]|\d+\.)\s+", "", cleaned)
    cleaned = _MD_STYLE_RE.sub("", cleaned)
    return " ".join(cleaned.split()).strip()


def extract_clean_overview(full_content: str, fallback: str = "", max_chars: int = 240) -> str:
    """Create a concise Markdown-free factual overview with zero mid-word truncation."""
    source_text = sanitize_untrusted_text(full_content or fallback or "")
    if not source_text:
        return ""

    flat = strip_markdown_formatting(source_text)
    if not flat:
        return ""

    sentences = split_sentences_safe(flat)
    selected: list[str] = []
    for sentence in sentences:
        candidate = " ".join(selected + [sentence]).strip()
        if len(candidate) <= max_chars:
            selected.append(sentence)
            if len(selected) >= 2:
                break
        else:
            break

    if selected:
        return " ".join(selected)

    return truncate_on_word_boundary(flat, max_chars)
