"""Rolling 14-day persistent deduplication and intra-run story clustering."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from dateutil import parser as date_parser

from src.models import BUCKET_TOOLS_WORKFLOWS, NewsItem, attach_corroborating_source
from src.security import redact_untrusted_pii_and_tokens

logger = logging.getLogger(__name__)

MAX_HISTORY_RECORDS = 2500

TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "fbclid",
    "gclid",
    "dclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "ref_src",
    "source",
    "si",
    "igshid",
    "_hsenc",
    "_hsmi",
}

ARXIV_PATH_RE = re.compile(r"^/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5})(?:v\d+)?(?:\.pdf)?$", re.I)
GH_REL_RE = re.compile(r"^/([^/]+/[^/]+)/releases/tag/([^/]+)$", re.I)
GH_REPO_RE = re.compile(r"^/([^/]+/[^/]+)/?$", re.I)
HF_PAPER_RE = re.compile(r"^/papers/([0-9]{4}\.[0-9]{4,5})(?:v\d+)?$", re.I)
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")

CLUSTER_STOPWORDS = {
    "the", "a", "an", "to", "for", "of", "in", "on", "with", "and", "or",
    "is", "are", "was", "were", "by", "from", "as", "at", "s", "its", "this",
    "that", "via", "after", "into", "over", "under", "usd", "rs", "inr",
    "news", "report", "update",
}

_GENERIC_ENTITY_TOKENS = CLUSTER_STOPWORDS | {
    "ai", "artificial", "intelligence", "ml", "llm", "llms", "model", "models",
    "startup", "startups", "company", "companies", "firm", "firms", "giant",
    "global", "tech", "technology", "platform", "platforms", "system", "systems",
    "cloud", "data", "security", "cyber", "cybersecurity", "agent", "agents",
    "agentic", "server", "servers", "open", "source", "free", "version", "new",
    "india", "indiaai", "indian", "us", "usa", "uk", "eu", "china", "israel",
    "million", "billion", "mn", "bn", "deal", "cash", "round", "funding",
    "seed", "series", "today", "now", "live", "post", "market", "markets",
    "stock", "stocks", "share", "shares", "price", "prices", "research",
    "breakthrough", "announce", "announces", "announced", "launch", "launches",
    "launched", "release", "releases", "released", "acquire", "acquires",
    "acquired", "acquisition", "buys", "bought", "buy", "raises", "raised",
    "raise", "lands", "landed", "secures", "secured", "warnings", "warning",
    "lab", "labs", "item", "coding", "reasoning", "suite", "framework",
    "benchmark", "benchmarks", "evaluation", "evals", "toolkit", "sdk", "cli",
    "api", "apis", "tender", "compute", "cluster", "clusters", "weights",
    "scaling", "paper", "papers", "edition", "daily", "weekly", "report",
    "update", "updates", "policy", "safety", "advisory", "guidance",
}

_EVENT_ACTION_GROUPS: Dict[str, Tuple[str, ...]] = {
    "ACT_ACQUIRE": (
        "acquire", "acquires", "acquired", "acquiring", "acquisition",
        "buy", "buys", "bought", "buying", "takeover", "merge", "merges", "merger",
    ),
    "ACT_RAISE": (
        "raise", "raises", "raised", "raising", "land", "lands", "landed",
        "secure", "secures", "secured", "financing", "funding", "valuation",
    ),
    "ACT_BREACH": (
        "breach", "breaches", "breached", "hack", "hacks", "hacked", "hacking",
        "compromise", "compromised", "target", "targets", "targeted", "attack", "attacked",
    ),
    "ACT_LAUNCH": (
        "launch", "launches", "launched", "unveil", "unveils", "unveiled",
        "introduce", "introduces", "introduced", "release", "releases", "released", "ship", "ships",
    ),
    "ACT_DEAL": (
        "partner", "partners", "partnered", "partnership", "sign", "signs", "signed",
        "contract", "collaboration", "collaborates",
    ),
}
_WORD_TO_ACTION: Dict[str, str] = {
    word: act for act, words in _EVENT_ACTION_GROUPS.items() for word in words
}

_MARKET_ECHO_SUBJECT_RE = re.compile(
    r"\b(?:bitcoin|btc|ethereum|eth|crypto|cryptocurrency|rigetti|d-wave|ionq|nasdaq|dow|s&p)\b",
    re.I,
)
_MARKET_MOVEMENT_RE = re.compile(
    r"\b(?:stock|stocks|shares|selloff|sell-off|tumbles?|drops?|falls?|plunges?|slides?|slumps?|"
    r"surges?|jumps?|rallies?|rally|price\s+drop|market\s+today|crypto)\b",
    re.I,
)


def _extract_event_actions(title: str) -> Set[str]:
    norm = normalize_title(title)
    return {_WORD_TO_ACTION[tok] for tok in norm.split() if tok in _WORD_TO_ACTION}


def _extract_specific_entities(title: str) -> Set[str]:
    norm = normalize_title(title)
    entities: Set[str] = set()
    for tok in norm.split():
        if tok.isdigit() or tok in _GENERIC_ENTITY_TOKENS or tok in _WORD_TO_ACTION:
            continue
        if len(tok) >= 2:
            entities.add(tok)
    return entities


def _is_market_echo_pair(title_a: str, title_b: str) -> bool:
    """Return True when two headlines are repetitive market/crypto/stock movement echoes on the same asset."""
    if not (_MARKET_MOVEMENT_RE.search(title_a) and _MARKET_MOVEMENT_RE.search(title_b)):
        return False
    subj_a = {m.group(0).lower().replace("btc", "bitcoin").replace("eth", "ethereum") for m in _MARKET_ECHO_SUBJECT_RE.finditer(title_a)}
    subj_b = {m.group(0).lower().replace("btc", "bitcoin").replace("eth", "ethereum") for m in _MARKET_ECHO_SUBJECT_RE.finditer(title_b)}
    if subj_a and subj_b and (subj_a & subj_b):
        return True
    toks_a = _extract_specific_entities(title_a)
    toks_b = _extract_specific_entities(title_b)
    return bool(toks_a & toks_b)


def _is_event_cluster_match(title_a: str, title_b: str) -> bool:
    """Detect same underlying event despite differing headlines/figures (e.g. F5 buys Zenity $700M vs $900M)."""
    ents_a = _extract_specific_entities(title_a)
    ents_b = _extract_specific_entities(title_b)
    shared_ents = ents_a & ents_b
    if len(shared_ents) < 2:
        return False
    # Never collapse two differently versioned announcements when distinct numeric versions exist without conflict cue
    acts_a = _extract_event_actions(title_a)
    acts_b = _extract_event_actions(title_b)
    overlap_min = len(shared_ents) / min(len(ents_a), len(ents_b))
    if acts_a & acts_b:
        return True
    if len(shared_ents) >= 2 and overlap_min >= 0.60:
        return True
    return False


@dataclass
class DedupStats:
    input_count: int = 0
    admitted_count: int = 0
    skipped_history: int = 0
    skipped_cluster: int = 0
    merged_corroborations: int = 0
    history_pruned: int = 0
    history_total: int = 0


def normalize_url(url: Optional[str]) -> str:
    """Canonicalize URL by stripping fragments, tracking parameters, and trailing slashes."""
    if not url:
        return ""
    raw = str(url).strip()
    if not raw:
        return ""

    try:
        parsed = urlparse(raw)
    except ValueError:
        return raw.lower()

    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]

    path = parsed.path or "/"
    if netloc == "arxiv.org":
        match = ARXIV_PATH_RE.match(path)
        if match:
            path = f"/abs/{match.group(1)}"

    if path != "/":
        path = path.rstrip("/")

    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")
    ]
    filtered_query.sort(key=lambda kv: (kv[0], kv[1]))
    query_str = urlencode(filtered_query)

    return urlunparse((scheme, netloc, path, "", query_str, ""))


def extract_canonical_id(url: Optional[str], source_id: str = "") -> str:
    """Extract stable canonical identifier across mirrors (arXiv, HF, GitHub, HN)."""
    if url:
        try:
            parsed = urlparse(str(url).strip())
            host = parsed.netloc.lower().removeprefix("www.")
            path = parsed.path or ""

            if host == "arxiv.org":
                m = ARXIV_PATH_RE.match(path)
                if m:
                    return f"arxiv:{m.group(1)}"

            if host == "huggingface.co":
                m = HF_PAPER_RE.match(path)
                if m:
                    return f"arxiv:{m.group(1)}"

            if host == "github.com":
                rel_m = GH_REL_RE.match(path.rstrip("/"))
                if rel_m:
                    return f"gh-rel:{rel_m.group(1).lower()}:{rel_m.group(2)}"
                repo_m = GH_REPO_RE.match(path)
                if repo_m:
                    return f"gh-repo:{repo_m.group(1).lower().removesuffix('.git')}"
        except ValueError:
            pass

    if source_id:
        return source_id.strip()

    norm = normalize_url(url)
    return f"url:{norm}" if norm else ""


_PUBLISHER_SUFFIX_RE = re.compile(
    r"(?:\s+\|\s+[^|]{2,45}|\s+-\s+[A-Z0-9][A-Za-z0-9.&' ]{1,40}(?:\.[a-z]{2,4})?)$"
)

_MODEL_ALIAS_PREFIX_RE = re.compile(r"^openrouter\s+model\s*:\s*", re.I)
_MODEL_ALIAS_PAREN_RE = re.compile(r"\(\s*(?:free|beta|preview|alpha|exp|experimental|latest|chat|instruct)\s*\)|:free\b", re.I)
_MODEL_ALIAS_QUAL_RE = re.compile(r"\b(?:latest|preview|beta|alpha|experimental|exp|stable|current|free)\b", re.I)
_MODEL_ALIAS_VER_RE = re.compile(r"\bv?\d+(?:\.\d+)+\b|\bv\d+\b", re.I)


def normalize_model_variant_base(title: str) -> str:
    """Collapse OpenRouter/tool version & alias tags (e.g. 'Flint 1.1 (free)' vs 'Flint Latest (free)')."""
    cleaned = _MODEL_ALIAS_PREFIX_RE.sub("", (title or "").strip())
    cleaned = _MODEL_ALIAS_PAREN_RE.sub(" ", cleaned)
    cleaned = _MODEL_ALIAS_VER_RE.sub(" ", cleaned)
    cleaned = _MODEL_ALIAS_QUAL_RE.sub(" ", cleaned)
    cleaned = NON_ALNUM_RE.sub(" ", cleaned.lower())
    return " ".join(cleaned.split())


def _has_model_alias_marker(title: str) -> bool:
    low = (title or "").lower()
    return bool(
        low.startswith("openrouter model:")
        or _MODEL_ALIAS_PAREN_RE.search(low)
        or _MODEL_ALIAS_QUAL_RE.search(low)
    )


def is_model_variant_match(title_a: str, title_b: str) -> bool:
    """Return True when two model variant titles refer to the exact same base model release."""
    if not (_has_model_alias_marker(title_a) or _has_model_alias_marker(title_b)):
        return False
    base_a = normalize_model_variant_base(title_a)
    base_b = normalize_model_variant_base(title_b)
    if len(base_a) < 5 or base_a != base_b:
        return False
    # Only trigger when version/alias markers differed from raw titles (not unrelated identical models)
    return normalize_title(title_a) != normalize_title(title_b) or _MODEL_ALIAS_VER_RE.search(f"{title_a} {title_b}") is not None or _MODEL_ALIAS_QUAL_RE.search(f"{title_a} {title_b}") is not None


def normalize_title(title: str) -> str:
    """Normalize title text, company aliases, and monetary units into clean tokens."""
    if not title:
        return ""
    stripped = _PUBLISHER_SUFFIX_RE.sub("", title.strip()).strip() or title.strip()
    lowered = stripped.lower()
    lowered = re.sub(r"\s+-\s+[a-z0-9 .]+\.[a-z]{2,4}$", "", lowered)
    cleaned = NON_ALNUM_RE.sub(" ", lowered)
    # Normalize common AI company compound forms & monetary shorthands (27m / 27 mn -> 27 million)
    cleaned = re.sub(r"\bsoketai\b", "soket ai", cleaned)
    cleaned = re.sub(r"\bindiaai\b", "india ai", cleaned)
    cleaned = re.sub(r"\bsarvamai\b", "sarvam ai", cleaned)
    cleaned = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:mn|m)\b", r"\1 million", cleaned)
    cleaned = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:bn|b)\b", r"\1 billion", cleaned)
    return " ".join(cleaned.split())


def get_content_tokens(title: str) -> Set[str]:
    """Return meaningful non-stopword content tokens from normalized title."""
    norm = normalize_title(title)
    if not norm:
        return set()
    return {
        tok
        for tok in norm.split()
        if tok not in CLUSTER_STOPWORDS and (len(tok) > 1 or tok.isdigit())
    }


def is_intra_run_cluster_match(item_a: NewsItem, item_b: NewsItem, threshold: float = 0.80) -> bool:
    """Detect deterministic intra-run duplicates via 2-shingle or entity-token overlap."""
    # Guard release/model collectors FIRST against collapsing distinct versions of the same repo
    coll_a = str(item_a.metadata.get("collector", ""))
    coll_b = str(item_b.metadata.get("collector", ""))
    is_gh_release_or_pr = (
        coll_a in {"github_releases", "github_releases_atom", "github_prs"}
        or coll_b in {"github_releases", "github_releases_atom", "github_prs"}
        or item_a.source.startswith(("GitHub Release (", "GitHub Merged PR ("))
        or item_b.source.startswith(("GitHub Release (", "GitHub Merged PR ("))
    )
    if is_gh_release_or_pr:
        return False

    # Collapse near-identical same-launch model aliases (e.g. Flint 1.1 (free) vs Flint Latest (free))
    if (
        (coll_a == "openrouter" and coll_b == "openrouter")
        or (item_a.category == BUCKET_TOOLS_WORKFLOWS and item_b.category == BUCKET_TOOLS_WORKFLOWS)
    ) and abs((item_a.published_at - item_b.published_at).total_seconds()) <= 48 * 3600:
        if is_model_variant_match(item_a.title, item_b.title):
            return True

    if (
        coll_a == "openrouter"
        or coll_b == "openrouter"
        or item_a.source == "OpenRouter Models"
        or item_b.source == "OpenRouter Models"
    ):
        return False

    # Require items to fall inside the same 48h window
    if abs((item_a.published_at - item_b.published_at).total_seconds()) > 48 * 3600:
        return False

    if are_titles_similar(item_a.title, item_b.title, threshold=threshold):
        return True

    toks_a = get_content_tokens(item_a.title)
    toks_b = get_content_tokens(item_b.title)
    shared = toks_a & toks_b
    if not toks_a or not toks_b:
        return False

    token_sim = len(shared) / len(toks_a | toks_b)
    shingle_sim = jaccard_similarity(get_shingles(item_a.title, k=2), get_shingles(item_b.title, k=2))
    has_key_cue = len(shared) >= 2 and (any(t.isdigit() for t in shared) or any(len(t) >= 4 for t in shared))

    if shingle_sim >= 0.65 and has_key_cue:
        return True
    if token_sim >= 0.48 and (len(shared) >= 3 or (len(shared) >= 2 and any(t.isdigit() for t in shared))):
        return True
    if _is_event_cluster_match(item_a.title, item_b.title):
        return True
    if _is_market_echo_pair(item_a.title, item_b.title):
        return True

    overlap_coeff = len(shared) / min(len(toks_a), len(toks_b))
    specific_non_num = [
        t
        for t in shared
        if not t.isdigit()
        and len(t) >= 4
        and t not in {"million", "billion", "model", "models", "india", "open", "tech", "company", "startup"}
    ]
    if (
        (
            len(shared) >= 4
            and overlap_coeff >= 0.55
            and any(t.isdigit() for t in shared)
            and specific_non_num
        )
        or (
            len(shared) >= 5
            and overlap_coeff >= 0.45
            and any(t.isdigit() for t in shared)
            and specific_non_num
        )
    ):
        return True
    return False


def get_shingles(title: str, k: int = 2) -> Set[str]:
    """Generate k-word overlapping shingles (falls back to single tokens for short titles)."""
    norm = normalize_title(title)
    if not norm:
        return set()
    tokens = norm.split()
    if len(tokens) < k:
        return set(tokens)
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Compute Jaccard similarity between two shingle sets."""
    if not set_a or not set_b:
        return 0.0
    union_len = len(set_a | set_b)
    if union_len == 0:
        return 0.0
    return len(set_a & set_b) / union_len


def are_titles_similar(title_a: str, title_b: str, threshold: float = 0.80) -> bool:
    """Return True if two titles match exactly (normalized) or achieve >= 0.80 Jaccard."""
    norm_a = normalize_title(title_a)
    norm_b = normalize_title(title_b)
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    shingles_a = get_shingles(title_a, k=2)
    shingles_b = get_shingles(title_b, k=2)
    return jaccard_similarity(shingles_a, shingles_b) >= threshold


def _parse_seen_timestamp(ts_val: Any) -> Optional[datetime]:
    if not ts_val:
        return None
    try:
        dt = date_parser.parse(str(ts_val))
    except (ValueError, TypeError, OverflowError):
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def load_seen_history(path: Path) -> Dict[str, Any]:
    """Load rolling deduplication history JSON safely with auto-recovery on corruption."""
    default_state: Dict[str, Any] = {
        "version": 1,
        "retention_days": 14,
        "last_updated": None,
        "items": [],
    }
    if not path.exists():
        return default_state

    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return default_state
        data = json.loads(raw)
        if not isinstance(data, dict):
            logger.warning("Corrupted seen_history structure at %s (expected dict); resetting cleanly.", path)
            return default_state
        items = data.get("items")
        if not isinstance(items, list):
            logger.warning("Invalid 'items' field in seen_history at %s; resetting cleanly.", path)
            items = []
        return {
            "version": int(data.get("version", 1)),
            "retention_days": int(data.get("retention_days", 14)),
            "last_updated": data.get("last_updated"),
            "items": items,
        }
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning("Corrupted or unreadable seen_history at %s (%s); resetting cleanly.", path, exc)
        return default_state


def prune_seen_history(
    entries: List[Dict[str, Any]],
    *,
    now: datetime,
    retention_days: int = 14,
    max_entries: int = MAX_HISTORY_RECORDS,
) -> Tuple[List[Dict[str, Any]], int]:
    """Keep only records within retention_days and cap oldest entries at max_entries."""
    cutoff = now - timedelta(days=retention_days)
    kept_pairs: List[Tuple[datetime, Dict[str, Any]]] = []
    pruned = 0

    for entry in entries:
        if not isinstance(entry, dict):
            pruned += 1
            continue
        seen_dt = _parse_seen_timestamp(entry.get("seen_at"))
        if seen_dt is None or seen_dt < cutoff:
            pruned += 1
            continue
        kept_pairs.append((seen_dt, entry))

    if max_entries > 0 and len(kept_pairs) > max_entries:
        kept_pairs.sort(key=lambda pair: pair[0], reverse=True)
        pruned += len(kept_pairs) - max_entries
        kept_pairs = kept_pairs[:max_entries]
        kept_pairs.reverse()

    return [pair[1] for pair in kept_pairs], pruned


def save_seen_history(path: Path, state: Dict[str, Any]) -> None:
    """Atomically persist rolling deduplication state in UTF-8 via temp-file replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".seen_history_", suffix=".tmp", dir=str(path.parent))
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


def _item_keys(item: NewsItem) -> Tuple[Set[str], Set[str]]:
    """Return canonical IDs and normalized URLs identifying a NewsItem."""
    ids: Set[str] = set()
    urls: Set[str] = set()

    main_norm = normalize_url(item.url)
    if main_norm:
        urls.add(main_norm)
    main_cid = extract_canonical_id(item.url, source_id=item.source_id)
    if main_cid:
        ids.add(main_cid)

    if item.source_id:
        ids.add(item.source_id.strip())

    if item.primary_research_url:
        prim_cid = extract_canonical_id(item.primary_research_url)
        is_release_base_repo = (
            item.source.startswith("GitHub Release (") and prim_cid.startswith("gh-repo:")
        )
        if not is_release_base_repo:
            prim_norm = normalize_url(item.primary_research_url)
            if prim_norm:
                urls.add(prim_norm)
            if prim_cid:
                ids.add(prim_cid)

    return ids, urls


def deduplicate_items(
    candidates: Iterable[NewsItem],
    history_state: Dict[str, Any],
    *,
    now: Optional[datetime] = None,
    retention_days: int = 14,
    similarity_threshold: float = 0.80,
    max_entries: int = MAX_HISTORY_RECORDS,
) -> Tuple[List[NewsItem], Dict[str, Any], DedupStats]:
    """Deduplicate candidates against 14-day rolling history and cluster intra-run duplicates."""
    ref_now = now or datetime.now(timezone.utc)
    raw_entries = list(history_state.get("items") or [])
    active_entries, pruned_count = prune_seen_history(
        raw_entries, now=ref_now, retention_days=retention_days, max_entries=max_entries
    )

    seen_ids: Set[str] = set()
    seen_urls: Set[str] = set()
    seen_titles: List[str] = []
    seen_recent_48h_titles: List[str] = []

    cutoff_48h = ref_now - timedelta(hours=48)
    for entry in active_entries:
        for cid in entry.get("canonical_ids") or []:
            if cid:
                seen_ids.add(str(cid))
        if entry.get("canonical_id"):
            seen_ids.add(str(entry["canonical_id"]))
        for u in entry.get("urls") or []:
            nu = normalize_url(str(u))
            if nu:
                seen_urls.add(nu)
        if entry.get("url"):
            nu = normalize_url(str(entry["url"]))
            if nu:
                seen_urls.add(nu)
        if entry.get("title"):
            t_str = str(entry["title"])
            seen_titles.append(t_str)
            seen_dt = _parse_seen_timestamp(entry.get("seen_at"))
            if seen_dt is not None and seen_dt >= cutoff_48h:
                seen_recent_48h_titles.append(t_str)

    # Prioritize Tier-1, items with primary research/code links, versioned model over 'Latest', rich content, earliest
    candidate_list = list(candidates)
    candidate_list.sort(
        key=lambda item: (
            item.tier,
            0 if item.primary_research_url else 1,
            1 if re.search(r"\blatest\b", item.title or "", re.I) else 0,
            -len(item.full_content),
            item.published_at.timestamp(),
        )
    )

    admitted: List[NewsItem] = []
    run_ids: Set[str] = set()
    run_urls: Set[str] = set()
    # Store tuples (winner_item, item_ids, item_urls) to resolve exact cluster-merge target
    accepted_records: List[Tuple[NewsItem, Set[str], Set[str]]] = []

    stats = DedupStats(input_count=len(candidate_list), history_pruned=pruned_count)
    new_entries: List[Dict[str, Any]] = []

    for item in candidate_list:
        item_ids, item_urls = _item_keys(item)

        is_hist_id = bool(item_ids & seen_ids) or bool(item_urls & seen_urls)
        is_hist_title = any(
            are_titles_similar(item.title, prev_t, threshold=similarity_threshold)
            for prev_t in seen_titles
        )
        is_hist_variant = (
            item.category == BUCKET_TOOLS_WORKFLOWS
            and _has_model_alias_marker(item.title)
            and any(is_model_variant_match(item.title, prev_t) for prev_t in seen_titles)
        )
        is_hist_echo_48h = (
            not str(item.metadata.get("collector", "")).startswith("github_releases")
            and item.source != "OpenRouter Models"
            and any(
                _is_event_cluster_match(item.title, prev_t) or _is_market_echo_pair(item.title, prev_t)
                for prev_t in seen_recent_48h_titles
            )
        )
        if is_hist_id or is_hist_title or is_hist_variant or is_hist_echo_48h:
            stats.skipped_history += 1
            continue

        matched_winner: Optional[NewsItem] = None
        if bool(item_ids & run_ids) or bool(item_urls & run_urls):
            for prev_item, prev_ids, prev_urls in accepted_records:
                if (item_ids & prev_ids) or (item_urls & prev_urls):
                    matched_winner = prev_item
                    break
        if matched_winner is None:
            for prev_item, _, _ in accepted_records:
                if is_intra_run_cluster_match(item, prev_item, threshold=similarity_threshold):
                    matched_winner = prev_item
                    break

        if matched_winner is not None:
            stats.skipped_cluster += 1
            if attach_corroborating_source(matched_winner, item, max_sources=3):
                stats.merged_corroborations += 1
            continue

        admitted.append(item)
        run_ids.update(item_ids)
        run_urls.update(item_urls)
        accepted_records.append((item, item_ids, item_urls))
        new_entries.append(build_history_entry(item, seen_at=ref_now))

    combined_entries = active_entries + new_entries
    updated_state = {
        "version": int(history_state.get("version", 1)),
        "retention_days": retention_days,
        "last_updated": ref_now.isoformat(),
        "items": combined_entries,
    }
    stats.admitted_count = len(admitted)
    stats.history_total = len(combined_entries)

    return admitted, updated_state, stats


def build_history_entry(item: NewsItem, *, seen_at: datetime) -> Dict[str, Any]:
    """Serialize a NewsItem into a compact persistent history record with PII redaction."""
    item_ids, item_urls = _item_keys(item)
    primary_cid = extract_canonical_id(
        item.primary_research_url or item.url, source_id=item.source_id
    )
    return {
        "canonical_id": redact_untrusted_pii_and_tokens(primary_cid),
        "canonical_ids": [redact_untrusted_pii_and_tokens(c) for c in sorted(item_ids)],
        "url": redact_untrusted_pii_and_tokens(normalize_url(item.url)),
        "urls": [redact_untrusted_pii_and_tokens(u) for u in sorted(item_urls)],
        "title": redact_untrusted_pii_and_tokens(item.title),
        "source": redact_untrusted_pii_and_tokens(item.source),
        "category": item.category,
        "seen_at": seen_at.isoformat(),
    }


def _sanitize_history_entry_dict(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure persisted history records never retain unredacted external emails, user paths, or tokens."""
    sanitized = dict(entry)
    for key in ("canonical_id", "url", "title", "source"):
        if isinstance(sanitized.get(key), str):
            sanitized[key] = redact_untrusted_pii_and_tokens(sanitized[key])
    for list_key in ("canonical_ids", "urls"):
        if isinstance(sanitized.get(list_key), list):
            sanitized[list_key] = [
                redact_untrusted_pii_and_tokens(str(val))
                for val in sanitized[list_key]
            ]
    return sanitized


def build_updated_history_state(
    admitted_items: Iterable[NewsItem],
    history_state: Dict[str, Any],
    *,
    now: Optional[datetime] = None,
    retention_days: int = 14,
    max_entries: int = MAX_HISTORY_RECORDS,
) -> Dict[str, Any]:
    """Build updated rolling 14-day JSON state from final post-gate admitted items (capped at max_entries)."""
    ref_now = now or datetime.now(timezone.utc)
    new_entries = [build_history_entry(item, seen_at=ref_now) for item in admitted_items]
    combined = list(history_state.get("items") or []) + new_entries
    active_entries, _ = prune_seen_history(
        combined,
        now=ref_now,
        retention_days=retention_days,
        max_entries=max_entries,
    )
    sanitized_entries = [_sanitize_history_entry_dict(e) for e in active_entries]
    return {
        "version": int(history_state.get("version", 1)),
        "retention_days": retention_days,
        "last_updated": ref_now.isoformat(),
        "items": sanitized_entries,
    }
