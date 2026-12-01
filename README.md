# Global AI Intel

A self-hosted, zero-cost, factual AI intelligence pipeline running twice daily on GitHub Actions. It aggregates official AI lab releases, peer-reviewed research papers, practitioner engineering notes, security advisories, and developer tooling across two dedicated email briefings without LLM summarization fluff or subjective Top-10 ranking.

---

## Core Design Principles

- **Zero Paid LLMs & Zero Auto-Ranking:** Full factual abstracts, release notes, and articles are preserved verbatim without generative rewriting. Only Google's free-tier Decisions API (`gemini-decision-1`) is used for deterministic binary/category gating (with offline rule-based fallback).
- **Dual-Stream Inbox Separation:**
  - **Stream A — News & Research (`#1D4ED8`):** `GLOBAL_LABS`, `INDIA_AI`, `SECURITY_POLICY`, and `RESEARCH_PAPERS`.
  - **Stream B — Tools & Workflows (`#0F766E`):** `TOOLS_WORKFLOWS` (practitioner blogs, open-source releases, GitHub trending, merged PRs, Hacker News, Lobsters, OpenRouter models).
- **Strict `< 62 KB` Gmail Safety Margin:** Every inline email stays cleanly below `62 KB` (`63,488` bytes) with a strict light-only table layout to prevent Gmail clipping (`102 KB`) and dark-mode inversion, while complete untruncated Markdown (`.md`) and structured `.json` exports arrive attached.
- **Multi-Source Cluster-Merge & Editorial Truth Labels:** Overlapping intra-run coverage across outlets collapses into one primary entry displaying corroborating sources (`Sources: Primary + TechCrunch + The Verge`), up to `3` distinct domains, and deterministic provenance tags (`OFFICIAL PRIMARY`, `CORROBORATED (2+ SOURCES)`, `RESEARCH / PREPRINT`, `EARLY REPORT / UPCOMING INSIGHT`, or `RUMOR / SPECULATION`).
- **Rolling 14-Day Deduplication:** Persisted in `state/seen_history.json` across URL canonicalization, arXiv/HF/GitHub ID matching, `>= 0.80` title shingling, and Gate 4 semantic checking.

---

## Pipeline Architecture

```text
+-----------------------------------------------------------------------------+
|  1. ASYNC PARALLEL COLLECTORS (config/sources.yaml, strict 48h window)      |
|     - Official Labs (OpenAI, DeepMind, Google, Anthropic, Mistral, NVIDIA)  |
|     - X/Media Radar (AINews/smol.ai, Techmeme, TechCrunch AI, Verge, Wired) |
|     - India AI & Security (IndiaAI, Inc42, Entrackr, CyberScoop, Schneier)  |
|     - Research (HF Papers, 7 arXiv cats, Raschka, Lil'Log, BAIR, 4 YT RSS)  |
|     - Tools & Code (Practitioners, HN, Lobsters, 22 GH Repos, OpenRouter)   |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
|  2. DETERMINISTIC DEDUP & INTRA-RUN CLUSTER-MERGE (src/dedup.py)            |
|     - Drop cross-day repeats from 14-day rolling state/seen_history.json    |
|     - Cluster exact/canonical/shingle>=0.80 intra-run matches onto Tier-1   |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
|  3. GEMINI DECISIONS 4-GATE ENGINE (src/decision_gate.py, batch <= 250)     |
|     - Gate 1: Signal vs Noise (Tier-1 Official Labs/IndiaAI auto-bypass)    |
|     - Gate 2: Fresh Event vs Recycled Commentary                            |
|     - Gate 3: 5-Bucket Domain & Region Router (e.g. YouTube/Newsletters)    |
|     - Gate 4: Semantic Dup Merge on Jaccard 0.35..0.79 + Truth Labels       |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
|  4. LIGHT-MODE DUAL-STREAM FORMATTER (src/formatter.py)                     |
|     - News & Research HTML (< 62 KB) + untruncated .md & .json attachments  |
|     - Tools & Workflows HTML (< 62 KB) + untruncated .md & .json attachments|
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
|  5. GMAIL SMTP SSL & DRIVE ARCHIVAL (src/deliver.py + scripts/DriveArchiver)|
|     - Sends non-empty streams via smtp.gmail.com:465 (To + SMTP Bcc env)    |
|     - Google Apps Script archives Google Docs + raw .md/.json into Drive    |
+-----------------------------------------------------------------------------+
```

---

## 5-Minute Self-Hosted Setup

### 1. Fork & Configure Secrets

Fork this repository and add the following secrets under **Settings -> Secrets and variables -> Actions -> Repository secrets**:

| Secret Name | Required | Description |
|:---|:---|:---|
| `GMAIL_USER` | Yes | Sender Gmail address used for SMTP login (`smtp.gmail.com:465`). |
| `GMAIL_APP_PASSWORD` | Yes | 16-character Google App Password (requires 2-Step Verification on sender account). |
| `GMAIL_RECIPIENT` | Yes | Primary `To:` recipient email address. |
| `GEMINI_API_KEY` | Yes* | Free-tier Google AI Studio key for `gemini-decision-1`. If omitted, the pipeline runs cleanly on deterministic fallback rules. |
| `BCC_RECIPIENTS` | No | Comma-separated email addresses added strictly at the SMTP envelope level (`to_addrs`), hidden from `To:`/`Bcc:` headers. |

GitHub Actions automatically injects `GITHUB_TOKEN` to persist `state/seen_history.json` updates back to the repository.

### 2. Verify via `workflow_dispatch`

1. Navigate to the **Actions** tab and enable workflows on your fork.
2. Select **Global AI Intel — Dual-Stream Pipeline -> Run workflow**.
3. Start with `dry_run: true` to inspect generated HTML/Markdown/JSON artifacts without sending emails or mutating `state/seen_history.json`.
4. Trigger with `dry_run: false` to receive your live briefings. Automated runs trigger twice daily at `02:13 UTC` (`07:43 IST`) and `13:13 UTC` (`18:43 IST`).

### 3. Local Development & Verification

```bash
pip install -r requirements.txt
cp .env.example .env
pytest tests/ -v
python src/main.py --dry-run --slot evening
```

---

## Optional Google Drive Archival Setup

Use [scripts/DriveArchiver.gs](scripts/DriveArchiver.gs) to archive every delivered News & Research and Tools & Workflows edition as searchable Google Docs alongside raw `.md` and `.json` files:

1. Open [script.google.com](https://script.google.com) and create a new Apps Script project.
2. Paste the contents of `scripts/DriveArchiver.gs`.
3. Optionally configure **Project Settings -> Script Properties**:
   - `ROOT_FOLDER_ID` — target parent Drive folder ID (defaults to My Drive root -> `Global AI Intel`).
   - `ALERT_EMAIL` — recipient for `[ALERT] Global AI Intel Drive Archival Failed` notifications (defaults to `Session.getEffectiveUser().getEmail()`).
4. Run `setupArchiveTrigger()` once and authorize Gmail/Drive scopes.
5. **Sharing Best Practice:** If sharing archives with teammates or readers, share **only the isolated `Global AI Intel` Drive folder with Viewer-only permissions** — never share your root Google Drive or script project.

---

## Security & Privacy Model

- **SSRF & Payload Hardening:** Every fetched URL and HTTP redirect target is verified against private, loopback, link-local, reserved, and NAT64 (`64:ff9b::/96`) internal IP ranges in [src/security.py](src/security.py), with response byte ceilings and UTF-8 NFKC sanitization.
- **Zero Hardcoded PII or Credentials:** All sender/recipient emails, passwords, API keys, and Drive IDs load strictly from environment variables or Apps Script Properties.
- **Envelope-Only BCC Privacy:** Optional `BCC_RECIPIENTS` are trimmed, validated, deduplicated against `GMAIL_RECIPIENT`, and passed strictly to SMTP `to_addrs` without adding any `Bcc:` MIME header.
- **Least-Privilege CI Workflow:** [.github/workflows/intel_schedule.yml](.github/workflows/intel_schedule.yml) scopes permissions to `contents: write` only, avoids `pull_request_target`, and runs `pytest tests/` as an offline pre-flight gate before execution.

---

## License

MIT License — see [LICENSE](LICENSE).
