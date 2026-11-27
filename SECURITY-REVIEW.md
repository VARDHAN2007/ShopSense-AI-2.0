# ShopSense AI 2.0 Security Review

**Audit date:** 2026-11-27

**Repository:** <https://github.com/VARDHAN2007/ShopSense-AI-2.0>
**Result:** **WARNING**

The current project files, reachable Git history, and GitHub repository scan found
no exposed credentials. The warning is for Groq credentials shared outside the
repository: their provider-side revocation status could not be verified. Treat
them as compromised until revoked.

| # | Severity | File | Lines | Vulnerability | Confidence |
|---|----------|------|-------|---------------|------------|
| 1 | 🟠 HIGH | External credentials (not in repository) | N/A | Groq credentials shared in conversation; provider-side revocation is unverified. No copy was found in current files, reachable history, or GitHub. | 9/10 |

## Audit findings

### A. Current working-directory security

- Scanned project files for Groq-key-shaped values, common authentication-token
  patterns, and private-key markers without displaying any matched values.
- No credential-pattern matches were found in current project files.
- The local `.env` is ignored and untracked. The latest check found no populated
  credential variables in it.
- `.env.local`, `.env.production`, and `.streamlit/secrets.toml` are absent.

### B. Git tracking security

The following paths are not tracked:

- `.env`
- `.env.local`
- `.env.production`
- `.streamlit/secrets.toml`

### C. Git commit history security

- The audit found one reachable commit at the time of review:
  `aa63389d7aedb807c0493dd2eddf31afcc9cf11d`.
- No credential-pattern matches were found in reachable history.
- That commit matched `origin/main`.

### D. GitHub repository security

- Inspected the public repository's reachable commit and file tree.
- No credential-pattern matches or tracked environment/secrets files were found.
- The remote `main` branch matched the audited local commit.

### E. `.gitignore` verification

The root `.gitignore` excludes `.env`, `.env.*`, and
`.streamlit/secrets.toml`, while allowing `.env.example`. It also excludes
Python environments and caches, local database files, generated FAISS indexes,
and the generated project report PDF.

### F. `.env.example` verification

The example contains the required placeholder value for `GROQ_API_KEY` and the
configured `GROQ_MODEL`. It contains no actual Groq key.

### G. Groq API key handling

The application loads dotenv configuration and reads `GROQ_API_KEY` from the
environment in `agent/llm_handler.py`. No hardcoded Groq credential was found.

## Required follow-up

Two Groq credentials were shared in conversation, one before and one after the
initial audit. Neither was found in the repository or saved project files.
At the time of the audit, provider-side revocation was not verified. On
2026-11-27, the owner reported revoking both credentials and generating a new
one. This report is an owner attestation; revocation was not independently
verified. The replacement credential was not provided to or stored in this
repository. If needed, store it only in the local, ignored `.env` file. Do not
commit or publish it.

## Scope and limitations

This was a pattern-based scan of current files, reachable Git history, and the
GitHub repository tree. Pattern-based scanning cannot guarantee detection of
every custom, encoded, or previously unknown credential format. No application
functionality or source files were changed for this audit.
