# Changelog

All notable changes to **Sovereign Agentic Memory (`sam-agent`)** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.1] - 2026-12-28

### Added
- Single source of truth `sam.__version__` and CLI `sam --version` flag.
- Shared `sam/core/time_utils.py` (`resolve_tz`) helper with safe PST/UTC fallbacks.
- GitHub Actions CI workflow (`.github/workflows/tests.yml`) running unit tests on Python 3.10, 3.12, and 3.14.
- `CHANGELOG.md` following Keep a Changelog and SemVer.
- Hygiene tests (`tests/test_v111_hygiene.py`) covering version parity, timezone fallback, CLI `--version`, and `.gitignore` protections.

### Changed
- Deduplicated `_resolve_tz` across `rate_limiter.py`, `embedder.py`, and `web/server.py`.
- Synchronized CLI menu/help headers and `README.md` badges to `v1.1.1`.

### Security
- Hardened `.gitignore` to ignore `.env.*` (except `.env.example`), `build/`, `dist/`, `workspace/`, `data/undo/`, `sam-handoff.xml`, and `repomix-output*`.

## [1.1.0] - 2026-12-27

### Added
- Persistent circuit breaker (`api_model_health`) on `5xx`/network errors with per-model status view.
- Fast Mode (`sam ask`), memory deletion (`sam forget`), local ingestion (`sam ingest`), and Obsidian export (`sam export`).
- `WebPageFetcher` and concise DuckDuckGo query builder for cleaner research grounding.
- Rotating file logging (`data/sam.log`) and anti-jitter ICM Graph Visualizer upgrades (arrows, wrapped labels, zoom/fit, legend).
- Conflict-aware memory curation (`SUPERSEDES` / `CONTRADICTS`) and full-evidence URL whitelisting in `CriticAgent`.

## [1.0.0] - 2026-12-26

### Added
- Initial open-source release: Manager–Worker mini-DAG orchestrator, `RateLimitManager`, durable SQLite WAL `StateManager`, hybrid ICM memory (`Graph + FTS5 + gemini-embedding-2`), `CriticAgent`, Termux-first `rich` CLI, WAL-safe backups, and stdlib Web Dashboard.
