# Changelog

All notable changes to **Sovereign Agentic Memory (`sam-agent`)** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.4.0] - 2027-01-02

### Added
- **Zero-SDK A2A v1.0.0 Discovery & Adaptive Policy Negotiation (`sam/mcp/a2a.py`, schema `v9`):**
  - Added `peer_agents` and `peer_contracts` tables (`PRAGMA user_version = 9`) for persistent SQLite peer reputation and per-task contract logs.
  - Implemented `discover_peer_card()` (`/.well-known/agent-card.json` over `httpx`) treating external Agent Cards strictly as `<untrusted_data>` and quarantining poisoned/injection-flagged cards.
  - Implemented `select_peer_for_task()` ranking peers by verified SQLite `trust_score` and skill tags rather than promotional card prose, plus `negotiate_peer_contract()` & `invoke_peer_task()` blocking sensitive scopes, enforcing `max_chars` / JSON output keys, and tightening bounds on low-trust peers (`< 0.6`) or quarantining below `0.25`.
- **54-Scenario Long-Horizon Memory Eval (`scripts/eval_long_horizon.py`, `tests/test_v24_a2a_and_eval.py`):**
  - Deterministic 0-API-quota benchmark across 6 categories (`direct_fact`, `multihop`, `knowledge_update`, `temporal_recency`, `procedural_recall`, `abstention_adversarial`), scoring `54/54` (`0.0%` abstention false-positive rate, `25.7` avg est tokens, `1140.04 ms` total on Termux Python `3.14`).
- **Daemon Habit Sync (`sam/core/daemon.py`):** Wired `compile_habits()` into the daily dream maintenance cycle.

## [2.3.0] - 2027-01-02

### Added
- **Habit Compiler & Pre-Commit Gating (`sam/skills/distiller.py`, schema `v8`):**
  - Added `compiled_habits` and `rejected_habit_edits` tables (`PRAGMA user_version = 8`) to compile recurring `COMPLETED` `procedural_traces` (`hit_count >= 3`) into typed, parameterized slot workflows (`{file}`, `{symbol}`) while isolating failing, secret-bearing, or poisoned traces.
  - Enforced a deterministic pre-commit validation gate (rejected-edit buffer check, held-out slot synthesis validation, and conflict check against newer `FAILURE` `episodic_lessons`) plus automatic demotion (`drift_count >= 2`).
- **Zero-Token Habit Routing & Orchestrator Bypass (`sam/core/router.py`, `sam/agents/orchestrator.py`):**
  - Added `match_compiled_habit()` and `route_with_habits()` with drift checks and graceful LLM fallback when slots/files mismatch or drift occurs.
  - Wired `Orchestrator` to construct `ExecutionPlan` deterministically from matched habits with `0` `ManagerAgent.create_plan()` LLM calls and record runtime habit outcomes (`tests/test_v23_habit_compiler.py`).

## [2.2.0] - 2027-01-01

### Added
- **Zero-LLM Operational Memory (`sam/memory/zero_extract.py`, `SAM_ZERO_LLM_CURATE`):** Deterministic extractor deriving Python AST symbols, Markdown headings/`[[wikilinks]]`, file paths, backticked identifiers, URLs, and concise takeaways with `0` LLM calls (secret-scrubbed and anti-poisoning aware).
- **Compact Procedural Traces (`procedural_traces`, schema `v7`):** Rule-extracted ordered tool procedures (`<= 290` est tokens, `0` LLM calls) recorded automatically on completed `CoderAgent` runs and injected into matching future coding sessions.
- **Deterministic Evidence Calibration (`calibrate_subgraph`):** Automatically prunes stale `CONTRADICTS` edges eclipsed by `SUPERSEDES` and near-duplicate knowledge notes inside `MemorySubgraph.format_for_prompt()`.
- **Zero-API Ingest CLI (`sam ingest --zero-llm` / `/ingest --zero-llm`):** Skips LLM curator, embedding calls, and API-key checks for completely offline local ingestion.

## [2.1.0] - 2027-01-01

### Added
- **Immutable Raw Experience Ledger (`sam/memory/raw_events.py`, schema `v6`):** Added append-only `raw_events` + `raw_events_fts` (`unicode61 tokenchars '_.-'`) with automatic secret scrubbing, wired into `Orchestrator`, `fast_mode`, and `ingest_directory` so original details survive even when ICM curation skips or summarizes aggressively.
- **Raw Log Inspection (`sam raw [query]` / `/raw`):** Zero-quota CLI and interactive search over immutable raw logs, plus automatic `raw_events` fallback in `fast_mode` when ICM knowledge notes are absent.
- **Budget-Aware Concise Recall (`ICMStore.format_for_prompt(..., concise=True)`):** Cuts Fast Mode graph prompt overhead from `63.3` to `29.7` avg estimated tokens (`~53%` reduction) while preserving `9/9` hits in `scripts/eval_memory_ab.py`.

## [2.0.2] - 2026-12-30

### Fixed
- **Hybrid Retrieval Temporal Filter (`sam/memory/icm_store.py`):** Added `AND r.invalid_at IS NULL` when expanding 1-hop neighbors from vector-matched extra seeds so superseded edges stay hidden.
- **Auto-QA Ruff `S108` Cleanliness (`tests/test_mcp_client.py`):** Replaced dummy `/tmp/syn-os` literal with `/custom/syn-os` in env sanitization test.

### Added
- **Offline Memory A/B Eval (`scripts/eval_memory_ab.py`):** Zero-quota isolated benchmark comparing raw FTS5 (`search_knowledge`) vs 2-hop graph (`retrieve_subgraph`) with honest token trade-offs.

### Changed
- Removed obsolete local scratch demo scripts (`coba_fitur_keren.py`, `coba_syn.py`) and synchronized `README.md` version badge to `2.0.2`.
- Bumped package version to `2.0.2` in `sam/__init__.py` and `pyproject.toml`.

## [2.0.1] - 2026-12-30

### Fixed
- **Build Mode Step Efficiency & `--resume` Budget (`sam/agents/coder.py`):** Added line counts to the initial workspace file listing, instructed `CoderAgent` to skip redundant `list_files`, `outline_file` on small files (`<= 80` lines), and duplicate `run_check` calls, and extended the step budget when resuming `MAX_STEPS` sessions.
- **Memory-Only Planning Hint (`sam/agents/manager.py`):** Guided `ManagerAgent` to prefer `writer`/`summarizer` over `researcher` web search when the goal explicitly asks about stored memory.

### Changed
- Bumped package version to `2.0.1` in `sam/__init__.py` and `pyproject.toml`.

## [2.0.0] - 2026-12-30

### Added
- **Termux <-> VPS Hub-Spoke Sync (`sam/core/sync.py`, `sam sync`, `sam brief`):** Token-authenticated bundle push/pull over HTTP (`GET /api/sync/bundle`, `POST /api/control/sync`) plus a zero-LLM Morning Brief summary.
- **Memory-to-Skill Distillation (`sam/skills/distiller.py`):** Automatically proposes draft `SKILL.md` files from repeated episodic patterns (`hit_count >= 3`) during daily daemon maintenance without auto-activating untrusted skills.
- **Adaptive Strategy Selection (`ManagerAgent.recommend_strategy`):** Chooses `fast`, `parallel_dag`, or `sequential` execution based on live remaining quota and prompt complexity.
- **Telemetry Endpoint (`GET /api/traces`):** Exposes local trace summary metrics on the Web Dashboard.

### Changed
- Bumped package version to `2.0.0` in `sam/__init__.py` and `pyproject.toml`.

## [1.9.0] - 2026-12-30

### Added
- **Multi-Workspace Profiles (`sam/core/profiles.py`, `sam profile`, `--profile`):** Isolate databases and workspaces across named profiles (`default`, `work`, `personal`) while keeping `default` backwards-compatible.
- **Opt-In Lifecycle Hooks (`sam/core/hooks.py`):** Execute `.sam/hooks.json` (`post_edit`, `on_task_done`) safely with `shell=False` and sanitized environment variables, wired into `CoderAgent`.
- **Declarative Pure-Python Plugins (`sam/tools/plugins.py`, `sam plugins`):** AST-based zero-execution plugin discovery for `plugins/*.py` (`PLUGIN_META`) with explicit `run(args)` invocation.
- **Active Memory Write (`CoderAgent`):** Added `remember` action so `CoderAgent` can persist key discoveries into ICM mid-loop.

### Changed
- Bumped package version to `1.9.0` in `sam/__init__.py` and `pyproject.toml`.

## [1.8.0] - 2026-12-30

### Added
- **Contrastive Episodic Memory (`sam/memory/episodic.py`, `PRAGMA user_version = 5`):** Automatically records compact failure/revision lessons from `Orchestrator` and `CriticAgent`, injecting relevant past lessons into `Orchestrator` and `CoderAgent` prompts.
- **Multi-Turn Working Memory (`sam/agents/fast_mode.py`, `/clear`):** Interactive Fast Mode now retains the last 4–6 conversation turns (bounded for low-TPM models) with `/clear` to reset context.
- **Active Recall Tracking (`sam/memory/icm_store.py`):** Updates `recall_count` and `last_recalled_at` on retrieved entities and knowledge notes.
- **Read-Only Data Inspector (`sam/tools/data_inspector.py`):** Pure-Python `PRAGMA query_only = ON` SQLite and CSV inspector with secret scrubbing and `<untrusted_data>` wrapping.

### Changed
- Bumped package version to `1.8.0` in `sam/__init__.py` and `pyproject.toml`.

## [1.7.1] - 2026-12-30

### Fixed
- **Interactive `/ask` & `/run` Guard (`sam/cli/main.py`):** Typing `/ask` without arguments now prompts for a question instead of falling through to Deep task creation; `/run` without arguments displays usage.
- **Unknown Slash-Command Guard:** Unrecognized `/commands` now print an error hint instead of creating unintended tasks and spending API quota.

### Changed
- **Automatic Offline Routing in Interactive Mode:** Connected `route_goal_offline()` so casual greetings and short questions automatically use single-call Fast Mode without creating task records, while coding prompts show a clear `/code` / `/ask` / `/run` tip.

## [1.7.0] - 2026-12-30

### Added
- **Trace Ledger (`sam/core/tracer.py`, `sam trace`):** Added `trace_events` table (`PRAGMA user_version = 4`) wired into `RateLimitManager` to track latency, token counts, cache hit rate, rate-limit events, and secret-scrubbed error previews locally.
- **Eval Harness (`sam/core/eval_harness.py`, `sam eval [--live-smoke]`):** Added deterministic 0-quota logic evaluations (code-token recall, `SUPERSEDES` temporal invalidation, anti-poisoning trust downgrade, bilingual router, sandbox security, and RRF fusion) plus an optional 1-call live JSON smoke check.
- **Portable Bundles (`sam/core/bundle.py`, `sam bundle export|import`):** Added compressed `.sam-bundle` archives with SHA-256 checksum verification containing a WAL-safe DB snapshot and optional local `skills/` (excluding `.env` files).
- **Narrowing-Only Security Context (`sam/core/security.py`):** Added immutable `SecurityContext` ensuring delegated contexts can only tighten permissions (`auto-edit` -> `safe` -> `plan`).

### Changed
- Bumped package version to `1.7.0` in `sam/__init__.py` and `pyproject.toml`.

## [1.6.2] - 2026-12-30

### Added
- **Build Session Management (`sam code --list-sessions`, `--delete-session`, `/sessions`):** Added `list_build_sessions()` and `delete_build_session()` in `sam/agents/coder.py` with full CLI parity.
- **Task Cancellation (`sam cancel`, `/cancel`):** Cancel pending or paused tasks cleanly without deleting task history.
- **Undo Snapshot Inspection (`sam undo --list`, `/undo --list`):** List stored rollback batches and affected files before reverting.
- **Skill Deletion (`sam skills --delete <name>`, `/skills --delete <name>`):** Remove local learned skills directly from the CLI.
- **Recent Notes Listing (`sam memory`):** Displays recent active knowledge notes with their `knw_*` IDs so `sam forget <id>` is directly actionable.

### Changed
- **Configuration Discovery (`.env.example`):** Documented `SAM_THEME` and optional `SAM_WEB_TOKEN`.
- **Actionable Empty-State Hints:** Added short usage examples when no scheduled jobs or build sessions exist yet.

## [1.6.1] - 2026-12-30

### Added
- **CLI Theme Support (`SAM_THEME=amber|sage|system` & `/theme`):** Added three selectable terminal color palettes (`amber`, `sage`, and `system`) with runtime switching inside the interactive prompt.
- **Interactive `/schedule` & `/learn` Commands:** Added direct interactive handlers for managing scheduled jobs/reminders and converting completed tasks into local `SKILL.md` files.
- **Task Deletion (`sam delete`, `/delete`):** Added `StateManager.delete_task()` (cascading subtasks and execution logs while preserving ICM memory) and `StateManager.delete_terminal_tasks()` via `--done`.

### Changed
- **Refined Interactive CLI Layout (`sam/cli/main.py`, `sam/core/i18n.py`):** Simplified startup chrome with lightweight horizontal rules, introduced a mode-aware prompt (`plan >` / `safe >` / `auto >`), and tightened bilingual (`en`/`id`) status messages.
- **Dedicated `/help` View:** Separated `/help` from `/menu` so `/help` displays the complete grouped command reference (`agent`, `build`, `memory`, `system`) while `/menu` remains a compact quick-action overview.

## [1.6.0] - 2026-12-29

### Added
- **Scheduler & Prospective Memory (`sam/core/scheduler.py`, `sam schedule`):** SQLite `scheduled_jobs` table (`PRAGMA user_version = 3`) supporting recurring workflows (`dream`, `backup`, `ingest`, `goal`) and one-shot reminders executed automatically by `sam daemon`.
- **Bounded Parallel DAG (`sam/agents/orchestrator.py`):** Runs up to 2 independent ready subtasks concurrently via `asyncio.Semaphore(2)` while preserving durable SQLite checkpoints.
- **Skill Synthesizer (`sam/skills/learner.py`, `sam learn <task_id>`):** Converts completed tasks into valid, secret-scrubbed local `SKILL.md` files with zero extra API quota.
- **Token-Authenticated Web Control (`sam/web/server.py`, `SAM_WEB_TOKEN`):** Adds Bearer-token + `Host`/`Origin`-guarded `POST /api/control/dream`, `/api/control/backup`, and `/api/control/schedule` endpoints (disabled / read-only by default when unset).

### Changed
- Bumped package version to `1.6.0` in `sam/__init__.py` and `pyproject.toml`.

## [1.5.0] - 2026-12-29

### Added
- **Schema Migration v2 (`sam/core/migrations.py`):** Added `rationale` column on `icm_knowledge`, code-aware FTS5 tokenizer (`unicode61 tokenchars '_.-'`), and `build_sessions` table.
- **Precision Hybrid Retrieval (`sam/memory/icm_store.py`):** Reciprocal Rank Fusion (`k=60`) combining FTS5 (`topic` weighted 2x over `content`) and vector cosine similarity, soft-archive filtering (`archived_at IS NULL`), and `>3000` vector pre-filter.
- **Temporal Memory & Rationale (`sam/memory/icm_store.py`, `sam/memory/curator.py`):** Populates `valid_from`/`invalid_at` on `SUPERSEDES` edges, hides expired relations during recall, and stores optional ADR `rationale`.
- **Resumable Coding Sessions & `/steer` (`sam/agents/coder.py`, `sam/cli/main.py`):** Checkpoints Build Mode steps into `build_sessions`, adds `sam code --resume [session_id]`, and interactive `/steer <session_id|latest> <note>`.
- **Git-Aware Context & Contract Guard (`sam/tools/git_tools.py`, `sam/agents/coder.py`):** Read-only `shell=False` git status/diff/log context injection and cross-step `outline_file` signature-change warning on patches.
- **Offline Complexity Router (`sam/core/router.py`):** Zero-token heuristic classifier routing prompts to `code`, `deep`, or `fast`.

### Changed
- Bumped package version to `1.5.0` in `sam/__init__.py` and `pyproject.toml`.

## [1.4.0] - 2026-12-29

### Added
- **Schema Migrations (`sam/core/migrations.py`):** Idempotent `PRAGMA user_version` migrations adding `source_trust`, `source_kind`, `recall_count`, `last_recalled_at`, `archived_at`, `valid_from`/`invalid_at`, `content_hash`, `ingested_files`, and `dream_logs`.
- **Memory Dream Hygiene (`sam dream [--dry-run] [--undo]` / `sam/memory/dream.py`):** Deterministic 0-LLM sleep-time cycle pruning expired `llm_cache` and old terminal logs, deduplicating exact knowledge notes, decaying stale non-manual entities, soft-archiving low-confidence items, and supporting full rollback via `dream_logs`.
- **Memory Trust & Anti-Poisoning Sanitizer (`sam/memory/sanitizer.py`):** Fast regex poisoning scanner wired into `MemoryCurator` to downgrade suspicious notes (`manual > build > local_file > mcp > web`) without destroying legitimate memories.
- **Structure-Aware Chunked Ingestion & Obsidian `[[wikilinks]]` (`sam/memory/chunker.py`, `sam/memory/ingest.py`):** Heading/code-fence chunking for large files (up to 500 KB) within low-TPM budgets, SHA-256 skip-unchanged tracking, and zero-LLM `[[wikilinks]]` graph sync.
- **24/7 Companion Daemon (`sam daemon [--with-web] [--wake-lock] [--once]` / `sam/core/daemon.py`):** Atomic `inbox/` -> `processing/` -> `processed/`|`failed/` loop, `WAITING_QUOTA` auto-resume, once-per-day dream execution, optional `termux-wake-lock`, and optional embedded Web Dashboard.
- **Pure-Python `MCPClient` (`sam/mcp/client.py`):** Zero-dependency JSON-RPC 2.0 `stdio` client with TPM-safe Output Sieve (secret redaction, truncation, `<untrusted_data>` wrapping), verified end-to-end against `sam mcp serve`.

### Changed
- Bumped package version to `1.4.0` in `sam/__init__.py` and `pyproject.toml`.

## [1.3.2] - 2026-12-28

### Fixed
- **Rich Bracket Stripping in `sam memory` (`sam/cli/main.py`):** Wrapped `MemorySubgraph` output in `rich.text.Text` and escaped query titles so bracketed entity names like `[jsonl_stream.py]` are never stripped as Rich style tags.
- **Workspace Root Test Discovery in `sam verify` (`sam/cli/main.py`):** Discovers both root `test_*.py` files and `tests/` subdirectories cleanly without skipping root tests when an unrelated `tests/` directory exists.
- **Honest `MAX_STEPS` Status & Error Visibility (`sam/agents/coder.py`):** Returns `MAX_STEPS` (yellow) instead of `COMPLETED` when `CoderAgent` hits its step limit without calling `finish`, and prints concise `tool_error(...)` reasons in the live meter.

### Changed
- Added prompt rules in `sam/agents/coder.py` forbidding redundant `read_file` right after `write_file` and skipping `unittest` on pure markdown/text tasks.
- Bumped package version to `1.3.2` in `sam/__init__.py` and `pyproject.toml`.

## [1.3.1] - 2026-12-28

### Fixed
- **Interactive `CoderWorker` Approvals (`sam/cli/main.py`):** Passed `build_approval_callback` into `build_sam_runtime()` for `sam run` without `--yes` (fixing blocked `write_file` actions inside `CoderWorker`) and paused active Rich spinners during `Y/N` prompts.
- **1x `Ctrl+C` Graceful Cancellation (`sam/cli/main.py`):** Added `_sigint_graceful_cancel()` so the first `Ctrl+C` immediately cancels active async requests with a clear Rich status message (returning cleanly to `sam>` in interactive mode or exiting with progress saved in SQLite).
- **Rich Markup & Loop Resilience (`sam/cli/main.py`):** Escaped filenames in diff panel titles and added per-command `try/except` error boundaries in `_run_interactive()`.
- **Fast Workspace Listing (`sam/tools/workspace.py`):** Replaced `rglob("*")` with `os.walk` directory pruning so `.git`, `.venv`, `node_modules`, and `data` are skipped immediately.

### Added
- **Interactive Status Strip (`sam/cli/main.py`):** Compact Brain/Hands quota, ICM stats, and Build Mode summary shown on CLI startup and `/help`.
- **Web Dashboard Quota Parity (`sam/web/server.py`, `sam/web/static/index.html`):** Added `COOLDOWN` health badges (`api_model_health`) and the `EMBEDDING` quota progress bar to match `sam quota`.

### Changed
- Reinforced `patch_file`-first instruction for small edits in `sam/agents/coder.py`.
- Bumped package version to `1.3.1` in `sam/__init__.py` and `pyproject.toml`.

## [1.3.0] - 2026-12-28

### Added
- **Build Mode (`sam code` / `sam/agents/coder.py`):** Workspace-locked minimal ReAct coding loop with live step/time/token/RPD meter, 3 permission modes (`plan`, `safe`, `auto-edit`), automatic `py_compile` self-check/self-fix, and `CoderWorker` integration inside `ManagerAgent` DAGs.
- **Workspace Sandbox & Stack `/undo` (`sam/tools/workspace.py`):** Strict path-traversal and secret-file guardrails, `<untrusted_data>` prompt-injection boundary, zero-dependency Python `ast` symbol outliner, colored unified diff preview, auto-loading of local `SAM.md`/`AGENTS.md`, and multi-batch rollback via `sam undo` / `/undo` stored under `data/undo/`.
- **Zero-Quota Coding Shortcuts (`sam verify`, `/verify`, `/doctor`):** Instant syntax/unittest verification without spending LLM quota, plus automatic zero-quota build takeaways saved to ICM (opt-out via `--no-remember`).
- **Termux Notification Hook (`sam/core/notify.py`):** Optional zero-crash `termux-notification` alerts on task completion or quota pauses.

### Changed
- Bumped package version to `1.3.0` in `sam/__init__.py` and `pyproject.toml`.
- Added `BUILD_MODEL_TIER`, `BUILD_DEFAULT_MODE`, `BUILD_MAX_STEPS`, `BUILD_WORKSPACE_DIR`, and `TERMUX_NOTIFY` settings in `sam/config.py` and `.env.example`.

## [1.2.0] - 2026-12-28

### Added
- **Multi-Provider Support (`sam/core/openai_compat_client.py`):** Zero-dependency OpenAI-compatible HTTP client supporting `groq:`, `openrouter:`, `openai:`, and `ollama:` model prefixes with cross-provider fallback inside `RateLimitManager`, plus `<think>` tag stripping and Gemini-optional startup.
- **Agent Skills (`sam/skills/`):** Pure-Python `agentskills.io` `SKILL.md` loader with 3-stage progressive disclosure (0 extra tokens when no skill matches), CLI inspection (`sam skills [name]` / `/skills`), and automatic low-token activation in `sam ask`.
- **Pure-Python MCP Server (`sam mcp serve`):** Zero-dependency stdlib JSON-RPC 2.0 `stdio` server exposing `icm_search`, `icm_remember` (with optional graph entities/relations), `icm_list_entities`, `icm_stats`, and `icm_forget` for Claude Code, OpenCode, Cursor, and VS Code.
- **Diagnostics & Setup Helper (`sam doctor`):** Zero-quota checks for Python, SQLite FTS5, `readline`, providers, DB integrity, model cooldowns, and local skills, plus `sam doctor --mcp-config` copy-paste JSON generator.
- **Secret Scrubber (`sam/core/secret_scrubber.py`):** Automatically redacts API keys and bearer tokens before persisting to `data/sam.log`, `llm_cache`, `api_model_health`, and ICM memory.
- **Auto-Release Workflow (`.github/workflows/release.yml`):** Automatically verifies the full test suite and publishes GitHub Releases from `CHANGELOG.md` on `v*.*.*` tags.

### Changed
- Bumped package version to `1.2.0` in `sam/__init__.py` and `pyproject.toml`.
- Documented optional multi-provider keys in `.env.example` and MCP integration in `README.md`.

### Security
- Wrapped recalled MCP memory inside `<icm_memory_data>` tags to signal host agents to treat memory strictly as reference data, not instructions.
- Scrubbed secrets at log, cache, health-error, and ICM persistence boundaries.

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
