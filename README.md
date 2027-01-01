<div align="center">

# Sovereign Agentic Memory (SAM)

**A lightweight autonomous multi-agent & coding agent with permanent SQLite semantic graph memory.**

Pure Python • Free-tier friendly • Runs on Android Termux & 512 MB RAM servers.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://github.com/ipulee/sam-agent/actions/workflows/tests.yml/badge.svg)
![Version](https://img.shields.io/badge/version-2.2.0-cyan)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![RAM: ~25-60MB](https://img.shields.io/badge/RAM-~25--60MB-brightgreen)

[Quick Start](#quick-start) • [Features](#features) • [Commands](#cli-commands) • [Web Dashboard](#web-dashboard) • [MCP Integration](#use-sam-memory-in-claude-code--opencode--cursor)

</div>

---

## Why SAM?

Most agent frameworks are heavy, eat API quota fast, and forget everything when you close the terminal. **SAM** takes the opposite approach:

- **Ultra-lightweight (~25–60 MB RAM):** Pure Python only (`httpx`, `python-dotenv`, `rich`, `beautifulsoup4` + stdlib). No PyTorch, NumPy, FAISS, ChromaDB, Docker, or Node build steps.
- **Built for Free-Tier APIs:** Smart rate limiting, caching, circuit breaker, and automatic fallback across Gemini, Gemma 4, Groq, OpenRouter, OpenAI-compatible APIs, and local Ollama.
- **Memory That Actually Stays With You:** Stores facts, entity relationships, and vectors inside a single portable SQLite file (`data/sam.db`) that you can back up or move between Termux and a VPS.
- **Safe & Resumable:** Checkpoints every task and coding session in SQLite. If your phone closes or daily quota runs out, SAM pauses cleanly and resumes right where it left off.

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/ipulee/sam-agent.git
cd sam-agent
python -m venv .venv      # optional on Termux
source .venv/bin/activate
pip install -e .          # or: pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
nano .env
```

Set your free Google AI Studio key in `GEMINI_API_KEY` (or configure `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_COMPAT_BASE_URL`, or local `ollama:` models).

> **Free-tier tip:** Gemini quotas are counted **per Google Cloud Project**, not per API key. Avoid `gemini-2.5-flash-lite` on new projects. The default `.env.example` already uses active free-tier defaults (`gemini-3.5-flash-lite` + `gemma-4-26b-a4b-it`).

### 3. Verify & Launch

```bash
python -m sam doctor      # zero-quota environment check
python -m sam             # open interactive CLI
```

In the interactive CLI, use the quick menu (`1`–`9`, `c`, `0`), type `/command`, or just enter a goal directly.

### Try It Out

```bash
# Quick 1-call question backed by long-term memory
python -m sam ask "What did we decide about SQLite backups?"

# Multi-step research & synthesis (Manager -> Workers -> Critic -> Memory)
python -m sam run "Compare SQLite WAL vs rollback journal for Termux"

# Workspace-locked coding agent with diffs and instant undo
python -m sam code "Add a small CSV helper and unit tests" --mode safe

# Resume the latest paused or unfinished coding session
python -m sam code --resume

# Search your 2-hop semantic knowledge graph
python -m sam memory "SQLite"
```

---

## Features

- **Manager–Worker Orchestration:** Breaks complex goals into dependency-aware subtasks (`researcher`, `summarizer`, `writer`, `coder`), verifies drafts with `CriticAgent`, and saves takeaways automatically.
- **Armored `RateLimitManager`:** Single gateway with sliding-window RPM/TPM limits, persistent daily RPD ledger, SHA-256 caching, fail-fast daily `429` handling, persistent circuit breaker, and cross-provider fallback.
- **Hybrid ICM Semantic Memory:**
  - Combines **SQLite FTS5** (code-friendly tokenizer keeping `_`, `.`, `-`; `topic` weighted 2x over `content`), **768d `float32` vectors** (`gemini-embedding-2`), and **2-hop graph traversal** fused via **Reciprocal Rank Fusion (`k=60`)**.
  - Automatic `>3000` vector pre-filter, soft-archive filtering, temporal `valid_from`/`invalid_at` tracking on `SUPERSEDES`, and optional decision `rationale` (ADR) notes.
  - Trust tiers (`manual > build > local_file > mcp > web`), regex anti-poisoning sanitizer, secret scrubbing, and reversible 0-LLM hygiene (`sam dream --dry-run` / `--undo`).
- **Build Mode (`sam code`):**
  - Workspace-locked sandbox with `plan`, `safe`, and `auto-edit` modes, colored unified diffs, Python `ast` symbol outlines, read-only git context (`status`/`diff`/`log`), and cross-step signature contract guard.
  - Resumable sessions (`build_sessions`), mid-loop `/steer`, auto `py_compile`, loop/proof guards, multi-step `sam undo` rollback, and zero-quota `sam verify`.
- **Automation, Skills & MCP:**
  - Chunked document ingestion (`sam ingest`) with SHA-256 dedup and zero-LLM Obsidian `[[wikilinks]]` sync.
  - Lightweight 24/7 companion (`sam daemon --with-web --wake-lock`) for auto-resume, atomic inbox ingestion, and daily memory cleanup.
  - `SKILL.md` progressive-disclosure loader (`sam skills`), zero-dependency MCP `stdio` server (`sam mcp serve`), and pure-Python `MCPStdioClient`.
- **Bilingual CLI (`en` / `id`):** Set `SAM_LANG=en` (default) or `SAM_LANG=id` in `.env`. Graceful `1x Ctrl+C` cancellation keeps progress safe in SQLite.

---

## Architecture

```mermaid
flowchart TD
    U["User Goal / CLI / Daemon"] --> O["Orchestrator"]
    O <-->|"Hybrid RRF + 2-hop Recall"| M[("ICM Memory (SQLite)<br/>Entities • Relations • FTS5 • Vectors")]
    O --> MG["ManagerAgent<br/>(brain tier)"]
    MG -->|"DAG Subtasks"| W["Workers<br/>Researcher • Summarizer • Writer • Coder"]
    W -->|"Evidence"| MG
    MG -->|"Final Draft"| C["CriticAgent<br/>(hands tier)"]
    C -->|"Verified Facts"| CUR["MemoryCurator"]
    CUR -->|"Auto-Curate"| M
    MG -.-> RL
    W -.-> RL
    C -.-> RL
    CUR -.-> RL
    RL["RateLimitManager<br/>RPM/TPM • RPD • Cache • Circuit Breaker • Fallback"]
    RL --> G["Gemini / Gemma 4 REST • Groq • OpenRouter • Ollama<br/>+ DuckDuckGo HTML Search"]
```

---

## CLI Commands

### Agent
| Command | Description |
| :--- | :--- |
| `python -m sam` | Launch interactive CLI (quick menu + `readline` history) |
| `python -m sam run "<goal>" [--yes]` | Run a deep multi-agent goal (`--yes` skips approval gate) |
| `python -m sam ask "<question>"` | Fast 1-call answer grounded in hybrid ICM memory |
| `python -m sam tasks` | List recorded tasks and progress |
| `python -m sam resume [task_id] [--yes]` | Resume interrupted or `WAITING_QUOTA` task(s) |
| `python -m sam show <task_id>` | Inspect task plan, subtasks, logs, and final output |
| `python -m sam cancel <task_id>` | Cancel a pending or paused task without deleting it |
| `python -m sam delete <task_id\|--done> [--yes]` | Delete one task or clear all finished tasks |

### Build
| Command | Description |
| :--- | :--- |
| `python -m sam code "<task>" [--dir D] [--mode M] [--resume [ID]]` | Run or resume Build Mode coding loop (`plan` / `safe` / `auto-edit`) |
| `python -m sam undo [--dir D]` | Roll back the latest Build Mode edit batch |
| `python -m sam verify [file] [--dir D]` | Run zero-quota `py_compile` / `unittest` check |

*(Inside interactive CLI, use `/steer <session_id|latest> <note>` to guide a coding session mid-loop.)*

### Memory
| Command | Description |
| :--- | :--- |
| `python -m sam memory [query]` | Show ICM stats, top entities, or 2-hop hybrid search |
| `python -m sam raw [query]` | Search or inspect immutable raw event logs (`raw_events`) |
| `python -m sam ingest [dir] [--keep] [--zero-llm]` | Chunk and ingest `.md`/`.txt`/`.py`/`.json`/`.csv` from `inbox/` (`--zero-llm` = 0 API calls) |
| `python -m sam export [dir]` | Export ICM graph as an Obsidian Markdown vault |
| `python -m sam backfill [--limit N]` | Generate `gemini-embedding-2` vectors for legacy entries |
| `python -m sam dream [--dry-run] [--undo]` | Run 0-LLM memory hygiene (cache GC, dedup, decay, soft-archive) |
| `python -m sam forget <name\|id>` | Delete one entity/note, its relations, and vector |
| `python -m sam forget --all [--yes]` | Reset all ICM memory (keeps tasks & quota) |

### System
| Command | Description |
| :--- | :--- |
| `python -m sam daemon [--with-web] [--wake-lock] [--once]` | Run 24/7 companion loop (auto-resume, inbox, daily dream) |
| `python -m sam web [--host H] [--port P]` | Start local Web Dashboard (`http://127.0.0.1:8765`) |
| `python -m sam quota` | View daily quota and per-model circuit breaker health |
| `python -m sam backup [dir]` | Create a WAL-safe online SQLite backup |
| `python -m sam schedule [list\|add\|pause\|resume\|delete]` | Manage scheduled workflows & reminders |
| `python -m sam learn <task_id> [--name slug]` | Turn a completed task into a local `SKILL.md` |
| `python -m sam skills [name]` | List or inspect local Agent Skills (`SKILL.md`) |
| `python -m sam mcp serve` | Run pure-Python MCP `stdio` memory server |
| `python -m sam synos status\|query\|scan` | Optional Zero-Bash sandbox bridge to `syn-os` (`SYNOS_PATH`) |
| `python -m sam eval [--live-smoke]` | Run offline logic evals (+ optional 1-call live check) |
| `python -m sam trace [--limit N]` | View local LLM latency, token, and cache hit summary |
| `python -m sam sync push\|pull <url>` | Sync `.sam-bundle` with a remote SAM hub (`SAM_WEB_TOKEN`) |
| `python -m sam brief` | Show concise Morning Brief of recent tasks & memory |
| `python -m sam bundle export\|import` | Create or restore a verified `.sam-bundle` archive |
| `python -m sam profile [list\|create\|use\|delete]` | Manage isolated workspace profiles (`--profile <name>`) |
| `python -m sam plugins` | List declarative pure-Python plugins in `plugins/` |
| `python -m sam doctor [--mcp-config]` | Run zero-quota diagnostics or print MCP client JSON |

---

## Web Dashboard

```bash
python -m sam web
```

Open **`http://127.0.0.1:8765`** to explore your **ICM semantic graph** (cooled zero-jitter Canvas layout, arrowheads, drag/pan/zoom, tap-to-inspect), monitor **Tasks**, run **2-hop Memory Search**, and inspect **Per-Model Quota & Cooldowns**. Read-only and bound to `127.0.0.1` by default.

---

## Use SAM Memory in Claude Code / OpenCode / Cursor

Generate a ready-to-paste MCP `stdio` config (zero extra dependencies, zero API quota):

```bash
python -m sam doctor --mcp-config
```

Paste the JSON output into your MCP client's `mcpServers` config to expose `icm_search`, `icm_remember`, `icm_list_entities`, `icm_stats`, and `icm_forget` with automatic secret redaction.

---

## Optional: Zero-Bash `syn-os` Sandbox Bridge

SAM can delegate untrusted code inspection to a [syn-os](https://github.com/ipulee/syn-os) checkout running as a pure-Python MCP server — no raw bash, no host writes:

```bash
python -m sam synos status                  # check syn-os availability & core tools
python -m sam synos query ./my-project      # import a folder into SynFS + AST MEM_QUERY
python -m sam synos scan "untrusted text"   # sanitize + injection/secret-leak scan
```

Point `SYNOS_PATH` (or pass `--path`) at your `syn-os` repository. Use `--profile all` to expose the full tool set instead of the default `core` profile.

---

## Development & Tests

Run the full mocked test suite (zero live API calls):

```bash
python -m unittest discover -s tests -v
```

### Offline Memory A/B Eval (FTS5 vs 2-Hop Graph vs Concise)
Run `python scripts/eval_memory_ab.py` on an isolated temporary SQLite DB (0 API quota). Termux Python 3.14.11 snapshot:
```text
FTS5 hits     : 3/9 (avg  9.8 tok est) — 3/3 on direct notes (~22 tok/hit)
Graph2H       : 9/9 (avg 63.3 tok est) — full graph + entity descriptions + evidence
Graph2H(conc) : 9/9 (avg 29.7 tok est) — budget-aware concise mode (~53% fewer tokens)
```
*Honest caveat:* this small fixture stores 6/9 multi-hop and trap cases as graph entities/relations rather than `icm_knowledge` notes, and token counts use `ceil(len/4)`. The real trade-off is clear: raw FTS5 is cheaper for direct keyword lookups, while 2-hop graph trades extra prompt tokens for indirect traversal and temporal `SUPERSEDES` tracking.

---

## Security & Privacy

- Never commit `.env`, `data/`, `backups/`, `exports/`, `inbox/`, or `workspace/`.
- Move your memory between devices (e.g., Termux → VPS) using a snapshot created by `python -m sam backup`, **not** through Git.

## License

Licensed under the [MIT License](LICENSE) — © 2026 Ipulee.
