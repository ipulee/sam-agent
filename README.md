# Sovereign Agentic Memory (SAM)

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://github.com/ipulee/sam-agent/actions/workflows/tests.yml/badge.svg)
![Version](https://img.shields.io/badge/version-1.5.0-cyan)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![RAM: ~25-60MB](https://img.shields.io/badge/RAM-~25--60MB-brightgreen)

**Sovereign Agentic Memory (SAM)** is an ultra-lightweight, autonomous multi-agent orchestrator with long-term **semantic graph memory (ICM)** built on **SQLite (WAL + FTS5 + pure-Python `float32` vectors)**.

Built specifically to run smoothly on **free-tier Gemini / Gemma 4 APIs** and low-resource devices like **Termux (Android)** and **512 MB RAM containers/VPS** — with zero heavy native dependencies (no PyTorch, NumPy, FAISS, ChromaDB, or Node build steps).

---

## Key Features

- **Manager–Worker Orchestration (Mini-DAG):**
  `ManagerAgent` decomposes complex goals into dependency-aware subtasks (`researcher`, `summarizer`, `writer`, `coder`) and synthesizes the final response.
- **Armored Free-Tier `RateLimitManager`:**
  - Single-door gateway enforcing sliding-window **RPM & TPM** limits.
  - Persistent daily **RPD** tracking per tier and per model in SQLite.
  - **Fail-fast daily `429` detection** + automatic **multi-model fallback chain** (e.g., `gemini-3.5-flash-lite` → `gemini-3.8-flash` → `gemma-4-31b-it`).
  - Automatic Gemma 4 `"thought": true` filtering, deprecated `temperature` omission for newer Gemini models, and conservative 14K TPM cap on Gemma 4.
  - SHA-256 SQLite prompt caching to avoid wasting quota on repeated calls.
- **Durable `StateManager` (Crash & Quota Safe):**
  Every subtask is checkpointed in SQLite WAL mode. If Termux closes or daily quota runs out mid-task, SAM parks cleanly in `WAITING_QUOTA` and resumes right where it stopped.
- **Hybrid ICM Semantic Memory:**
  Distills completed tasks into deduplicated **entities**, directed **relations**, and **knowledge notes** indexed with:
  1. **SQLite FTS5** (keyword BM25 search)
  2. **`gemini-embedding-2` vectors** (pure-Python `struct` + `math` cosine similarity, 768 dims ≈ 3 KB/item, automatic fallback if offline)
  3. **2-hop graph traversal** feeding relevant memory back to the Manager before planning.
- **Single-Call `CriticAgent`:**
  Checks synthesized drafts against worker evidence for fabricated facts or invented URLs before saving to permanent memory.
- **Termux-First CLI + Zero-Dependency Web Dashboard:**
  - Interactive `rich` CLI with `readline` arrow-key/history support, numbered quick menu for mobile keyboards, Markdown output, spinners, and narrow-screen cards.
  - Read-only local web dashboard (`python -m sam web`) powered by stdlib `ThreadingHTTPServer` and an interactive, cooled (zero-jitter) HTML5 Canvas **ICM Graph Visualizer**.
- **Build Mode ("Claude Code on Phone" — `sam code`):**
  Workspace-locked coding agent with `plan` / `safe` / `auto-edit` modes, colored unified diffs, Python `ast` symbol outlines (saving 70%+ input tokens), live token/quota meter, `py_compile` self-check, instant multi-step `sam undo` rollback, and zero-quota `sam verify`.
- **WAL-Safe Online Backups:**
  Consistent snapshots using SQLite's native `backup()` API with automatic retention pruning.

---

## Architecture Overview

```mermaid
flowchart TD
    U["User Goal (CLI / Resume)"] --> O["Orchestrator"]
    O <-->|"2-hop Hybrid Recall"| M[("ICM Memory (SQLite)<br/>Entities • Relations • FTS5 • Vectors")]
    O --> MG["ManagerAgent<br/>(brain tier)"]
    MG -->|"DAG Subtasks"| W["Workers (hands/brain tiers)<br/>Researcher • Summarizer • Writer • Coder"]
    W -->|"Evidence"| MG
    MG -->|"Final Draft"| C["CriticAgent<br/>(hands tier)"]
    C -->|"Verified Facts"| CUR["MemoryCurator"]
    CUR -->|"Auto-Curate"| M
    MG -.-> RL
    W -.-> RL
    C -.-> RL
    CUR -.-> RL
    RL["RateLimitManager<br/>RPM/TPM • Persistent RPD • Cache • Fallback Chain"]
    RL --> G["Gemini / Gemma 4 REST (httpx)<br/>+ DuckDuckGo HTML Search (free)"]
```

---

## Quick Start (Termux Android & Linux)

### 1. Clone & Install

```bash
git clone https://github.com/ipulee/sam-agent.git
cd sam-agent
python -m venv .venv   # optional on Termux
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure `.env`

```bash
cp .env.example .env
nano .env
```

Set your free Google AI Studio API key in `GEMINI_API_KEY`.

> **Important Free-Tier Notes:**
> - Quotas are enforced **per Google Cloud Project**, not per API key.
> - Do **not** use `gemini-2.5-flash-lite` on new projects (restricted to prior 2.5 users).
> - Default configuration pairs **`gemini-3.5-flash-lite`** (`brain`, 500 RPD / 250K TPM) with **`gemma-4-26b-a4b-it`** (`hands`, 14.4K RPD / 16K TPM cap) plus fallback chains.

### 3. Run Tests (Uses Zero API Quota)

```bash
python -m unittest discover -s tests -v
```

### 4. Launch SAM

```bash
python -m sam
```

Use the numbered quick menu (`1`–`8`, `0`), slash commands (`/tasks`, `/memory`, `/quota`, `/backfill`, `/backup`, `/web`), or simply type a goal directly.

---

## CLI Commands

| Command | Description |
| :--- | :--- |
| `python -m sam` | Launch interactive CLI (Termux-friendly menu + `readline`) |
| `python -m sam run "<goal>" [--yes]` | Run a single goal (`--yes` skips HITL approval gate) |
| `python -m sam code "<task>" [--dir D] [--mode M] [--resume [ID]]` | Run or resume Build Mode coding loop (`plan` / `safe` / `auto-edit`) |
| `python -m sam undo [--dir D]` | Roll back the latest Build Mode edit batch |
| `python -m sam verify [file] [--dir D]` | Run zero-quota `py_compile` / `unittest` check |
| `python -m sam ask "<question>"` | Fast 1-call answer backed by hybrid ICM memory |
| `python -m sam tasks` | List recorded tasks and step progress |
| `python -m sam resume [task_id] [--yes]` | Resume interrupted or `WAITING_QUOTA` task(s) |
| `python -m sam show <task_id>` | Inspect task plan, subtasks, logs, and final output |
| `python -m sam memory [query]` | Show ICM stats, top entities, or 2-hop subgraph recall |
| `python -m sam forget <name\|id>` | Delete one entity/note, its relations, and vector |
| `python -m sam forget --all [--yes]` | Reset all ICM memory (keeps tasks & quota) |
| `python -m sam dream [--dry-run] [--undo]` | Run 0-LLM memory hygiene (cache GC, dedup, decay, soft-archive) |
| `python -m sam export [dir]` | Export ICM graph as an Obsidian Markdown vault |
| `python -m sam ingest [dir]` | Ingest local `.md`/`.txt`/`.py`/`.json`/`.csv` files from `inbox/` |
| `python -m sam quota` | View persistent daily quota usage |
| `python -m sam backfill [--limit N]` | Generate `gemini-embedding-2` vectors for legacy memories |
| `python -m sam backup [dir]` | Create a WAL-safe online SQLite backup |
| `python -m sam daemon [--with-web] [--wake-lock] [--once]` | Run lightweight 24/7 companion loop (auto-resume, inbox, daily dream) |
| `python -m sam web [--host H] [--port P]` | Start local Web Dashboard & ICM Graph Visualizer (`127.0.0.1:8765`) |
| `python -m sam skills [name]` | List or inspect local Agent Skills (`SKILL.md`) |
| `python -m sam mcp serve` | Run zero-dependency MCP `stdio` memory server for Claude Code / OpenCode / Cursor |
| `python -m sam doctor [--mcp-config]` | Run zero-quota diagnostics or print MCP client JSON config |

---

## Local Web Dashboard & ICM Graph Visualizer

```bash
python -m sam web
```

Open **`http://127.0.0.1:8765`** in your mobile or desktop browser to:
- Explore your **ICM semantic graph** (cooled zero-jitter force layout, directional arrowheads, drag/pan/zoom, fit-to-view, 2-line wrapped labels, tap-to-inspect).
- Monitor **Tasks**, **Memory Search (2-hop)**, and **Per-Model Daily Quota**.

The dashboard is read-only and bound to `127.0.0.1` by default.

---

## Use SAM Memory Inside Claude Code / OpenCode / Cursor (MCP)

SAM ships a zero-dependency pure-Python MCP `stdio` server — no Docker, no heavy SDKs, and zero extra API quota.

Generate your ready-to-paste client config:

```bash
python -m sam doctor --mcp-config
```

Paste the JSON output into your MCP client config (`mcpServers`), and your coding agent immediately gains persistent SQLite Graph + FTS5 memory (`icm_search`, `icm_remember`, `icm_list_entities`, `icm_stats`, `icm_forget`) with automatic secret redaction.

---

## Security & Privacy Notes

- Never commit `.env`, `data/`, or `backups/`.
- Move your memory between devices (e.g., Termux → VPS) by transferring a file created via `python -m sam backup`, **not** through Git.

## License

Licensed under the [MIT License](LICENSE) — © 2026 Ipulee.
