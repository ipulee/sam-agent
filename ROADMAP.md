# ROADMAP — Sovereign Agentic Memory (`sam-agent`)

## Thesis: Why `sam-agent` Exists
Modern AI assistants are built around rented amnesia: intelligence lives inside proprietary GPU clusters, context disappears when sessions reset, and operating cost scales upward with every additional memory and repeated task.

`sam-agent` explores the opposite architectural thesis: **decoupling long-term cognitive competence from model weights inside a single, portable pure-Python SQLite runtime (`<60 MB` RAM on Android Termux and 512 MB VPS hosts)** where:
- Raw experience is preserved intact rather than destroyed by lossy pre-summarization.
- Routine operational memory and repeated workflows progressively compile down toward **zero LLM tokens**.
- External peer agents are treated as untrusted collaborators bound by explicit, reputation-adaptive contracts rather than blind trust.

---

## True Endgame (The Terminal Equilibrium)
The endgame of `sam-agent` is not a feature checklist or version number—it is an operational state defined by three properties:

1. **Model-Immortal Cognitive Identity:** A single portable `sam.db` file owns the user's long-term knowledge, failure lessons, reputation ledger, and compiled skills. Underlying LLMs (Gemini, Groq, OpenRouter, local phone models, or future architectures) can be swapped at any time without losing who the agent is or what it knows.
2. **Asymptotic Zero-Token Intelligence:** Instead of burning linearly more tokens over time, `sam` treats LLMs as occasional compilers and architects: proven recurring workflows crystallize into deterministic local reflexes until routine daily work runs at near-zero marginal token cost.
3. **Adaptive Agent-to-Agent Diplomacy:** `sam` discovers external agents over open protocols (MCP / A2A), negotiates explicit interaction contracts (data exposure scope, output schemas, step budgets, verification gates), and dynamically tightens or relaxes rules per peer based on observed reliability recorded in SQLite. *(When paired optionally with `syn-os`, negotiated boundaries are enforced deterministically at the syscall layer while keeping both projects 100% independent.)*

### Explicit Non-Goals (Honest Scope)
- `sam-agent` does **not** train neural network weights or ship heavy vector/ML stacks (no PyTorch, NumPy, FAISS, ChromaDB, or Node builds).
- It does **not** depend on `syn-os` or any cloud orchestrator; every capability degrades gracefully to pure Python + SQLite.

---

## Measured Baseline (`v2.4.0`)
- **Long-Horizon Memory Eval (observed in `v2.4.0` on Android Termux `aarch64`, Python `3.14.11` via `python3 scripts/eval_long_horizon.py`, `0` API quota, `ceil(len(text) / 4)` offline token estimate):**
  - `54/54` passed (`100.0%` overall) across `direct_fact` (`9/9`, `36.6` avg tok), `multihop` (`9/9`, `26.1` avg tok), `knowledge_update` (`9/9`, `16.1` avg tok), `temporal_recency` (`9/9`, `16.4` avg tok), `procedural_recall` (`9/9`, `59.2` avg tok), and `abstention_adversarial` (`9/9`, `0.0%` false-positive rate), averaging `25.7` est tokens/query in `1140.04 ms` total.
  - *Honest caveat:* This is a self-contained deterministic regression dataset authored to verify retrieval, `SUPERSEDES`/`invalidate_relation` updates, and abstention without external API calls; it is not an external LoCoMo/LongMemEval corpus download.
- **Habit Compiler & A2A Peer Layer (`v2.3.0`–`v2.4.0`):** SQLite `PRAGMA user_version = 9` (`compiled_habits`, `rejected_habit_edits`, `peer_agents`, `peer_contracts`); matched recurring workflows execute via `Orchestrator` with `0` planning LLM calls, and A2A peers are gated by SQLite trust & per-task contracts (`tests/test_v23_habit_compiler.py`, `tests/test_v24_a2a_and_eval.py`).
- **Offline Memory A/B Eval (observed in `v2.2.0` on Android Termux `aarch64`, Python `3.14.11` via `python3 scripts/eval_memory_ab.py`, `0` API quota, `ceil(len(text) / 4)` offline token estimate):**
  - `FTS5 hits     : 3/9 (avg  9.8 tok est)` — `3/3` recall on direct keyword notes (`~22` est tokens per hit).
  - `Graph2H       : 9/9 (avg 63.3 tok est)` — full entity descriptions + relations + evidence (`~6x` FTS5 avg tokens).
  - `Graph2H(conc) : 9/9 (avg 29.7 tok est)` — `concise=True` drops redundant entity bullets and boilerplate (`~53%` token reduction) while keeping `9/9` hits.
  - *Honest caveat:* `6/9` fixture cases (`multihop` and `trap`) store facts as graph entities/relations rather than `icm_knowledge` notes, exaggerating raw FTS5 misses while clearly exposing Graph2H token overhead on direct queries.

---

## Handoff Context for Next Agent (`v2.3.0` Equilibrium)
Future agents starting `v2.4.0` should understand how `sam-agent`'s memory & skill pipeline currently operates:
1. **Raw & Zero-LLM Layers (`v2.1`–`v2.2`):** `RawEventStore` (`raw_events` + FTS5) preserves verbatim logs; `sam/memory/zero_extract.py` extracts deterministic AST/Markdown graphs, `<300`-token `procedural_traces`, and prunes stale `CONTRADICTS` / near-duplicate notes via `calibrate_subgraph()`.
2. **Habit Compiler & Pre-Commit Gate (`v2.3.0`):** `sam/skills/distiller.py` (`compile_habits`) promotes recurring `COMPLETED` `procedural_traces` (`hit_count >= 3`) into parameterized `{file}`/`{symbol}` workflows in `compiled_habits`, isolating failing/poisoned traces and caching rejected candidates in `rejected_habit_edits` (preventing *SkillOpt*-style retry loops). `sam/core/router.py` (`match_compiled_habit`, `route_with_habits`) and `Orchestrator._try_plan_from_habit()` bypass LLM planning on clean matches and demote habits after 2 runtime drift failures.
3. **A2A v1.0.0 Peer Diplomacy (`v2.4.0` — Horizon 1 Complete):** `sam/mcp/a2a.py` discovers `/.well-known/agent-card.json` as `<untrusted_data>`, isolates poisoned cards, selects peers by SQLite `trust_score` (ignoring promotional prose), enforces task-level contracts (`allowed_data_scopes`, `required_output_keys`, adaptive `max_steps`/`max_chars`), and quarantines peers below `0.25`. Horizon 1 (`v2.1` → `v2.4`) is **complete**; next agents move to **Horizon 2** (self-revalidating habits, small-model `1B–3B` parity, and adversarial peer verification).

**Non-Negotiable Invariants:** Pure Python (`httpx`, `python-dotenv`, `rich`, `beautifulsoup4` + stdlib only), single SQLite DB under `data/` (`contextlib.closing` everywhere), `RateLimitManager` single gateway, 100% independence from `syn-os`, and boundary-only test mocks.

---

## Execution Horizons

### Horizon 1 — Raw Truth, Zero-LLM Memory & Peer Negotiation (`v2.1` → `v2.4`)
- **[x] `v2.1.0` — Immutable Raw Log & Budget-Aware Recall:**
  - Add an append-only `raw_events` ledger + FTS5 index + read-only SQL inspection so original details are never lost to aggressive curation summaries.
  - Add budget-aware formatting in `ICMStore.format_for_prompt()` to trim unnecessary graph overhead on direct keyword lookups while keeping multi-hop accuracy intact.
- **[x] `v2.2.0` — Zero-LLM Operational Memory & Procedural Traces:**
  - Extract deterministic entities, relations, code symbols, `[[wikilinks]]`, and failure lessons locally without spending LLM calls on routine memory writes; reserve `MemoryCurator` LLM calls for optional deep synthesis.
  - Extract compact rule-based procedural traces (`<300` est tokens: ordered tool steps, artifacts touched, and exact verify commands, inspired by *Memorable* 2026) directly from `CoderAgent` / `Orchestrator` runs with `0` LLM calls.
  - Apply deterministic evidence calibration (conflict and temporal filtering before prompt injection without calling an LLM, inspired by *Zero-Mem* 2026).
- **[x] `v2.3.0` — Habit Compiler with Pre-Commit Gating (LLM as Compiler):**
  - Upgrade `sam/skills/distiller.py` and `sam/core/router.py` so recurring successful workflows (`>= 3` runs) compile into **typed, parameterized workflows** (narrow slot extraction + graceful LLM fallback on mismatch/paraphrase + drift checks, avoiding brittle hardcoded scripts) that run with `0` planning LLM tokens on matched paths.
  - Enforce a **pre-commit validation gate** (held-out check + isolation from failing/untrusted traces) and a **rejected-edit buffer** before promoting any compiled habit or skill, preventing irreversible cross-round skill contamination (*When Self-Evolution Backfires* / *SkillOpt*, 2026).
- **[x] `v2.4.0` — A2A v1.0.0 Discovery, Adaptive Policy Negotiation & Long-Horizon Eval:**
  - Implement a zero-SDK A2A v1.0.0 peer layer (`httpx` + JSON-RPC + `/.well-known/agent-card.json` discovery) with explicit task-level contract negotiation (allowed data scope, output schema, step/budget caps) and persistent per-peer trust scoring in SQLite (filling the per-task authorization gap omitted by the A2A v1.0.0 spec, March 2026).
  - Treat external Agent Card descriptions and optional JWS claims strictly as untrusted data (guarding against promotional/adversarial card manipulation, typosquatting, and context poisoning); prioritize verified SQLite execution history and explicit pre-declared selection rules over self-reported claims.
  - Add a reproducible long-horizon memory benchmark (`>= 50` scenarios) modeled on *LoCoMo* (multi-session recall + adversarial abstention), *LongMemEval* (temporal updates), and *MemoryAgentBench* (conflict resolution), publishing exact datasets, deterministic grading rubrics, and prompt-token budgets alongside accuracy (zero benchmark theater).

### Horizon 2 — Self-Evolving Epistemic Mind & Small-Model Parity (`v2.5` → `v2.7`)
- **[ ] `v2.5.0` — Self-Revalidating Habits & Anti-Saturation Eval (`sam/skills/distiller.py`, `scripts/eval_long_horizon.py`):**
  - Add staged habit revalidation (`workspace` file-hash/existence drift detection + sandboxed `_heldout_validate` re-check) before re-activating `demoted` habits or superseding stale `procedural_traces` without erasing `raw_events`.
  - Address **eval saturation** (*Anthropic*, 2026): since the `54`-scenario baseline already hits `100%`, add a harder `v2` stress tier (noisy paraphrases, multi-session contradictions, and real workspace-drift cases) so future memory changes are measured against non-saturated headroom.
- **[ ] `v2.6.0` — Small-Model Parity via Cascade & Offload (`sam/core/router.py`, `sam/agents/`):**
  - Target reliable local/mobile `1B–4B` SLMs (`ollama:` / Q4 local models) using 2026 empirical findings: SLMs match large models on narrow single-turn structured JSON/tool calls but guess wrongly `~80%` on open-ended knowledge and fail multi-step planning.
  - Enforce tight single-step JSON schemas with an explicit `"ABSTAIN"` / `"INSUFFICIENT_EVIDENCE"` option, offload state/memory/habits into SQLite, and support a **Large Planner → Small Executor** cascade (cloud `brain` plans/compiles habits once; local `1B–4B` `hands` executes bounded steps).
- **[ ] `v2.7.0` — Adversarial Peer Verification & Curate Gate (`sam/mcp/a2a.py`, `sam/memory/curator.py`):**
  - Cross-check negotiated external A2A peer outputs against `PeerContract` schemas and local `RawEventStore`/ICM evidence before memory curation; quarantine unverified or conflicting peer claims at low trust (`<= 0.45`) instead of auto-promoting them.
- *Explicitly excluded from Horizon 2 (zero-bloat):* No on-device LoRA/RL weight training, PyTorch/FAISS dependencies, or heavy OpenTelemetry collectors.

### Horizon 3 — Endgame Validation (Asymptotic Zero-Token Sovereignty)
- **Empirical Amortization Curve:** Demonstrate across a reproducible 100-task recurring workload that per-task LLM token consumption drops toward zero on routine paths while a single `sam.db` serves as a shared portable brain across external harnesses (`sam mcp serve`) and negotiated peer agents.

---

## Engineering, Testing & Evidence Standards
1. **Boundary-Only Mocking (Zero Fake Mocks):** External network/paid LLM boundaries (`httpx.MockTransport`, fake search providers) may be mocked to keep unit tests at `0` API quota. **Never** mock internal core modules (`ICMStore`, `StateManager`, `RateLimitManager`, `Orchestrator`, `CoderAgent`, `MCPStdioClient`, `ICMMcpServer`) to force green tests.
2. **No Softened Assertions:** Never weaken test assertions or fabricate happy-path shortcuts to hide failures; write failing regression or adversarial tests prior to fixes.
3. **Strict Data-Backed Claims:** Every latency, token-savings, or recall metric in documentation must originate from observed terminal runs, stating the exact command, dataset size, token estimator, and failure cases.
4. **100% Independence Invariant:** `sam-agent` must remain fully functional without `syn-os`; `SynOSBridge` and external A2A peers are strictly optional.
