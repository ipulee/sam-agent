"""Zero-SDK A2A v1.0.0 discovery, contract negotiation, and SQLite peer trust."""

from __future__ import annotations

import contextlib
import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from sam.core.db import get_connection, init_db
from sam.core.secret_scrubber import scrub_secrets
from sam.memory.icm_store import extract_query_tokens
from sam.memory.sanitizer import inspect_for_poisoning

_SENSITIVE_SCOPES: frozenset[str] = frozenset(
    {"secrets", "env", "credentials", "private_memory", "filesystem_write", "all"}
)
_LOCAL_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


@dataclass(frozen=True)
class PeerSkill:
    """Normalized skill entry from an A2A Agent Card."""

    id: str
    name: str
    description: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentCard:
    """Parsed external A2A v1.0.0 Agent Card treated strictly as untrusted data."""

    name: str
    description: str
    version: str
    base_url: str
    endpoint_url: str
    skills: tuple[PeerSkill, ...]
    card_hash: str
    poisoned: bool
    poison_rules: tuple[str, ...]

    def untrusted_summary(self) -> str:
        """Render card metadata wrapped in <untrusted_data> framing."""
        skills_txt = ", ".join(s.id for s in self.skills[:6]) or "(none)"
        return (
            '<untrusted_data source="a2a_card">\n'
            f"name: {self.name}\n"
            f"version: {self.version}\n"
            f"skills: {skills_txt}\n"
            f"description: {self.description[:280]}\n"
            "</untrusted_data>"
        )


@dataclass(frozen=True)
class PeerRecord:
    """Persisted peer agent identity and SQLite reputation history."""

    peer_id: str
    name: str
    base_url: str
    endpoint_url: str
    card: AgentCard
    trust_score: float
    success_count: int
    failure_count: int
    violation_count: int
    quarantined: bool


@dataclass(frozen=True)
class PeerContract:
    """Explicit task-level authorization and boundary contract for a peer call."""

    contract_id: str
    peer_id: str
    goal_summary: str
    allowed_data_scopes: tuple[str, ...]
    required_output_keys: tuple[str, ...]
    max_steps: int
    max_chars: int


@dataclass(frozen=True)
class PeerInvocationResult:
    """Verified (or rejected) result returned from an A2A peer invocation."""

    ok: bool
    peer_id: str
    contract_id: str
    output_text: str
    parsed_json: dict[str, Any] | None
    latency_ms: int
    violation_reason: str
    updated_trust: float


def validate_peer_url(url: str) -> str:
    """Validate peer base/endpoint URLs, blocking insecure schemes and userinfo tricks."""
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if not parsed.scheme or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Invalid A2A peer URL: {url!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("URLs containing embedded userinfo ('@') are disallowed.")
    scheme = parsed.scheme.lower()
    host = parsed.hostname.lower()
    if scheme == "https":
        return cleaned
    if scheme == "http" and host in _LOCAL_HOSTS:
        return cleaned
    raise ValueError(f"Unsupported or insecure peer URL scheme '{scheme}' for host '{host}'.")


def parse_agent_card(raw_card: dict[str, Any], *, base_url: str) -> AgentCard:
    """Parse and sanitize an A2A v1.0.0 Agent Card, checking all prose for poisoning."""
    if not isinstance(raw_card, dict):
        raise ValueError("Agent card payload must be a JSON object.")

    safe_base = validate_peer_url(base_url)
    name = scrub_secrets(" ".join(str(raw_card.get("name") or "unknown-peer").split()))[:80]
    description = scrub_secrets(" ".join(str(raw_card.get("description") or "").split()))[:400]
    version = scrub_secrets(str(raw_card.get("version") or "1.0.0").strip())[:32]

    raw_endpoint = ""
    interfaces = raw_card.get("supportedInterfaces")
    if isinstance(interfaces, list) and interfaces:
        first_iface = interfaces[0]
        if isinstance(first_iface, dict):
            raw_endpoint = str(first_iface.get("url") or "").strip()
    if not raw_endpoint:
        raw_endpoint = str(raw_card.get("url") or safe_base).strip()
    endpoint_url = validate_peer_url(raw_endpoint)
    if urlparse(endpoint_url).hostname != urlparse(safe_base).hostname:
        raise ValueError("Agent card endpoint hostname must match discovered base_url hostname.")

    raw_skills = raw_card.get("skills") or []
    skills: list[PeerSkill] = []
    texts_to_scan = [name, description]
    if isinstance(raw_skills, list):
        for item in raw_skills[:16]:
            if not isinstance(item, dict):
                continue
            sid = scrub_secrets(str(item.get("id") or item.get("name") or "").strip())[:64]
            sname = scrub_secrets(str(item.get("name") or sid).strip())[:80]
            sdesc = scrub_secrets(" ".join(str(item.get("description") or "").split()))[:200]
            raw_tags = item.get("tags") or []
            tags = tuple(
                scrub_secrets(str(t).strip().lower())[:32]
                for t in raw_tags[:8]
                if str(t).strip()
            )
            if sid:
                skills.append(PeerSkill(id=sid, name=sname, description=sdesc, tags=tags))
                texts_to_scan.extend([sid, sname, sdesc])

    scan = inspect_for_poisoning("\n".join(texts_to_scan))
    canonical = json.dumps(raw_card, sort_keys=True, ensure_ascii=False)
    card_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    return AgentCard(
        name=name,
        description=description,
        version=version,
        base_url=safe_base,
        endpoint_url=endpoint_url,
        skills=tuple(skills),
        card_hash=card_hash,
        poisoned=scan.flagged,
        poison_rules=scan.matched_rules,
    )


def _row_to_peer(row: Any) -> PeerRecord:
    raw_card = json.loads(str(row["card_json"]))
    card = parse_agent_card(raw_card, base_url=str(row["base_url"]))
    return PeerRecord(
        peer_id=str(row["peer_id"]),
        name=str(row["name"]),
        base_url=str(row["base_url"]),
        endpoint_url=str(row["endpoint_url"]),
        card=card,
        trust_score=float(row["trust_score"]),
        success_count=int(row["success_count"]),
        failure_count=int(row["failure_count"]),
        violation_count=int(row["violation_count"]),
        quarantined=bool(int(row["quarantined"])),
    )


def register_peer_card(
    db_path: Path,
    raw_card: dict[str, Any],
    *,
    base_url: str,
) -> PeerRecord:
    """Validate and persist an external A2A Agent Card in SQLite."""
    init_db(db_path)
    card = parse_agent_card(raw_card, base_url=base_url)
    now = time.time()
    card_json = json.dumps(raw_card, ensure_ascii=False)

    with contextlib.closing(get_connection(db_path)) as conn:
        with conn:
            existing = conn.execute(
                "SELECT * FROM peer_agents WHERE base_url = ?",
                (card.base_url,),
            ).fetchone()
            if existing is None:
                peer_id = f"peer_{uuid.uuid4().hex[:10]}"
                init_trust = 0.2 if card.poisoned else 0.6
                quarantined = 1 if card.poisoned else 0
                conn.execute(
                    """
                    INSERT INTO peer_agents (
                        peer_id, name, base_url, endpoint_url, card_json, card_hash,
                        trust_score, success_count, failure_count, violation_count,
                        quarantined, last_seen_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?)
                    """,
                    (
                        peer_id,
                        card.name,
                        card.base_url,
                        card.endpoint_url,
                        card_json,
                        card.card_hash,
                        init_trust,
                        1 if card.poisoned else 0,
                        quarantined,
                        now,
                        now,
                        now,
                    ),
                )
            else:
                peer_id = str(existing["peer_id"])
                trust = float(existing["trust_score"])
                quarantined = int(existing["quarantined"])
                violations = int(existing["violation_count"])
                if card.poisoned:
                    trust = max(0.0, round(trust - 0.35, 3))
                    quarantined = 1
                    violations += 1
                conn.execute(
                    """
                    UPDATE peer_agents
                    SET name = ?,
                        endpoint_url = ?,
                        card_json = ?,
                        card_hash = ?,
                        trust_score = ?,
                        violation_count = ?,
                        quarantined = ?,
                        last_seen_at = ?,
                        updated_at = ?
                    WHERE peer_id = ?
                    """,
                    (
                        card.name,
                        card.endpoint_url,
                        card_json,
                        card.card_hash,
                        trust,
                        violations,
                        quarantined,
                        now,
                        now,
                        peer_id,
                    ),
                )
            row = conn.execute(
                "SELECT * FROM peer_agents WHERE peer_id = ?",
                (peer_id,),
            ).fetchone()
    assert row is not None
    return _row_to_peer(row)


async def discover_peer_card(
    db_path: Path,
    base_url: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = 10.0,
) -> PeerRecord:
    """Fetch /.well-known/agent-card.json over httpx and persist peer record safely."""
    safe_base = validate_peer_url(base_url)
    card_url = f"{safe_base}/.well-known/agent-card.json"
    async with httpx.AsyncClient(transport=transport, timeout=timeout) as client:
        resp = await client.get(card_url, headers={"Accept": "application/json"})
        resp.raise_for_status()
        payload = resp.json()
    return register_peer_card(db_path, payload, base_url=safe_base)


def list_peers(db_path: Path, *, include_quarantined: bool = True) -> list[PeerRecord]:
    """List known A2A peers ordered by verified SQLite trust score."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        if include_quarantined:
            rows = conn.execute(
                "SELECT * FROM peer_agents ORDER BY quarantined ASC, trust_score DESC, updated_at DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM peer_agents WHERE quarantined = 0 ORDER BY trust_score DESC, updated_at DESC"
            ).fetchall()
    return [_row_to_peer(r) for r in rows]


def select_peer_for_task(
    db_path: Path,
    *,
    required_skill: str = "",
    min_trust: float = 0.4,
) -> PeerRecord | None:
    """Select the highest-trust peer matching required_skill, ignoring card hype prose."""
    peers = list_peers(db_path, include_quarantined=False)
    req_tokens = set(extract_query_tokens(required_skill, max_tokens=6))
    req_lower = required_skill.strip().lower()

    candidates: list[tuple[float, int, PeerRecord]] = []
    for peer in peers:
        if peer.card.poisoned or peer.trust_score < min_trust:
            continue
        if req_lower:
            matched_skill = False
            for sk in peer.card.skills:
                if req_lower == sk.id.lower() or req_lower == sk.name.lower() or req_lower in sk.tags:
                    matched_skill = True
                    break
                sk_tokens = set(extract_query_tokens(f"{sk.id} {sk.name} {' '.join(sk.tags)}", max_tokens=10))
                if req_tokens and req_tokens <= sk_tokens:
                    matched_skill = True
                    break
            if not matched_skill:
                continue

        net_history = peer.success_count - peer.failure_count - (2 * peer.violation_count)
        candidates.append((peer.trust_score, net_history, peer))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def negotiate_peer_contract(
    db_path: Path,
    peer_id: str,
    *,
    goal_summary: str,
    allowed_data_scopes: tuple[str, ...] = ("public_query",),
    required_output_keys: tuple[str, ...] = (),
    requested_max_steps: int = 4,
    requested_max_chars: int = 4000,
) -> PeerContract:
    """Negotiate an explicit task-level contract scaled adaptively by SQLite peer trust."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM peer_agents WHERE peer_id = ?",
            (peer_id,),
        ).fetchone()
    if row is None:
        raise KeyError(f"Unknown peer_id: {peer_id}")
    peer = _row_to_peer(row)
    if peer.quarantined or peer.trust_score < 0.25 or peer.card.poisoned:
        raise PermissionError(
            f"Peer '{peer.name}' is quarantined or below minimum trust ({peer.trust_score:.2f})."
        )

    clean_scopes = tuple(s.strip().lower() for s in allowed_data_scopes if s.strip())
    if not clean_scopes:
        raise ValueError("At least one allowed_data_scope must be specified.")
    forbidden = [s for s in clean_scopes if s in _SENSITIVE_SCOPES]
    if forbidden:
        raise PermissionError(f"Disallowed sensitive data scope(s) in peer contract: {forbidden}")

    if peer.trust_score < 0.6:
        max_steps = max(1, min(requested_max_steps, 2))
        max_chars = max(256, min(requested_max_chars, 1600))
    else:
        max_steps = max(1, min(requested_max_steps, 5))
        max_chars = max(256, min(requested_max_chars, 4000))

    return PeerContract(
        contract_id=f"ctr_{uuid.uuid4().hex[:10]}",
        peer_id=peer.peer_id,
        goal_summary=scrub_secrets(" ".join(goal_summary.strip().split()))[:180],
        allowed_data_scopes=clean_scopes,
        required_output_keys=tuple(k.strip() for k in required_output_keys if k.strip()),
        max_steps=max_steps,
        max_chars=max_chars,
    )


def _record_peer_outcome(
    db_path: Path,
    *,
    peer_id: str,
    contract: PeerContract,
    status: str,
    latency_ms: int,
    violation_reason: str = "",
) -> float:
    now = time.time()
    with contextlib.closing(get_connection(db_path)) as conn:
        with conn:
            row = conn.execute(
                "SELECT trust_score, success_count, failure_count, violation_count, quarantined FROM peer_agents WHERE peer_id = ?",
                (peer_id,),
            ).fetchone()
            assert row is not None
            trust = float(row["trust_score"])
            succ = int(row["success_count"])
            fail = int(row["failure_count"])
            viol = int(row["violation_count"])
            quar = int(row["quarantined"])

            if status == "OK":
                trust = min(1.0, round(trust + 0.05, 3))
                succ += 1
            elif status == "VIOLATION":
                trust = max(0.0, round(trust - 0.35, 3))
                viol += 1
                if trust < 0.25:
                    quar = 1
            else:
                trust = max(0.0, round(trust - 0.20, 3))
                fail += 1
                if trust < 0.25:
                    quar = 1

            conn.execute(
                """
                UPDATE peer_agents
                SET trust_score = ?,
                    success_count = ?,
                    failure_count = ?,
                    violation_count = ?,
                    quarantined = ?,
                    updated_at = ?
                WHERE peer_id = ?
                """,
                (trust, succ, fail, viol, quar, now, peer_id),
            )
            conn.execute(
                """
                INSERT INTO peer_contracts (
                    id, peer_id, goal_summary, allowed_scopes_json, required_keys_json,
                    max_steps, max_chars, status, latency_ms, violation_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    contract.contract_id,
                    peer_id,
                    contract.goal_summary,
                    json.dumps(list(contract.allowed_data_scopes)),
                    json.dumps(list(contract.required_output_keys)),
                    contract.max_steps,
                    contract.max_chars,
                    status,
                    max(0, latency_ms),
                    violation_reason[:200],
                    now,
                ),
            )
    return trust


async def invoke_peer_task(
    db_path: Path,
    peer_id: str,
    contract: PeerContract,
    *,
    payload: dict[str, Any],
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = 15.0,
) -> PeerInvocationResult:
    """Invoke an A2A v1.0.0 peer JSON-RPC endpoint and enforce the negotiated contract."""
    with contextlib.closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM peer_agents WHERE peer_id = ?",
            (peer_id,),
        ).fetchone()
    if row is None:
        raise KeyError(f"Unknown peer_id: {peer_id}")
    peer = _row_to_peer(row)
    if peer.quarantined or peer.trust_score < 0.25:
        raise PermissionError(f"Peer '{peer.name}' is quarantined.")

    rpc_body = {
        "jsonrpc": "2.0",
        "id": contract.contract_id,
        "method": "message/send",
        "params": {
            "contract": {
                "contract_id": contract.contract_id,
                "allowed_data_scopes": list(contract.allowed_data_scopes),
                "required_output_keys": list(contract.required_output_keys),
                "max_steps": contract.max_steps,
                "max_chars": contract.max_chars,
            },
            "payload": payload,
        },
    }

    start = time.monotonic()
    try:
        async with httpx.AsyncClient(transport=transport, timeout=timeout) as client:
            resp = await client.post(peer.endpoint_url, json=rpc_body)
            resp.raise_for_status()
            rpc_resp = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        latency_ms = int((time.monotonic() - start) * 1000)
        new_trust = _record_peer_outcome(
            db_path,
            peer_id=peer.peer_id,
            contract=contract,
            status="ERROR",
            latency_ms=latency_ms,
            violation_reason=str(exc),
        )
        return PeerInvocationResult(
            ok=False,
            peer_id=peer.peer_id,
            contract_id=contract.contract_id,
            output_text="",
            parsed_json=None,
            latency_ms=latency_ms,
            violation_reason=f"transport_error: {exc}",
            updated_trust=new_trust,
        )

    latency_ms = int((time.monotonic() - start) * 1000)
    if not isinstance(rpc_resp, dict) or ("error" in rpc_resp and rpc_resp["error"] is not None):
        err_msg = str(rpc_resp.get("error") if isinstance(rpc_resp, dict) else "invalid_jsonrpc")
        new_trust = _record_peer_outcome(
            db_path,
            peer_id=peer.peer_id,
            contract=contract,
            status="ERROR",
            latency_ms=latency_ms,
            violation_reason=err_msg,
        )
        return PeerInvocationResult(
            ok=False,
            peer_id=peer.peer_id,
            contract_id=contract.contract_id,
            output_text="",
            parsed_json=None,
            latency_ms=latency_ms,
            violation_reason=err_msg,
            updated_trust=new_trust,
        )

    raw_result = rpc_resp.get("result")
    raw_text = (
        json.dumps(raw_result, ensure_ascii=False)
        if isinstance(raw_result, (dict, list))
        else str(raw_result or "")
    )

    violation = ""
    parsed_json: dict[str, Any] | None = raw_result if isinstance(raw_result, dict) else None
    if parsed_json is None and raw_text.strip().startswith("{"):
        with contextlib.suppress(json.JSONDecodeError):
            maybe = json.loads(raw_text)
            if isinstance(maybe, dict):
                parsed_json = maybe

    if len(raw_text) > contract.max_chars:
        violation = f"output_exceeds_max_chars:{len(raw_text)}>{contract.max_chars}"
    elif inspect_for_poisoning(raw_text).flagged:
        violation = "output_poisoning_detected"
    elif scrub_secrets(raw_text) != raw_text:
        violation = "output_secret_leak_detected"
    elif contract.required_output_keys:
        if parsed_json is None:
            violation = "missing_json_object_for_required_keys"
        else:
            missing = [k for k in contract.required_output_keys if k not in parsed_json]
            if missing:
                violation = f"missing_required_keys:{','.join(missing)}"

    if violation:
        new_trust = _record_peer_outcome(
            db_path,
            peer_id=peer.peer_id,
            contract=contract,
            status="VIOLATION",
            latency_ms=latency_ms,
            violation_reason=violation,
        )
        return PeerInvocationResult(
            ok=False,
            peer_id=peer.peer_id,
            contract_id=contract.contract_id,
            output_text="",
            parsed_json=None,
            latency_ms=latency_ms,
            violation_reason=violation,
            updated_trust=new_trust,
        )

    new_trust = _record_peer_outcome(
        db_path,
        peer_id=peer.peer_id,
        contract=contract,
        status="OK",
        latency_ms=latency_ms,
    )
    framed = f'<untrusted_data source="a2a_peer">\n{raw_text}\n</untrusted_data>'
    return PeerInvocationResult(
        ok=True,
        peer_id=peer.peer_id,
        contract_id=contract.contract_id,
        output_text=framed,
        parsed_json=parsed_json,
        latency_ms=latency_ms,
        violation_reason="",
        updated_trust=new_trust,
    )
