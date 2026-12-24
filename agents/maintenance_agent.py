"""Agent Maintenance : seul agent autorisé à communiquer avec le serveur MCP (MultiServerMCPClient)."""
from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import logging
import os
import re
import sys
import time
import uuid
from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient

from agents.state import MaintiDocState
from rag.config import MAX_MCP_CALLS, PROJECT_ROOT
from rag.llm_utils import invoke_structured_json, load_prompt_template, render_prompt
from rag.schemas import TicketDraft

logger = logging.getLogger(__name__)

SERVER_SCRIPT = PROJECT_ROOT / "mcp_server" / "server.py"

TICKET_ACTION_RE = re.compile(
    r"\b(?:pr[ée]par(?:e|er|ez)|cr[ée](?:e|er|ez)|ouvr(?:e|ir|ez)|r[ée]dig(?:e|er|ez)|"
    r"g[ée]n[èe]r(?:e|er|ez)|fais|faire|soumett?(?:s|re)|brouillon)\b.*\bticket\b"
    r"|\bticket\b.*\b(?:pour|sur|concernant)\b",
    re.IGNORECASE,
)
DOC_META_TICKET_RE = re.compile(
    r"\b(?:que\s+faut[-\s]il\s+v[ée]rifier|qui\s+doit\s+approuver|quels?\s+[ée]l[ée]ments?\s+retrouve)\b",
    re.IGNORECASE,
)


def is_ticket_draft_request(question: str) -> bool:
    """Détecte si l'utilisateur demande de préparer/créer un ticket (et non une question de cours Q07/Q08/Q12)."""
    q = (question or "").strip()
    if DOC_META_TICKET_RE.search(q):
        return False
    return bool(TICKET_ACTION_RE.search(q))


def _parse_mcp_result(raw: Any) -> dict[str, Any]:
    """Décode proprement la réponse renvoyée par un outil MCP via langchain-mcp-adapters."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, list) and raw:
        item = raw[0]
        if isinstance(item, dict) and "text" in item:
            return json.loads(str(item["text"]))
        if isinstance(item, str):
            return json.loads(item)
    raise ValueError(f"Format de retour MCP non reconnu : {raw!r}")


def _run_async(coro: Any) -> Any:
    """Exécute une coroutine MCP proprement même si une boucle asyncio est déjà active."""
    try:
        asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        return asyncio.run(coro)


def _make_mcp_client(
    user_id: str | None = None,
    access_groups: list[str] | None = None,
) -> MultiServerMCPClient:
    """Construit le client MCP stdio en transmettant l'identité et les groupes RBAC au serveur."""
    env = dict(os.environ)
    if user_id:
        env["MAINTIDOC_USER_ID"] = user_id
    if access_groups is not None:
        env["MAINTIDOC_USER_GROUPS"] = ",".join(access_groups)
    return MultiServerMCPClient(
        {
            "maintenance": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(SERVER_SCRIPT)],
                "env": env,
            }
        }
    )


async def _mcp_fetch_history_and_open(
    equipment_id: str,
    fetch_open_too: bool,
    remaining_mcp_budget: int,
    user_id: str | None = None,
    access_groups: list[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Appelle `get_equipment_history` (et optionnellement `get_open_tickets`) via MCP."""
    if remaining_mcp_budget <= 0:
        return [], 0

    client = _make_mcp_client(user_id=user_id, access_groups=access_groups)
    tools = {t.name: t for t in await client.get_tools()}
    calls = 0

    hist_raw = await tools["get_equipment_history"].ainvoke({"equipment_id": equipment_id})
    calls += 1
    hist_parsed = _parse_mcp_result(hist_raw)
    records: list[dict[str, Any]] = list(hist_parsed.get("history") or [])
    for created in hist_parsed.get("created_tickets") or []:
        if created not in records:
            records.append(created)

    if fetch_open_too and calls < remaining_mcp_budget:
        open_raw = await tools["get_open_tickets"].ainvoke({"equipment_id": equipment_id})
        calls += 1
        open_parsed = _parse_mcp_result(open_raw)
        known_ids = {r.get("ticket_id") for r in records}
        for op in open_parsed.get("open_tickets") or []:
            if op.get("ticket_id") not in known_ids:
                records.append(op)

    return records, calls


async def _mcp_create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    idempotency_key: str,
    user_id: str | None = None,
    access_groups: list[str] | None = None,
) -> dict[str, Any]:
    """Appelle `create_ticket` sur le serveur MCP avec jeton HMAC et clé d'idempotence."""
    client = _make_mcp_client(user_id=user_id, access_groups=access_groups)
    tools = {t.name: t for t in await client.get_tools()}
    raw = await tools["create_ticket"].ainvoke(
        {
            "equipment_id": equipment_id,
            "title": title,
            "description": description,
            "approval_token": approval_token,
            "idempotency_key": idempotency_key,
        }
    )
    return _parse_mcp_result(raw)


def _make_idempotency_key(equipment_id: str, title: str, description: str) -> str:
    """Calcule une clé d'idempotence déterministe UUID5 pour un brouillon donné."""
    digest = hashlib.sha256(
        f"{equipment_id.strip()}|{title.strip()}|{description.strip()}".encode("utf-8")
    ).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"maintidoc-ticket:{digest}"))


def maintenance_agent_node(state: MaintiDocState) -> dict[str, Any]:
    """Nœud LangGraph de l'Agent Maintenance (consultation d'historique, brouillon, création approuvée)."""
    t0 = time.monotonic()
    equipment_id = state.get("equipment_id") or "SAN-LAB-2000"
    question = state.get("question") or ""
    n_mcp = int(state.get("n_mcp_calls", 0))
    n_llm = int(state.get("n_llm_calls", 0))
    msgs = list(state.get("messages") or [])

    # Cas B : Reprise après approbation humaine -> appel MCP `create_ticket`
    if state.get("approved") is True and state.get("ticket_draft") and not state.get("ticket_executed"):
        if n_mcp >= MAX_MCP_CALLS:
            dt = time.monotonic() - t0
            return {
                "created_ticket": {
                    "ok": False,
                    "status": "refused",
                    "error": "Budget maximal d'appels MCP atteint (3/3). Escalade requise.",
                },
                "ticket_executed": True,
                "elapsed_active_s": float(state.get("elapsed_active_s", 0.0)) + dt,
            }

        draft = state["ticket_draft"] or {}
        idem_key = state.get("idempotency_key") or _make_idempotency_key(
            str(draft.get("equipment_id", equipment_id)),
            str(draft.get("title", "")),
            str(draft.get("description", "")),
        )
        token = state.get("approval_token") or ""
        res = _run_async(
            _mcp_create_ticket(
                equipment_id=str(draft.get("equipment_id", equipment_id)),
                title=str(draft.get("title", "")),
                description=str(draft.get("description", "")),
                approval_token=token,
                idempotency_key=idem_key,
                user_id=state.get("user_id"),
                access_groups=state.get("access_groups"),
            )
        )
        dt = time.monotonic() - t0
        msgs.append(
            {
                "role": "maintenance_agent",
                "content": f"Exécution MCP create_ticket : statut={res.get('status')}.",
            }
        )
        return {
            "created_ticket": res,
            "ticket_executed": True,
            "idempotency_key": idem_key,
            "n_mcp_calls": n_mcp + 1,
            "elapsed_active_s": float(state.get("elapsed_active_s", 0.0)) + dt,
            "messages": msgs,
        }

    # Cas A : Consultation de l'historique MCP et préparation éventuelle d'un brouillon
    remaining_mcp = max(0, MAX_MCP_CALLS - n_mcp)
    wants_open = "ouvert" in question.lower()
    history_records, mcp_used = _run_async(
        _mcp_fetch_history_and_open(
            equipment_id=equipment_id,
            fetch_open_too=wants_open,
            remaining_mcp_budget=remaining_mcp,
            user_id=state.get("user_id"),
            access_groups=state.get("access_groups"),
        )
    )
    n_mcp += mcp_used

    updates: dict[str, Any] = {
        "history": history_records,
        "n_mcp_calls": n_mcp,
        "maint_done": True,
    }

    if is_ticket_draft_request(question):
        doc_ev_lines = [
            f"- [{e.get('element_id')} p.{e.get('page')}] {str(e.get('text', ''))[:400]}"
            for e in (state.get("evidence") or [])
            if e.get("type") != "mcp_history"
        ]
        hist_lines = [
            f"- [{h.get('ticket_id')}] {h.get('date', '')} | {h.get('asset', '')} | {h.get('observation', '')}"
            for h in history_records
        ]
        tpl = load_prompt_template("ticket_draft_v1")
        draft_obj, llm_used = invoke_structured_json(
            TicketDraft,
            system_prompt=tpl["system"],
            user_prompt=render_prompt(
                tpl["user"],
                equipment_id=equipment_id,
                question=question,
                doc_evidence="\n".join(doc_ev_lines) or "Aucune preuve documentaire préalable.",
                mcp_history="\n".join(hist_lines) or "Aucun incident antérieur.",
            ),
            max_retries=1,
        )
        # Forcer le statut réglementaire de brouillon avant approbation
        draft_obj.status = "Brouillon - approbation requise"
        draft_dict = draft_obj.model_dump()
        n_llm += llm_used
        updates["ticket_draft"] = draft_dict
        updates["idempotency_key"] = _make_idempotency_key(
            draft_obj.equipment_id, draft_obj.title, draft_obj.description
        )
        updates["n_llm_calls"] = n_llm
        msgs.append(
            {
                "role": "maintenance_agent",
                "content": f"Historique MCP récupéré ({len(history_records)} entrées) et brouillon de ticket préparé.",
            }
        )
    else:
        msgs.append(
            {
                "role": "maintenance_agent",
                "content": f"Historique MCP récupéré ({len(history_records)} entrées).",
            }
        )

    dt = time.monotonic() - t0
    updates["elapsed_active_s"] = float(state.get("elapsed_active_s", 0.0)) + dt
    updates["messages"] = msgs
    return updates
