"""Tests unitaires et d'intégration stdio du serveur MCP (`mcp_server/server.py`)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient

from mcp_server.server import (
    PROJECT_ROOT,
    generate_approval_token,
)

SERVER_SCRIPT = PROJECT_ROOT / "mcp_server" / "server.py"


def _parse_mcp_tool_output(raw: Any) -> dict[str, Any]:
    """Convertit la sortie d'un outil LangChain-MCP (str, list de blocs ou dict) en dictionnaire."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, list) and raw:
        first = raw[0]
        if isinstance(first, dict) and "text" in first:
            return json.loads(str(first["text"]))
        if isinstance(first, str):
            return json.loads(first)
    raise ValueError(f"Sortie MCP inattendue : {raw!r}")


@pytest.mark.asyncio
async def test_mcp_history_and_open_tickets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie la lecture de l'historique (INC-104..INC-130) et des tickets ouverts via stdio."""
    tickets_file = tmp_path / "tickets.json"
    env = dict(os.environ)
    env["MCP_TICKETS_FILE"] = str(tickets_file)
    env["MCP_APPROVAL_SECRET"] = "test_secret_hmac_key_for_pytest_32b"
    env["MAINTIDOC_USER_ID"] = "tech-test-01"
    monkeypatch.setenv("MCP_APPROVAL_SECRET", env["MCP_APPROVAL_SECRET"])
    monkeypatch.setenv("MAINTIDOC_USER_ID", env["MAINTIDOC_USER_ID"])

    client = MultiServerMCPClient(
        {
            "maintenance": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(SERVER_SCRIPT)],
                "env": env,
            }
        }
    )
    tools = {t.name: t for t in await client.get_tools()}
    assert {"get_equipment_history", "get_open_tickets", "create_ticket"} <= set(tools)

    hist_res = _parse_mcp_tool_output(
        await tools["get_equipment_history"].ainvoke({"equipment_id": "SAN-LAB-2000"})
    )
    assert hist_res["ok"] is True
    ticket_ids = {item["ticket_id"] for item in hist_res["history"]}
    assert {"INC-104", "INC-117", "INC-125", "INC-130"} <= ticket_ids

    open_res = _parse_mcp_tool_output(
        await tools["get_open_tickets"].ainvoke({"equipment_id": "SAN-LAB-2000"})
    )
    assert open_res["ok"] is True
    assert open_res["count"] >= 2


@pytest.mark.asyncio
async def test_mcp_create_ticket_hmac_and_idempotence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vérifie le refus sans token / contenu altéré et l'idempotence stricte lors de la création."""
    tickets_file = tmp_path / "created_tickets.json"
    secret = "test_secret_hmac_key_for_pytest_32b"
    user_id = "tech-test-01"

    env = dict(os.environ)
    env["MCP_TICKETS_FILE"] = str(tickets_file)
    env["MCP_APPROVAL_SECRET"] = secret
    env["MAINTIDOC_USER_ID"] = user_id
    monkeypatch.setenv("MCP_APPROVAL_SECRET", secret)
    monkeypatch.setenv("MAINTIDOC_USER_ID", user_id)

    client = MultiServerMCPClient(
        {
            "maintenance": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(SERVER_SCRIPT)],
                "env": env,
            }
        }
    )
    tools = {t.name: t for t in await client.get_tools()}

    eq_id = "SAN-LAB-2000"
    title = "Alerte AL-01 sur fabric A"
    desc = "Chemin FC degrade sur HBA1, recurrence a verifier"

    # 1. Refus sans token
    res_no_token = _parse_mcp_tool_output(
        await tools["create_ticket"].ainvoke(
            {
                "equipment_id": eq_id,
                "title": title,
                "description": desc,
                "approval_token": "",
                "idempotency_key": "idem-001",
            }
        )
    )
    assert res_no_token["ok"] is False
    assert res_no_token["status"] == "refused"

    # 2. Génération d'un token valide, puis refus si le titre/description est modifié après approbation
    valid_token = generate_approval_token(eq_id, title, desc, user_id=user_id, secret=secret)
    res_tampered = _parse_mcp_tool_output(
        await tools["create_ticket"].ainvoke(
            {
                "equipment_id": eq_id,
                "title": title + " (modifié)",
                "description": desc,
                "approval_token": valid_token,
                "idempotency_key": "idem-001",
            }
        )
    )
    assert res_tampered["ok"] is False
    assert res_tampered["status"] == "refused"
    assert not tickets_file.exists()

    # 3. Création légitime avec token exact
    res_created = _parse_mcp_tool_output(
        await tools["create_ticket"].ainvoke(
            {
                "equipment_id": eq_id,
                "title": title,
                "description": desc,
                "approval_token": valid_token,
                "idempotency_key": "idem-001",
            }
        )
    )
    assert res_created["ok"] is True
    assert res_created["status"] == "created"
    created_id = res_created["ticket"]["ticket_id"]

    # 4. Rejeu avec la même idempotency_key => aucun doublon créé
    res_replay = _parse_mcp_tool_output(
        await tools["create_ticket"].ainvoke(
            {
                "equipment_id": eq_id,
                "title": title,
                "description": desc,
                "approval_token": valid_token,
                "idempotency_key": "idem-001",
            }
        )
    )
    assert res_replay["ok"] is True
    assert res_replay["idempotent_replay"] is True
    assert res_replay["ticket"]["ticket_id"] == created_id

    persisted = json.loads(tickets_file.read_text(encoding="utf-8"))
    assert len(persisted) == 1
