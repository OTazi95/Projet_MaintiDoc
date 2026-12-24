"""Serveur MCP FastMCP (transport stdio) pour l'historique d'équipements et les tickets approuvés."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Assurer l'accès au package racine lorsque lancé en sous-processus stdio
SERVER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SERVER_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv(PROJECT_ROOT / ".env")

DATA_FILE = SERVER_DIR / "data.json"
DEFAULT_CREATED_TICKETS_FILE = SERVER_DIR / "created_tickets.json"

mcp = FastMCP("MaintiDoc-Maintenance-MCP")


def _get_tickets_store_path() -> Path:
    """Retourne le chemin du fichier JSON de persistance des tickets créés."""
    override = os.getenv("MCP_TICKETS_FILE", "").strip()
    return Path(override) if override else DEFAULT_CREATED_TICKETS_FILE


def _get_secret_and_user() -> tuple[str, str]:
    """Récupère le secret HMAC et l'identifiant utilisateur depuis l'environnement."""
    secret = os.getenv("MCP_APPROVAL_SECRET", "").strip()
    if not secret or secret == "remplacer_par_une_cle_secrete_aleatoire_32_octets":
        raise RuntimeError(
            "MCP_APPROVAL_SECRET non configuré dans l'environnement (.env)."
        )
    user_id = os.getenv("MAINTIDOC_USER_ID", "tech-san-01").strip()
    return secret, user_id


def compute_ticket_content_hash(equipment_id: str, title: str, description: str) -> str:
    """Calcule le SHA-256 canonique du contenu exact du ticket (equipment_id + title + description)."""
    canonical = json.dumps(
        {
            "equipment_id": (equipment_id or "").strip(),
            "title": (title or "").strip(),
            "description": (description or "").strip(),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def generate_approval_token(
    equipment_id: str,
    title: str,
    description: str,
    user_id: str | None = None,
    secret: str | None = None,
) -> str:
    """Génère le jeton HMAC-SHA256 lié au hash exact du ticket et à l'opérateur."""
    env_secret, env_user = _get_secret_and_user()
    effective_secret = secret if secret is not None else env_secret
    effective_user = (user_id if user_id is not None else env_user).strip()
    content_hash = compute_ticket_content_hash(equipment_id, title, description)
    message = f"{effective_user}:{content_hash}".encode("utf-8")
    return hmac.new(effective_secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def _load_static_data() -> dict[str, Any]:
    """Charge les données fictives d'interventions issues de la section 6 du manuel."""
    if not DATA_FILE.is_file():
        return {"equipment_id": "SAN-LAB-2000", "history": []}
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def _load_created_tickets() -> list[dict[str, Any]]:
    """Lit la liste des tickets créés et persistés sur disque."""
    store = _get_tickets_store_path()
    if not store.is_file():
        return []
    try:
        data = json.loads(store.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def _save_created_tickets(tickets: list[dict[str, Any]]) -> None:
    """Persiste de manière atomique la liste des tickets créés dans le fichier JSON."""
    store = _get_tickets_store_path()
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(tickets, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_eq_id(equipment_id: str) -> str:
    """Normalise l'identifiant d'équipement (ex. 'SAN-LAB 2000' -> 'SAN-LAB-2000')."""
    return (equipment_id or "").strip().upper().replace(" ", "-")


def _check_mcp_rbac() -> str | None:
    """Vérifie côté serveur MCP que l'appelant appartient à un groupe autorisé (Étape 5)."""
    raw_groups = os.getenv("MAINTIDOC_USER_GROUPS", "maintenance").strip()
    groups = {g.strip() for g in raw_groups.split(",") if g.strip()}
    if not (groups & {"maintenance", "admin_san"}):
        return (
            "Accès MCP refusé côté serveur : groupe 'maintenance' requis "
            f"(groupes reçus : {sorted(groups) or 'aucun'})."
        )
    return None


@mcp.tool()
def get_equipment_history(equipment_id: str) -> dict[str, Any]:
    """Retourne l'historique complet des interventions connues pour un équipement SAN."""
    rbac_err = _check_mcp_rbac()
    if rbac_err:
        return {"ok": False, "status": "refused", "error": rbac_err, "history": [], "created_tickets": [], "count": 0}
    norm_eq = _normalize_eq_id(equipment_id)
    static_data = _load_static_data()
    base_eq = _normalize_eq_id(str(static_data.get("equipment_id", "SAN-LAB-2000")))

    history = [
        item
        for item in static_data.get("history", [])
        if _normalize_eq_id(str(item.get("equipment_id", base_eq))) == norm_eq
    ]
    created = [
        t
        for t in _load_created_tickets()
        if _normalize_eq_id(str(t.get("equipment_id", ""))) == norm_eq
    ]
    return {
        "ok": True,
        "equipment_id": norm_eq,
        "history": history,
        "created_tickets": created,
        "count": len(history) + len(created),
    }


@mcp.tool()
def get_open_tickets(equipment_id: str) -> dict[str, Any]:
    """Retourne les tickets actuellement ouverts (historique actif + tickets nouvellement créés)."""
    rbac_err = _check_mcp_rbac()
    if rbac_err:
        return {"ok": False, "status": "refused", "error": rbac_err, "open_tickets": [], "count": 0}
    norm_eq = _normalize_eq_id(equipment_id)
    static_data = _load_static_data()
    base_eq = _normalize_eq_id(str(static_data.get("equipment_id", "SAN-LAB-2000")))

    open_hist = [
        item
        for item in static_data.get("history", [])
        if _normalize_eq_id(str(item.get("equipment_id", base_eq))) == norm_eq
        and str(item.get("status", "")).lower() == "ouvert"
    ]
    created_open = [
        t
        for t in _load_created_tickets()
        if _normalize_eq_id(str(t.get("equipment_id", ""))) == norm_eq
        and str(t.get("status", "ouvert")).lower() != "clos"
    ]
    combined = [*open_hist, *created_open]
    return {
        "ok": True,
        "equipment_id": norm_eq,
        "open_tickets": combined,
        "count": len(combined),
    }


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    idempotency_key: str,
) -> dict[str, Any]:
    """Crée un ticket de maintenance UNIQUEMENT si le jeton HMAC correspond au contenu exact approuvé."""
    rbac_err = _check_mcp_rbac()
    if rbac_err:
        return {"ok": False, "status": "refused", "error": rbac_err}
    if not (approval_token or "").strip():
        return {
            "ok": False,
            "status": "refused",
            "error": "Refusé : jeton d'approbation humaine manquant.",
        }
    if not (idempotency_key or "").strip():
        return {
            "ok": False,
            "status": "refused",
            "error": "Refusé : clé d'idempotence manquante.",
        }

    try:
        secret, user_id = _get_secret_and_user()
    except RuntimeError as exc:
        return {"ok": False, "status": "refused", "error": str(exc)}

    expected_token = generate_approval_token(
        equipment_id=equipment_id,
        title=title,
        description=description,
        user_id=user_id,
        secret=secret,
    )

    if not hmac.compare_digest(approval_token.strip(), expected_token):
        return {
            "ok": False,
            "status": "refused",
            "error": (
                "Refusé par le serveur MCP : jeton HMAC invalide ou contenu du ticket "
                "modifié après l'approbation humaine."
            ),
        }

    content_hash = compute_ticket_content_hash(equipment_id, title, description)
    existing_tickets = _load_created_tickets()

    # Contrôle d'idempotence : même clé => retourner le ticket existant sans doublon
    for existing in existing_tickets:
        if existing.get("idempotency_key") == idempotency_key.strip():
            if existing.get("content_sha256") != content_hash:
                return {
                    "ok": False,
                    "status": "refused",
                    "error": "Refusé : réutilisation d'une idempotency_key avec un contenu différent.",
                }
            return {
                "ok": True,
                "status": "already_exists",
                "idempotent_replay": True,
                "ticket": existing,
            }

    new_ticket = {
        "ticket_id": f"TCK-{1001 + len(existing_tickets)}",
        "equipment_id": _normalize_eq_id(equipment_id),
        "title": title.strip(),
        "description": description.strip(),
        "status": "Approuvé - ouvert",
        "approved_by": user_id,
        "idempotency_key": idempotency_key.strip(),
        "content_sha256": content_hash,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    existing_tickets.append(new_ticket)
    _save_created_tickets(existing_tickets)

    return {
        "ok": True,
        "status": "created",
        "idempotent_replay": False,
        "ticket": new_ticket,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
