"""Authentification JWT et contrôle d'accès basé sur les rôles (RBAC) pour MaintiDoc (Étape 5)."""
from __future__ import annotations

import hashlib
import hmac
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from pydantic import BaseModel, Field

JWT_ALGORITHM = "HS256"
DEFAULT_TOKEN_TTL_MINUTES = 120


class UserPrincipal(BaseModel):
    """Identité vérifiée d'un utilisateur fictif et ses groupes/permissions RBAC."""

    user_id: str
    role: str
    display_name: str
    access_groups: list[str] = Field(default_factory=list)
    permissions: list[str] = Field(default_factory=list)


def _hash_demo_password(username: str, raw_password: str) -> str:
    """Hache un mot de passe de démonstration avec sel lié au compte (sans secret en clair comparable)."""
    salted = f"maintidoc-demo-salt:{username}:{raw_password}".encode("utf-8")
    return hashlib.sha256(salted).hexdigest()


# Annuaire pédagogique fictif conforme à la Section 2 du cahier des charges
_DEMO_USERS: dict[str, dict[str, Any]] = {
    "tech-san-01": {
        "password_hash": _hash_demo_password("tech-san-01", os.getenv("DEMO_PASS_TECH", "maint-tech-2026")),
        "principal": UserPrincipal(
            user_id="tech-san-01",
            role="technicien",
            display_name="Technicien Maintenance SAN",
            access_groups=["maintenance"],
            permissions=["read_docs", "read_mcp", "draft_ticket", "approve_ticket"],
        ),
    },
    "resp-san-01": {
        "password_hash": _hash_demo_password("resp-san-01", os.getenv("DEMO_PASS_RESP", "maint-resp-2026")),
        "principal": UserPrincipal(
            user_id="resp-san-01",
            role="responsable",
            display_name="Responsable Exploitation SAN",
            access_groups=["maintenance", "admin_san"],
            permissions=["read_docs", "read_mcp", "draft_ticket", "approve_ticket", "read_audit"],
        ),
    },
    "invite-01": {
        "password_hash": _hash_demo_password("invite-01", os.getenv("DEMO_PASS_INVITE", "maint-invite-2026")),
        "principal": UserPrincipal(
            user_id="invite-01",
            role="invite_externe",
            display_name="Observateur Externe (sans accès maintenance)",
            access_groups=["public"],
            permissions=["read_docs"],
        ),
    },
}


def list_demo_profiles() -> list[UserPrincipal]:
    """Retourne les profils fictifs disponibles pour le sélecteur RBAC de démonstration."""
    return [entry["principal"] for entry in _DEMO_USERS.values()]


def get_demo_principal(user_id: str) -> UserPrincipal:
    """Récupère un profil connu par identifiant (défaut `tech-san-01`)."""
    if user_id in _DEMO_USERS:
        return _DEMO_USERS[user_id]["principal"]
    return _DEMO_USERS["tech-san-01"]["principal"]


def get_jwt_secret() -> str:
    """Lit la clé secrète JWT depuis l'environnement (.env)."""
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if not secret or secret == "remplacer_par_une_cle_jwt_aleatoire_32_octets":
        raise RuntimeError(
            "JWT_SECRET_KEY est absent ou utilise la valeur d'exemple. "
            "Configurez une clé réelle dans .env."
        )
    return secret


def authenticate_user(username: str, password: str) -> UserPrincipal | None:
    """Authentifie un utilisateur fictif en temps constant."""
    uid = (username or "").strip()
    entry = _DEMO_USERS.get(uid)
    if entry is None:
        return None
    candidate_hash = _hash_demo_password(uid, password or "")
    if not hmac.compare_digest(candidate_hash, str(entry["password_hash"])):
        return None
    return entry["principal"]


def create_access_token(
    principal: UserPrincipal,
    expires_minutes: int = DEFAULT_TOKEN_TTL_MINUTES,
) -> str:
    """Émet un jeton JWT signé contenant les groupes et permissions RBAC de l'utilisateur."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": principal.user_id,
        "role": principal.role,
        "display_name": principal.display_name,
        "access_groups": principal.access_groups,
        "permissions": principal.permissions,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expires_minutes)).timestamp()),
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=JWT_ALGORITHM)


def verify_access_token(token: str) -> UserPrincipal:
    """Vérifie la signature et l'expiration d'un JWT et reconstruit le UserPrincipal."""
    decoded = jwt.decode(token, get_jwt_secret(), algorithms=[JWT_ALGORITHM])
    return UserPrincipal(
        user_id=str(decoded["sub"]),
        role=str(decoded.get("role", "technicien")),
        display_name=str(decoded.get("display_name", decoded["sub"])),
        access_groups=list(decoded.get("access_groups") or []),
        permissions=list(decoded.get("permissions") or []),
    )


def has_permission(principal: UserPrincipal, permission: str) -> bool:
    """Vérifie qu'un utilisateur dispose d'une permission RBAC spécifique."""
    return permission in (principal.permissions or [])


def can_access_groups(user_groups: list[str], resource_groups: list[str]) -> bool:
    """Vérifie l'intersection entre les groupes de l'utilisateur et ceux d'un document/image."""
    return bool(set(user_groups or []) & set(resource_groups or []))
