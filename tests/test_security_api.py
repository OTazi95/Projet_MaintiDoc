"""Tests unitaires et d'intégration de l'Étape 5 : JWT, RBAC documentaire/MCP/images, logs et FastAPI."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app
from ingest import ingest_pdf
from rag.config import DEFAULT_PDF_PATH
from rag.retrieval import hybrid_text_search


@pytest.fixture(scope="module", autouse=True)
def ensure_indexed() -> None:
    """S'assure que Qdrant contient le manuel avant les tests RBAC."""
    ingest_pdf(pdf_path=DEFAULT_PDF_PATH, reset=False, skip_if_unchanged=True)


def test_jwt_auth_and_rbac_blocking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie le blocage sans JWT, le filtrage RBAC pour `invite-01` et la journalisation sans secrets."""
    audit_file = tmp_path / "test_audit.jsonl"
    monkeypatch.setenv("MAINTIDOC_AUDIT_LOG_FILE", str(audit_file))
    monkeypatch.setenv("JWT_SECRET_KEY", "test_jwt_secret_key_32_bytes_minimum_ok")

    client = TestClient(app)

    # 1. Endpoint /health public
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # 2. Rejet 401 sans token Bearer
    unauth = client.post("/ask", json={"question": "Que signifie AL-01 ?"})
    assert unauth.status_code == 401

    # 3. Rejet 401 avec mauvais mot de passe
    bad_login = client.post("/auth/token", json={"username": "tech-san-01", "password": "wrong"})
    assert bad_login.status_code == 401

    # 4. Connexion avec le profil externe non habilité (`invite-01`, groupe `public` uniquement)
    invite_login = client.post(
        "/auth/token",
        json={"username": "invite-01", "password": "maint-invite-2026"},
    )
    assert invite_login.status_code == 200
    invite_token = invite_login.json()["access_token"]
    invite_headers = {"Authorization": f"Bearer {invite_token}"}

    # 5. Vérification du filtrage Qdrant avant récupération : le groupe `public` ne voit aucun point `maintenance`
    leaked_hits = hybrid_text_search("AL-01", access_groups=["public"], top_k=5)
    assert leaked_hits == []

    # 6. Appel /ask par `invite-01` -> refusé par le superviseur RBAC sans appel LLM ni fuite documentaire
    ask_denied = client.post(
        "/ask",
        json={"question": "Que signifie AL-01 ?"},
        headers=invite_headers,
    )
    assert ask_denied.status_code == 200
    body = ask_denied.json()
    assert body["response"]["status"] == "refused"
    assert body["n_llm_calls"] == 0
    assert body["n_mcp_calls"] == 0

    # 7. Contrôle d'accès à l'ouverture des images -> 403 pour `invite-01`, 200 pour `tech-san-01`
    img_denied = client.get("/documents/images/SAN-MAN-001_p03_FIG-02.png", headers=invite_headers)
    assert img_denied.status_code == 403

    tech_login = client.post(
        "/auth/token",
        json={"username": "tech-san-01", "password": "maint-tech-2026"},
    )
    assert tech_login.status_code == 200
    tech_headers = {"Authorization": f"Bearer {tech_login.json()['access_token']}"}
    img_ok = client.get("/documents/images/SAN-MAN-001_p03_FIG-02.png", headers=tech_headers)
    assert img_ok.status_code == 200

    # 8. Les journaux d'audit sont réservés au rôle `responsable` (`resp-san-01`) et ne contiennent ni texte brut ni secret
    audit_denied = client.get("/audit/logs", headers=tech_headers)
    assert audit_denied.status_code == 403

    resp_login = client.post(
        "/auth/token",
        json={"username": "resp-san-01", "password": "maint-resp-2026"},
    )
    resp_headers = {"Authorization": f"Bearer {resp_login.json()['access_token']}"}
    audit_ok = client.get("/audit/logs", headers=resp_headers)
    assert audit_ok.status_code == 200
    raw_log_content = audit_file.read_text(encoding="utf-8")
    assert "Que signifie AL-01 ?" not in raw_log_content
    assert "maint-tech-2026" not in raw_log_content
    assert "test_jwt_secret_key" not in raw_log_content
