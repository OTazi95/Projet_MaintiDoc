"""API FastAPI MaintiDoc (Étape 5) : authentification JWT, contrôle RBAC, LangGraph et monitoring."""
from __future__ import annotations

import base64
import time
import uuid
from typing import Any

import jwt
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from agents.graph import build_maintidoc_graph, make_initial_state
from mcp_server.server import generate_approval_token
from rag.config import (
    IMAGES_DIR,
    TEXT_COLLECTION,
    VISUAL_COLLECTION,
    get_compute_device,
    get_document_id,
    get_ollama_model_name,
)
from rag.qdrant_store import count_collection_points, get_qdrant_client
from security.audit_log import compute_monitoring_metrics, log_audit_event, read_audit_logs
from security.auth import (
    UserPrincipal,
    authenticate_user,
    can_access_groups,
    create_access_token,
    has_permission,
    verify_access_token,
)

app = FastAPI(
    title="MaintiDoc Agentic API",
    version="2.0.0",
    description="API FastAPI sécurisée (JWT + RBAC) devant le graphe multimodal LangGraph et MCP.",
)

bearer_scheme = HTTPBearer(auto_error=False)
_GRAPH = build_maintidoc_graph(checkpointer=MemorySaver())


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    """Redirige la racine HTTP vers l'interface interactive Swagger UI (`/docs`)."""
    return RedirectResponse(url="/docs")


class LoginRequest(BaseModel):
    """Identifiants de connexion JWT."""

    username: str
    password: str


class TokenResponse(BaseModel):
    """Réponse d'authentification contenant le JWT et le profil RBAC."""

    access_token: str
    token_type: str = "bearer"
    principal: UserPrincipal


class AskRequest(BaseModel):
    """Requête multimodale soumise au graphe MaintiDoc."""

    question: str = Field(min_length=1, max_length=2000)
    equipment_id: str = "SAN-LAB-2000"
    image_base64: str | None = None
    use_reranker: bool = False
    use_adapted_reranker: bool = False
    max_images: int = Field(default=1, ge=0, le=2)


class TicketDecisionRequest(BaseModel):
    """Décision humaine d'approbation ou de refus d'un brouillon de ticket en pause."""

    thread_id: str
    approved: bool


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> UserPrincipal:
    """Extrait et valide l'identité JWT sur chaque route protégée."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Jeton Bearer JWT requis.",
        )
    try:
        return verify_access_token(credentials.credentials)
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Jeton JWT invalide ou expiré ({exc}).",
        ) from exc


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Vérification de santé technique (modèle configuré, périphérique, mode Qdrant)."""
    try:
        q_client, q_mode = get_qdrant_client()
        n_txt = count_collection_points(q_client, TEXT_COLLECTION, get_document_id())
        n_vis = count_collection_points(q_client, VISUAL_COLLECTION, get_document_id())
    except Exception as exc:
        q_mode = f"unavailable ({exc})"
        n_txt, n_vis = 0, 0

    return {
        "status": "ok",
        "ollama_model": get_ollama_model_name(),
        "device": get_compute_device(),
        "qdrant_mode": q_mode,
        "indexed_text_points": n_txt,
        "indexed_visual_points": n_vis,
    }


@app.post("/auth/token", response_model=TokenResponse)
def login_for_access_token(req: LoginRequest) -> TokenResponse:
    """Authentifie un utilisateur et émet un jeton JWT porteur des groupes RBAC."""
    principal = authenticate_user(req.username, req.password)
    if principal is None:
        log_audit_event(
            event_type="auth_denied",
            user_id=req.username,
            role="unknown",
            access_groups=[],
            status="unauthorized",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identifiant ou mot de passe incorrect.",
        )

    token = create_access_token(principal)
    log_audit_event(
        event_type="auth_login",
        user_id=principal.user_id,
        role=principal.role,
        access_groups=principal.access_groups,
        status="authenticated",
    )
    return TokenResponse(access_token=token, principal=principal)


@app.post("/ask")
def ask_maintidoc(
    req: AskRequest,
    user: UserPrincipal = Depends(get_current_user),
) -> dict[str, Any]:
    """Exécute le workflow LangGraph sous les permissions RBAC de l'utilisateur authentifié."""
    if not has_permission(user, "read_docs"):
        log_audit_event(
            event_type="rbac_denied",
            user_id=user.user_id,
            role=user.role,
            access_groups=user.access_groups,
            question=req.question,
            status="refused",
        )
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Permission read_docs requise.")

    img_bytes: bytes | None = None
    if req.image_base64:
        try:
            img_bytes = base64.b64decode(req.image_base64)
            if len(img_bytes) > 8_000_000:
                raise ValueError("Image trop volumineuse (> 8 Mo).")
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Image base64 invalide : {exc}",
            ) from exc

    thread_id = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": thread_id}}
    init_state = make_initial_state(
        question=req.question.strip(),
        image_bytes=img_bytes,
        equipment_id=req.equipment_id.strip() or "SAN-LAB-2000",
        use_reranker=req.use_reranker,
        max_images=req.max_images,
        user_id=user.user_id,
        user_role=user.role,
        access_groups=user.access_groups,
        use_adapted_reranker=req.use_adapted_reranker,
    )

    t0 = time.monotonic()
    _GRAPH.invoke(init_state, config=cfg)
    latency = time.monotonic() - t0

    snap = _GRAPH.get_state(cfg)
    vals = dict(snap.values or {})
    pending_approval = bool(snap.next and "human_approval" in snap.next)
    resp = vals.get("final_response") or vals.get("draft_answer") or {}

    is_rbac_block = (
        resp.get("status") == "refused"
        and not can_access_groups(user.access_groups, ["maintenance", "admin_san"])
    )
    ev_type = (
        "rbac_denied"
        if is_rbac_block
        else ("ticket_draft" if pending_approval else "rag_query")
    )
    log_audit_event(
        event_type=ev_type,
        user_id=user.user_id,
        role=user.role,
        access_groups=user.access_groups,
        thread_id=thread_id,
        question=req.question,
        status="ticket_draft" if pending_approval else str(resp.get("status", "unknown")),
        n_llm_calls=int(vals.get("n_llm_calls", 0)),
        n_mcp_calls=int(vals.get("n_mcp_calls", 0)),
        latency_s=latency,
        citations=resp.get("citations") or [],
    )

    return {
        "thread_id": thread_id,
        "pending_approval": pending_approval,
        "response": resp,
        "ticket_draft": vals.get("ticket_draft"),
        "citation_validations": vals.get("citation_validations") or [],
        "history": vals.get("history") or [],
        "n_llm_calls": int(vals.get("n_llm_calls", 0)),
        "n_mcp_calls": int(vals.get("n_mcp_calls", 0)),
        "latency_s": round(latency, 3),
    }


@app.post("/tickets/decide")
def decide_ticket(
    req: TicketDecisionRequest,
    user: UserPrincipal = Depends(get_current_user),
) -> dict[str, Any]:
    """Approuve (avec signature HMAC liée à l'utilisateur JWT) ou refuse un ticket en pause."""
    if not has_permission(user, "approve_ticket"):
        log_audit_event(
            event_type="rbac_denied",
            user_id=user.user_id,
            role=user.role,
            access_groups=user.access_groups,
            thread_id=req.thread_id,
            status="refused",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission approve_ticket requise pour valider un ticket.",
        )

    cfg = {"configurable": {"thread_id": req.thread_id}}
    snap = _GRAPH.get_state(cfg)
    if not snap.next or "human_approval" not in snap.next:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Aucun brouillon de ticket en attente d'approbation pour ce thread_id.",
        )

    draft = dict((snap.values or {}).get("ticket_draft") or {})
    resume_payload: dict[str, Any] = {"approved": req.approved}
    if req.approved:
        token = generate_approval_token(
            equipment_id=str(draft.get("equipment_id", "")),
            title=str(draft.get("title", "")),
            description=str(draft.get("description", "")),
            user_id=user.user_id,
        )
        resume_payload["approval_token"] = token

    t0 = time.monotonic()
    out = _GRAPH.invoke(Command(resume=resume_payload), config=cfg)
    latency = time.monotonic() - t0

    log_audit_event(
        event_type="ticket_approved" if req.approved else "ticket_refused",
        user_id=user.user_id,
        role=user.role,
        access_groups=user.access_groups,
        thread_id=req.thread_id,
        status=str((out.get("final_response") or {}).get("status", "unknown")),
        n_llm_calls=int(out.get("n_llm_calls", 0)),
        n_mcp_calls=int(out.get("n_mcp_calls", 0)),
        latency_s=latency,
    )
    return {
        "thread_id": req.thread_id,
        "approved": req.approved,
        "created_ticket": out.get("created_ticket"),
        "response": out.get("final_response"),
    }


@app.get("/documents/images/{image_name}")
def get_protected_image(
    image_name: str,
    user: UserPrincipal = Depends(get_current_user),
) -> FileResponse:
    """Contrôle d'accès RBAC à l'ouverture des schémas/images extraits (Section 4.2 du CDC)."""
    if not can_access_groups(user.access_groups, ["maintenance", "admin_san"]):
        log_audit_event(
            event_type="rbac_denied",
            user_id=user.user_id,
            role=user.role,
            access_groups=user.access_groups,
            status="refused",
            extra_meta={"resource": image_name},
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Accès refusé à cette image documentaire (groupe 'maintenance' requis).",
        )

    safe_name = image_name.replace("/", "").replace("\\", "").replace("..", "")
    img_path = IMAGES_DIR / safe_name
    if not img_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image introuvable.")
    return FileResponse(img_path)


@app.get("/monitoring/metrics")
def get_metrics(user: UserPrincipal = Depends(get_current_user)) -> dict[str, Any]:
    """Expose les indicateurs agrégés de performance et de sécurité (Étape 7)."""
    return compute_monitoring_metrics()


@app.get("/audit/logs")
def get_audit_trail(
    limit: int = 50,
    user: UserPrincipal = Depends(get_current_user),
) -> dict[str, Any]:
    """Retourne les journaux d'audit techniques (réservés au rôle responsable avec read_audit)."""
    if not has_permission(user, "read_audit"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission read_audit requise (réservée au responsable maintenance).",
        )
    return {"logs": read_audit_logs(limit=min(max(limit, 1), 200))}
