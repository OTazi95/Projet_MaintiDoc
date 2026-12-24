"""Définition typée de l'état partagé du graphe LangGraph MaintiDoc."""
from __future__ import annotations

from typing import Any, TypedDict


class MaintiDocState(TypedDict, total=False):
    """État LangGraph conforme au cahier des charges (avec compteurs de budgets et validation)."""

    # Champs principaux exigés par l'architecture
    messages: list[dict[str, Any]]
    question: str
    image_bytes: bytes | None
    equipment_id: str
    evidence: list[dict[str, Any]]
    history: list[dict[str, Any]]
    draft_answer: dict[str, Any] | None
    ticket_draft: dict[str, Any] | None
    next: str
    approved: bool | None
    approval_token: str | None
    n_llm_calls: int
    n_mcp_calls: int

    # Métadonnées techniques d'exécution et d'affichage UI
    elapsed_active_s: float
    doc_done: bool
    maint_done: bool
    ticket_executed: bool
    idempotency_key: str | None
    created_ticket: dict[str, Any] | None
    citation_validations: list[dict[str, Any]]
    rrf_fusion: dict[str, Any]
    visual_query_en: str
    use_reranker: bool
    use_adapted_reranker: bool
    max_images: int
    user_id: str
    user_role: str
    access_groups: list[str]
    final_response: dict[str, Any] | None
