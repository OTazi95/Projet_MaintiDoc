"""Schémas Pydantic pour les sorties structurées, preuves, citations et brouillons de tickets."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CitationItem(BaseModel):
    """Référence structurée vers un élément précis du corpus ou de l'historique."""

    document_id: str = Field(default="SAN-MAN-001", description="Identifiant du document ou MCP")
    page: int = Field(default=1, ge=0, description="Numéro de page dans le PDF (0 si source MCP)")
    element_id: str = Field(description="Identifiant de l'élément (ex: ALARM-TAB-01, FIG-02, INC-117)")


class CitationValidation(BaseModel):
    """Résultat de la validation à deux niveaux d'une citation."""

    citation: CitationItem
    structural_valid: bool = Field(description="Vrai si (element_id, page) appartient aux preuves récupérées")
    support_status: Literal["oui", "partiel", "non", "non_verifie"] = Field(
        default="non_verifie",
        description="Évaluation du soutien réel de l'affirmation par l'extrait",
    )
    reason: str = Field(default="", description="Explication courte de la validation")


class MaintiDocResponse(BaseModel):
    """Schéma de réponse principale validé par Pydantic."""

    status: Literal["answered", "needs_clarification", "ticket_draft", "refused"]
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    proposed_action: str | None = None


class TicketDraft(BaseModel):
    """Brouillon de ticket de maintenance (conforme à la section 6 du manuel)."""

    equipment_id: str = Field(default="SAN-LAB-2000")
    title: str
    description: str
    evidence_refs: list[str] = Field(default_factory=list)
    status: str = Field(default="Brouillon - approbation requise")


class VisualQueryReply(BaseModel):
    """Reformulation courte en anglais pour l'encodeur visuel CLIP."""

    visual_query_en: str


class EvidenceSupportReply(BaseModel):
    """Réponse du vérificateur de soutien sémantique d'une citation."""

    support: Literal["oui", "non", "partiel"]
    justification: str = ""


class SupervisorDecision(BaseModel):
    """Décision de routage du superviseur lorsqu'une passe LLM est requise."""

    next_step: Literal[
        "doc_agent",
        "maintenance_agent",
        "ask_clarification",
        "human_approval",
        "finalize",
    ]
    reason: str = ""
    clarification_question: str | None = None
    final_status: Literal["answered", "needs_clarification", "ticket_draft", "refused"] | None = None
