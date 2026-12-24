"""Assemblage du graphe LangGraph MaintiDoc avec MemorySaver et interruption humaine (`interrupt`)."""
from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agents.doc_agent import doc_agent_node
from agents.maintenance_agent import maintenance_agent_node
from agents.state import MaintiDocState
from agents.supervisor import supervisor_node
from rag.schemas import CitationItem, MaintiDocResponse


def human_approval_node(state: MaintiDocState) -> dict[str, Any]:
    """Met le graphe en pause via `interrupt()` pour soumettre le brouillon de ticket à l'humain."""
    draft = state.get("ticket_draft") or {}
    decision = interrupt(
        {
            "type": "ticket_approval_required",
            "message": "Veuillez vérifier le contenu exact du ticket avant approbation ou refus.",
            "ticket_draft": draft,
            "idempotency_key": state.get("idempotency_key"),
        }
    )

    approved = False
    token: str | None = None
    if isinstance(decision, dict):
        approved = bool(decision.get("approved", False))
        raw_tok = decision.get("approval_token")
        token = str(raw_tok) if raw_tok else None
        # Possibilité pour les tests de sécurité de tester une altération post-approbation
        if "tampered_draft" in decision and isinstance(decision["tampered_draft"], dict):
            draft = decision["tampered_draft"]

    msgs = list(state.get("messages") or [])
    msgs.append(
        {
            "role": "human",
            "content": "Ticket approuvé par l'opérateur." if approved else "Ticket refusé par l'opérateur.",
        }
    )
    return {
        "approved": approved,
        "approval_token": token,
        "ticket_draft": draft,
        "messages": msgs,
    }


def ask_clarification_node(state: MaintiDocState) -> dict[str, Any]:
    """Formate une sortie finale de statut `needs_clarification`."""
    draft = state.get("draft_answer") or {}
    resp = MaintiDocResponse(
        status="needs_clarification",
        answer=str(
            draft.get(
                "answer",
                "Informations insuffisantes pour répondre de manière fiable.",
            )
        ),
        citations=[CitationItem.model_validate(c) for c in (draft.get("citations") or [])],
        uncertainties=list(draft.get("uncertainties") or []),
        clarification_question=draft.get("clarification_question")
        or "Pouvez-vous préciser le code d'alarme, le modèle et le contexte ?",
        proposed_action=draft.get("proposed_action"),
    )
    return {"final_response": resp.model_dump()}


def finalize_node(state: MaintiDocState) -> dict[str, Any]:
    """Construit la réponse finale validée par Pydantic (answered, refused ou résultat de ticket)."""
    ticket_draft = state.get("ticket_draft")
    approved = state.get("approved")
    created_ticket = state.get("created_ticket")
    draft = state.get("draft_answer") or {}

    if ticket_draft is not None:
        cits = [CitationItem.model_validate(c) for c in (draft.get("citations") or [])]
        if approved is True and created_ticket:
            if created_ticket.get("ok"):
                t_info = created_ticket.get("ticket") or {}
                tid = t_info.get("ticket_id", "TCK")
                replay_note = " (rejeu idempotent, aucun doublon créé)" if created_ticket.get("idempotent_replay") else ""
                resp = MaintiDocResponse(
                    status="answered",
                    answer=(
                        f"Ticket **{tid}** créé avec succès après approbation humaine{replay_note}.\n\n"
                        f"- **Équipement** : {t_info.get('equipment_id')}\n"
                        f"- **Titre** : {t_info.get('title')}\n"
                        f"- **Description** : {t_info.get('description')}"
                    ),
                    citations=cits,
                    uncertainties=[],
                    proposed_action=f"Suivi du ticket {tid}",
                )
            else:
                resp = MaintiDocResponse(
                    status="refused",
                    answer=f"La création du ticket a été refusée par le serveur MCP : {created_ticket.get('error')}",
                    citations=cits,
                    uncertainties=[],
                    proposed_action=None,
                )
            return {"final_response": resp.model_dump()}

        if approved is False:
            resp = MaintiDocResponse(
                status="ticket_draft",
                answer="Brouillon de ticket refusé par l'opérateur : aucun ticket n'a été créé dans le système MCP.",
                citations=cits,
                uncertainties=[],
                proposed_action=None,
            )
            return {"final_response": resp.model_dump()}

    # Cas standard (answered ou refused)
    status_val = draft.get("status", "answered")
    if status_val not in ("answered", "needs_clarification", "ticket_draft", "refused"):
        status_val = "answered"

    resp = MaintiDocResponse(
        status=status_val,
        answer=str(draft.get("answer", "")),
        citations=[CitationItem.model_validate(c) for c in (draft.get("citations") or [])],
        uncertainties=list(draft.get("uncertainties") or []),
        clarification_question=draft.get("clarification_question"),
        proposed_action=draft.get("proposed_action"),
    )
    return {"final_response": resp.model_dump()}


def _route_from_supervisor(state: MaintiDocState) -> str:
    """Fonction de routage conditionnel en sortie du nœud superviseur."""
    nxt = state.get("next", "finalize")
    if nxt in {"doc_agent", "maintenance_agent", "human_approval", "ask_clarification", "finalize"}:
        return nxt
    return "finalize"


def build_maintidoc_graph(checkpointer: MemorySaver | None = None) -> Any:
    """Compile le graphe d'orchestration MaintiDoc avec un checkpointer `MemorySaver`."""
    builder = StateGraph(MaintiDocState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("doc_agent", doc_agent_node)
    builder.add_node("maintenance_agent", maintenance_agent_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("ask_clarification", ask_clarification_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        _route_from_supervisor,
        {
            "doc_agent": "doc_agent",
            "maintenance_agent": "maintenance_agent",
            "human_approval": "human_approval",
            "ask_clarification": "ask_clarification",
            "finalize": "finalize",
        },
    )
    builder.add_edge("doc_agent", "supervisor")
    builder.add_edge("maintenance_agent", "supervisor")
    builder.add_edge("human_approval", "supervisor")
    builder.add_edge("ask_clarification", END)
    builder.add_edge("finalize", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=memory)


def make_initial_state(
    question: str,
    image_bytes: bytes | None = None,
    equipment_id: str = "SAN-LAB-2000",
    use_reranker: bool | None = None,
    max_images: int = 1,
    user_id: str | None = None,
    user_role: str = "technicien",
    access_groups: list[str] | None = None,
    use_adapted_reranker: bool = False,
) -> MaintiDocState:
    """Initialise proprement un dictionnaire d'état pour une nouvelle requête."""
    from rag.config import get_compute_device, get_user_id

    resolved_reranker = (get_compute_device() == "cuda") if use_reranker is None else bool(use_reranker)
    resolved_user_id = user_id if user_id is not None else get_user_id()
    return {
        "messages": [{"role": "user", "content": question}],
        "question": question,
        "image_bytes": image_bytes,
        "equipment_id": equipment_id,
        "evidence": [],
        "history": [],
        "draft_answer": None,
        "ticket_draft": None,
        "next": "supervisor",
        "approved": None,
        "approval_token": None,
        "n_llm_calls": 0,
        "n_mcp_calls": 0,
        "elapsed_active_s": 0.0,
        "doc_done": False,
        "maint_done": False,
        "ticket_executed": False,
        "idempotency_key": None,
        "created_ticket": None,
        "citation_validations": [],
        "rrf_fusion": {},
        "visual_query_en": "",
        "use_reranker": resolved_reranker,
        "use_adapted_reranker": use_adapted_reranker,
        "max_images": max_images,
        "user_id": resolved_user_id,
        "user_role": user_role,
        "access_groups": list(access_groups) if access_groups is not None else ["maintenance"],
        "final_response": None,
    }
