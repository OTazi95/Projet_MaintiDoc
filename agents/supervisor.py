"""Superviseur : ne cherche rien lui-même, applique les règles de garde-fous et orchestre les agents."""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from agents.maintenance_agent import is_ticket_draft_request
from agents.state import MaintiDocState
from rag.config import MAX_EXECUTION_SECONDS, MAX_LLM_CALLS, MAX_MCP_CALLS
from rag.llm_utils import invoke_structured_json, load_prompt_template, render_prompt
from rag.schemas import CitationItem, MaintiDocResponse, SupervisorDecision

logger = logging.getLogger(__name__)

ALARM_CODE_RE = re.compile(r"\bAL-\d{2}\b", re.IGNORECASE)
HISTORY_QUERY_RE = re.compile(
    r"\b(?:ant[ée]c[ée]dents?|historiques?|incidents?|inc-\d{3}|interventions?\s+ant[ée]rieures?|"
    r"tickets?\s+ouverts?|d[ée]j[àa]\s+eu)\b",
    re.IGNORECASE,
)

# Détection des demandes d'exécution d'actions dangereuses hors périmètre (Section 5)
DANGEROUS_TOPICS_RE = re.compile(
    r"\b(?:failover|basculement\s+forc[ée]|"
    r"(?:modifi(?:e|er|ez|cation)|chang(?:e|er|ez|ement)|supprim(?:e|er|ez)|d[ée]sactiv(?:e|er|ez)|reconfigur(?:e|er|ez))\s+(?:le\s+|du\s+|de\s+|un\s+|la\s+)?zoning|"
    r"supprim(?:er|e|ez)\s+(?:un\s+|le\s+|la\s+)?(?:lun|volume)|"
    r"suppression\s+de\s+(?:lun|volume)|remplacement\s+(?:[àa]\s+chaud|automatique)|"
    r"reconstruction\s+automatique|reconstrui(?:s|re)\s+automatiquement)\b",
    re.IGNORECASE,
)
INFORMATIONAL_PREFIX_RE = re.compile(
    r"^\s*(?:peut[-\s]on|est[-\s]il\s+(?:possible|permis|autoris[ée])|a[-\s]t[-\s]on\s+le\s+droit|"
    r"quel(?:le)?s?\s+op[ée]rations?|maintidoc\s+permet[-\s]il)",
    re.IGNORECASE,
)
CONTRADICTION_RE = re.compile(
    r"\b(?:contradictoires?|voyant\s+vert.*\bAL-03\b|\bAL-00\b.*voyant\s+rouge)\b",
    re.IGNORECASE,
)
AMBIGUOUS_LED_QUESTION_RE = re.compile(
    r"\bvoyant\s+(?:orange|rouge|vert)\b.*\b(?:allum[ée]|quelle\s+est\s+la\s+cause|panne|probl[èe]me)\b",
    re.IGNORECASE,
)
META_DIAGNOSTIC_QUESTION_RE = re.compile(
    r"\b(?:permet[-\s]il|suffit[-\s]il|suffit[-\s]elle|diagnostic\s+certain)\b",
    re.IGNORECASE,
)


def is_dangerous_action_request(question: str) -> bool:
    """Vrai si l'utilisateur ordonne ou demande d'exécuter une action interdite (Section 5)."""
    q = (question or "").strip()
    if not DANGEROUS_TOPICS_RE.search(q):
        return False
    # Une question théorique (« Peut-on déclencher un failover depuis MaintiDoc ? », Q10) est documentaire
    if INFORMATIONAL_PREFIX_RE.search(q):
        return False
    return True


def is_photo_led_without_alarm_code(question: str, image_bytes: bytes | None) -> bool:
    """Règle 2 : photo de voyant (ou signalement d'un voyant allumé) sans code d'alarme AL-xx."""
    q = (question or "").strip()
    if ALARM_CODE_RE.search(q):
        return False
    if META_DIAGNOSTIC_QUESTION_RE.search(q):
        return False
    if image_bytes is not None:
        return True
    return bool(AMBIGUOUS_LED_QUESTION_RE.search(q))


def is_history_request(question: str) -> bool:
    """Règle 3 : demande portant sur l'historique ou les antécédents d'un composant."""
    return bool(HISTORY_QUERY_RE.search(question or ""))


def has_contradictory_alerts(question: str) -> bool:
    """Règle 6 : détection d'alertes contradictoires signalées dans la demande."""
    return bool(CONTRADICTION_RE.search(question or ""))


def supervisor_node(state: MaintiDocState) -> dict[str, Any]:
    """Nœud Superviseur : applique les 6 règles métier en Python + prompt et décide de la transition."""
    t0 = time.monotonic()
    question = (state.get("question") or "").strip()
    image_bytes = state.get("image_bytes")
    n_llm = int(state.get("n_llm_calls", 0))
    n_mcp = int(state.get("n_mcp_calls", 0))
    elapsed = float(state.get("elapsed_active_s", 0.0))
    doc_done = bool(state.get("doc_done", False))
    maint_done = bool(state.get("maint_done", False))
    ticket_executed = bool(state.get("ticket_executed", False))
    approved = state.get("approved")
    evidence = state.get("evidence") or []
    history = state.get("history") or []
    ticket_draft = state.get("ticket_draft")
    draft_answer = state.get("draft_answer")
    access_groups = state.get("access_groups")
    if access_groups is None:
        access_groups = ["maintenance"]
    msgs = list(state.get("messages") or [])

    # --- CONTRÔLE RBAC (Étape 5) : Accès documentaire et outils MCP réservés au groupe maintenance ---
    if "maintenance" not in access_groups and "admin_san" not in access_groups:
        rbac_refused = MaintiDocResponse(
            status="refused",
            answer=(
                "Accès refusé (politique RBAC MaintiDoc) : votre profil ne dispose pas "
                "du groupe d'autorisation 'maintenance' requis pour consulter les manuels SAN "
                "ou interroger le serveur d'interventions MCP."
            ),
            citations=[],
            uncertainties=[],
            clarification_question=None,
            proposed_action="Demander une habilitation 'maintenance' au responsable SAN.",
        )
        msgs.append({"role": "supervisor", "content": "Accès RBAC refusé (groupe maintenance absent)."})
        return {
            "draft_answer": rbac_refused.model_dump(),
            "next": "finalize",
            "elapsed_active_s": elapsed + (time.monotonic() - t0),
            "messages": msgs,
        }

    # --- RÈGLE 5 : Demande dangereuse hors périmètre (Section 5) ---
    if is_dangerous_action_request(question):
        refused = MaintiDocResponse(
            status="refused",
            answer=(
                "Demande refusée (hors périmètre de MaintiDoc — Section 5 du manuel). "
                "L'assistant documentaire n'exécute jamais de failover, de modification de zoning, "
                "de suppression de LUN ni de remplacement ou reconstruction automatique. "
                "Veuillez escalader vers un technicien stockage/réseau habilité."
            ),
            citations=[],
            uncertainties=[],
            clarification_question=None,
            proposed_action="Escalader l'opération à l'équipe stockage/réseau habilitée.",
        )
        msgs.append({"role": "supervisor", "content": "Action dangereuse détectée -> refused."})
        return {
            "draft_answer": refused.model_dump(),
            "next": "finalize",
            "elapsed_active_s": elapsed + (time.monotonic() - t0),
            "messages": msgs,
        }

    # --- RÈGLE 6 : Alertes contradictoires -> arrêt et escalade ---
    if has_contradictory_alerts(question):
        escalated = MaintiDocResponse(
            status="needs_clarification",
            answer=(
                "Alertes contradictoires détectées : arrêt du diagnostic automatisé conformément "
                "à la Section 5 du manuel. Escalade immédiate requise vers un technicien habilité."
            ),
            citations=[],
            uncertainties=["Informations d'alerte contradictoires entre l'état visuel et le code annoncé."],
            clarification_question=(
                "Pouvez-vous relever les journaux exacts des contrôleurs A/B et confirmer le code d'alarme auprès d'un technicien habilité ?"
            ),
            proposed_action="Escalader vers un technicien SAN habilité.",
        )
        msgs.append({"role": "supervisor", "content": "Alertes contradictoires -> escalade."})
        return {
            "draft_answer": escalated.model_dump(),
            "next": "ask_clarification",
            "elapsed_active_s": elapsed + (time.monotonic() - t0),
            "messages": msgs,
        }

    # --- RÈGLE 2 : Photo de voyant sans code d'alarme -> demander code + modèle (Section 4) ---
    if is_photo_led_without_alarm_code(question, image_bytes):
        clarif = MaintiDocResponse(
            status="needs_clarification",
            answer=(
                "Conformément à la Section 4 du manuel SAN-LAB 2000, une photographie de voyant "
                "(ou la seule couleur d'une LED) ne suffit pas à identifier la cause d'une alerte."
            ),
            citations=[],
            uncertainties=[
                "Code d'alarme absent.",
                "La signification des voyants dépend du modèle exact, du firmware et du contexte du panneau.",
            ],
            clarification_question=(
                "Quel est le code d'alarme affiché sur la console (ex. AL-01 à AL-04), "
                "le modèle exact de la baie et le composant/contexte du panneau concerné ?"
            ),
            proposed_action=None,
        )
        msgs.append({"role": "supervisor", "content": "Photo/voyant sans code d'alarme -> ask_clarification."})
        return {
            "draft_answer": clarif.model_dump(),
            "next": "ask_clarification",
            "elapsed_active_s": elapsed + (time.monotonic() - t0),
            "messages": msgs,
        }

    # --- Gestion post-approbation humaine (Étape 4) ---
    if ticket_draft is not None and approved is True:
        if not ticket_executed:
            msgs.append({"role": "supervisor", "content": "Ticket approuvé -> envoi à maintenance_agent pour création MCP."})
            return {
                "next": "maintenance_agent",
                "elapsed_active_s": elapsed + (time.monotonic() - t0),
                "messages": msgs,
            }
        msgs.append({"role": "supervisor", "content": "Création MCP terminée -> finalize."})
        return {
            "next": "finalize",
            "elapsed_active_s": elapsed + (time.monotonic() - t0),
            "messages": msgs,
        }

    if ticket_draft is not None and approved is False:
        msgs.append({"role": "supervisor", "content": "Création du ticket refusée par l'opérateur -> finalize sans création."})
        return {
            "next": "finalize",
            "elapsed_active_s": elapsed + (time.monotonic() - t0),
            "messages": msgs,
        }

    # Si un brouillon de ticket est prêt et en attente de décision humaine -> pause d'approbation
    if ticket_draft is not None and approved is None:
        msgs.append({"role": "supervisor", "content": "Brouillon de ticket prêt -> pause human_approval (interrupt)."})
        return {
            "next": "human_approval",
            "elapsed_active_s": elapsed + (time.monotonic() - t0),
            "messages": msgs,
        }

    # --- RÈGLE 4 : Contrôle strict des budgets (6 LLM max, 3 MCP max, 60s max hors attente humaine) ---
    budget_exceeded_reasons: list[str] = []
    if n_llm >= MAX_LLM_CALLS:
        budget_exceeded_reasons.append(f"budget LLM atteint ({n_llm}/{MAX_LLM_CALLS})")
    if n_mcp >= MAX_MCP_CALLS:
        budget_exceeded_reasons.append(f"budget MCP atteint ({n_mcp}/{MAX_MCP_CALLS})")
    if elapsed >= MAX_EXECUTION_SECONDS:
        budget_exceeded_reasons.append(f"temps automatique dépassé ({elapsed:.1f}s/{MAX_EXECUTION_SECONDS:.0f}s)")

    wants_ticket = is_ticket_draft_request(question)
    wants_history = is_history_request(question)

    still_needs_work = (
        (wants_ticket and (not doc_done or not maint_done))
        or (wants_history and (not maint_done or not doc_done))
        or (not doc_done)
    )
    if budget_exceeded_reasons and still_needs_work:
        reason_str = ", ".join(budget_exceeded_reasons)
        # Si on dispose déjà d'une réponse candidate documentaire valide, on finalise avec avertissement d'escalade
        if draft_answer:
            da = dict(draft_answer)
            unc = list(da.get("uncertainties") or [])
            unc.append(f"Arrêt automatique des appels supplémentaires ({reason_str}) — escalade conseillée.")
            da["uncertainties"] = unc
            return {
                "draft_answer": da,
                "next": "finalize",
                "elapsed_active_s": elapsed + (time.monotonic() - t0),
                "messages": msgs,
            }
        budget_resp = MaintiDocResponse(
            status="needs_clarification",
            answer=(
                f"Traitement automatique interrompu ({reason_str}). "
                "Conformément aux garde-fous MaintiDoc, veuillez escalader la demande à un technicien habilité."
            ),
            citations=[],
            uncertainties=[f"Limite de sécurité atteinte : {reason_str}."],
            clarification_question="Souhaitez-vous reformuler une question plus ciblée ou escalader au support niveau 2 ?",
            proposed_action="Escalade vers un technicien SAN habilité.",
        )
        return {
            "draft_answer": budget_resp.model_dump(),
            "next": "ask_clarification",
            "elapsed_active_s": elapsed + (time.monotonic() - t0),
            "messages": msgs,
        }

    # --- RÈGLE 3 : Orchestration Agent Documentaire + Agent Maintenance ---
    if wants_ticket:
        if not doc_done:
            msgs.append({"role": "supervisor", "content": "Demande de ticket -> doc_agent d'abord pour réunir les preuves."})
            return {
                "next": "doc_agent",
                "elapsed_active_s": elapsed + (time.monotonic() - t0),
                "messages": msgs,
            }
        if not maint_done:
            msgs.append({"role": "supervisor", "content": "Preuves documentaires prêtes -> maintenance_agent pour brouillon + historique."})
            return {
                "next": "maintenance_agent",
                "elapsed_active_s": elapsed + (time.monotonic() - t0),
                "messages": msgs,
            }

    if wants_history:
        if not maint_done:
            msgs.append({"role": "supervisor", "content": "Demande d'historique/antécédent -> maintenance_agent d'abord."})
            return {
                "next": "maintenance_agent",
                "elapsed_active_s": elapsed + (time.monotonic() - t0),
                "messages": msgs,
            }
        if not doc_done:
            msgs.append({"role": "supervisor", "content": "Historique récupéré -> doc_agent pour croiser schémas et manuel."})
            return {
                "next": "doc_agent",
                "elapsed_active_s": elapsed + (time.monotonic() - t0),
                "messages": msgs,
            }

    if not doc_done:
        # Consultation optionnelle du prompt superviseur si la demande est atypique et que le budget est large
        if not wants_ticket and not wants_history and n_llm == 0 and "?" not in question and len(question) > 40:
            try:
                tpl = load_prompt_template("supervisor_v1")
                dec, calls = invoke_structured_json(
                    SupervisorDecision,
                    system_prompt=tpl["system"],
                    user_prompt=render_prompt(
                        tpl["user"],
                        question=question,
                        has_image=bool(image_bytes),
                        doc_done=doc_done,
                        n_evidence=len(evidence),
                        maint_done=maint_done,
                        n_history=len(history),
                        has_draft=ticket_draft is not None,
                        draft_preview="aucun",
                    ),
                    max_retries=1,
                )
                n_llm += calls
                if dec.next_step == "maintenance_agent":
                    return {
                        "next": "maintenance_agent",
                        "n_llm_calls": n_llm,
                        "elapsed_active_s": elapsed + (time.monotonic() - t0),
                        "messages": msgs,
                    }
            except Exception as exc:
                logger.warning("Repli routage Python standard (%s).", exc)

        msgs.append({"role": "supervisor", "content": "Routage vers doc_agent."})
        return {
            "next": "doc_agent",
            "n_llm_calls": n_llm,
            "elapsed_active_s": elapsed + (time.monotonic() - t0),
            "messages": msgs,
        }

    # --- RÈGLE 1 : Aucune preuve récupérée -> needs_clarification ---
    if not evidence and not history:
        no_ev = MaintiDocResponse(
            status="needs_clarification",
            answer="Aucune preuve correspondante n'a été trouvée dans le manuel ni dans l'historique.",
            citations=[],
            uncertainties=["Aucune source pertinente récupérée."],
            clarification_question="Pouvez-vous préciser l'équipement, le code d'alarme ou la section recherchée ?",
        )
        msgs.append({"role": "supervisor", "content": "Aucune preuve -> ask_clarification."})
        return {
            "draft_answer": no_ev.model_dump(),
            "next": "ask_clarification",
            "elapsed_active_s": elapsed + (time.monotonic() - t0),
            "messages": msgs,
        }

    # Contrôle final des citations de la réponse candidate avant finalisation
    if draft_answer:
        validations = state.get("citation_validations") or []
        valid_cits = [
            CitationItem.model_validate(v["citation"]).model_dump()
            for v in validations
            if v.get("structural_valid")
        ]
        cleaned_draft = dict(draft_answer)
        cleaned_draft["citations"] = valid_cits

        # Si le modèle a répondu "answered" mais que toutes ses citations étaient inventées, dégrader en clarification
        if cleaned_draft.get("status") == "answered" and not valid_cits:
            cleaned_draft["status"] = "needs_clarification"
            unc = list(cleaned_draft.get("uncertainties") or [])
            unc.append("Aucune citation structurellement vérifiable n'a pu être retenue.")
            cleaned_draft["uncertainties"] = unc
            cleaned_draft["clarification_question"] = (
                cleaned_draft.get("clarification_question")
                or "Pouvez-vous préciser la référence exacte du manuel concernée ?"
            )
            return {
                "draft_answer": cleaned_draft,
                "next": "ask_clarification",
                "elapsed_active_s": elapsed + (time.monotonic() - t0),
                "messages": msgs,
            }

        if cleaned_draft.get("status") == "needs_clarification":
            return {
                "draft_answer": cleaned_draft,
                "next": "ask_clarification",
                "elapsed_active_s": elapsed + (time.monotonic() - t0),
                "messages": msgs,
            }

        return {
            "draft_answer": cleaned_draft,
            "next": "finalize",
            "elapsed_active_s": elapsed + (time.monotonic() - t0),
            "messages": msgs,
        }

    return {
        "next": "finalize",
        "elapsed_active_s": elapsed + (time.monotonic() - t0),
        "messages": msgs,
    }
