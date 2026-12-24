"""Validation des citations à deux niveaux : (a) structurelle et (b) soutien LLM avec fallback lexical."""
from __future__ import annotations

import logging
import re
from typing import Any

from rag.llm_utils import invoke_structured_json, load_prompt_template, render_prompt
from rag.schemas import CitationItem, CitationValidation, EvidenceSupportReply

logger = logging.getLogger(__name__)

STOPWORDS_FR = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "et", "ou", "a", "au",
    "aux", "en", "dans", "sur", "pour", "par", "avec", "sans", "est", "sont", "ce",
    "cette", "ces", "qui", "que", "quoi", "ne", "pas", "plus", "il", "elle", "on",
    "se", "son", "sa", "ses", "leur", "leurs", "nous", "vous", "etre", "avoir",
}
WORD_RE = re.compile(r"[a-z0-9àâçéèêëîïôûùüÿñæœ]{3,}", re.IGNORECASE)


def _content_tokens(text: str) -> set[str]:
    """Extrait les mots significatifs d'un texte français pour le recoupement lexical."""
    return {
        w.lower()
        for w in WORD_RE.findall(text or "")
        if w.lower() not in STOPWORDS_FR
    }


def lexical_support_fallback(answer: str, excerpt: str) -> tuple[str, str]:
    """Évalue par recoupement lexical si l'extrait soutient l'affirmation (fallback déterministe)."""
    ans_tokens = _content_tokens(answer)
    exc_tokens = _content_tokens(excerpt)
    if not ans_tokens or not exc_tokens:
        return "non", "Recoupement lexical impossible (texte vide)."

    shared = ans_tokens & exc_tokens
    # Ratio rapporté à la taille du plus petit ensemble pour gérer les lignes de tableau courtes
    denom = max(1, min(len(ans_tokens), len(exc_tokens)))
    overlap = len(shared) / denom

    if len(shared) >= 3 or overlap >= 0.35:
        return "oui", f"Recoupement lexical fort ({len(shared)} termes communs)."
    if len(shared) >= 1 and overlap >= 0.15:
        return "partiel", f"Recoupement lexical partiel ({len(shared)} terme(s) commun(s))."
    return "non", "Aucun recoupement lexical significatif avec l'extrait."


def _normalize_id(eid: str) -> str:
    """Normalise un identifiant de citation (ex: 'Section 4' -> 'SECTION-4')."""
    clean = re.sub(r"\s+", "-", (eid or "").strip().upper())
    return clean


def find_matching_evidence(
    citation: CitationItem,
    retrieved_evidence: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Niveau (a) — Vérifie structurellement que (element_id, page) existe dans les preuves récupérées."""
    target_id = _normalize_id(citation.element_id)
    target_page = int(citation.page)

    for ev in retrieved_evidence:
        ev_page = int(ev.get("page", 0))
        primary_id = _normalize_id(str(ev.get("element_id", "")))
        alias_ids = {_normalize_id(str(x)) for x in (ev.get("all_element_ids") or [])}
        alias_ids.add(primary_id)

        # Cas d'une preuve issue du serveur MCP (INC-xxx, page 0 ou page 7 si croisée)
        if ev.get("type") == "mcp_history" and target_id in alias_ids:
            return ev

        if ev_page == target_page and target_id in alias_ids:
            return ev

    return None


def validate_citations_two_level(
    answer: str,
    citations: list[CitationItem],
    retrieved_evidence: list[dict[str, Any]],
    use_llm_support: bool = True,
    remaining_llm_budget: int = 2,
) -> tuple[list[CitationValidation], int]:
    """Valide chaque citation au niveau structurel (a) puis de soutien sémantique (b).

    Retourne `(validations, llm_calls_used)`.
    """
    results: list[CitationValidation] = []
    llm_calls_used = 0
    tpl = load_prompt_template("evidence_check_v1") if use_llm_support else None

    for cit in citations:
        matched = find_matching_evidence(cit, retrieved_evidence)
        if matched is None:
            results.append(
                CitationValidation(
                    citation=cit,
                    structural_valid=False,
                    support_status="non",
                    reason=(
                        f"Référence ({cit.element_id}, page {cit.page}) absente "
                        "des preuves réellement récupérées."
                    ),
                )
            )
            continue

        excerpt = str(matched.get("text", "")).strip()
        # Pour une image/schéma, enrichir avec sa légende et son identifiant
        if matched.get("type") == "image":
            excerpt = f"Schéma {matched.get('element_id')} (page {matched.get('page')}) : {excerpt}"

        sup_status, sup_reason = lexical_support_fallback(answer, excerpt)
        # Si le recoupement lexical direct prouve déjà un soutien fort ("oui"), éviter un appel LLM redondant
        if sup_status == "oui":
            results.append(
                CitationValidation(
                    citation=cit,
                    structural_valid=True,
                    support_status="oui",
                    reason=sup_reason,
                )
            )
            continue

        if use_llm_support and tpl is not None and llm_calls_used < remaining_llm_budget:
            try:
                label = f"{cit.document_id} p.{cit.page} {cit.element_id}"
                reply, calls = invoke_structured_json(
                    EvidenceSupportReply,
                    system_prompt=tpl["system"],
                    user_prompt=render_prompt(
                        tpl["user"],
                        answer=answer,
                        citation_label=label,
                        excerpt=excerpt[:1500],
                    ),
                    max_retries=1,
                )
                llm_calls_used += calls
                results.append(
                    CitationValidation(
                        citation=cit,
                        structural_valid=True,
                        support_status=reply.support,
                        reason=reply.justification or "Vérifié par le modèle.",
                    )
                )
                continue
            except Exception as exc:
                logger.warning("Fallback lexical activé pour la citation %s (%s).", cit.element_id, exc)

        results.append(
            CitationValidation(
                citation=cit,
                structural_valid=True,
                support_status=sup_status,  # type: ignore[arg-type]
                reason=sup_reason,
            )
        )

    return results, llm_calls_used
