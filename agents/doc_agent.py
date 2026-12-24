"""Agent Documentaire : seul composant autorisé à interroger Qdrant et à appeler le VLM documentaire."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from agents.maintenance_agent import is_ticket_draft_request
from agents.state import MaintiDocState
from rag.citations import validate_citations_two_level
from rag.config import MAX_LLM_CALLS, get_compute_device
from rag.llm_utils import invoke_structured_json, load_prompt_template, render_prompt
from rag.rerank import rerank_text_candidates
from rag.retrieval import (
    build_vlm_context,
    fuse_rrf_pages_and_elements,
    generate_visual_query,
    hybrid_text_search,
    visual_clip_search,
)
from rag.schemas import CitationItem, CitationValidation, MaintiDocResponse

logger = logging.getLogger(__name__)

VISUAL_INSPECTION_RE = re.compile(
    r"\b(?:fig-\d+|figures?|sch[ée]mas?|diagrammes?|illustrations?|images?|photos?|"
    r"visuel(?:lement)?|que\s+montre|d[ée]cri(?:s|re|vez))\b",
    re.IGNORECASE,
)

_OCR_ENGINE: Any | None = None
_DIAGRAM_OCR_CACHE: dict[str, str] = {}


def _get_diagram_ocr_labels(abs_image_path: str) -> str:
    """Extrait une seule fois par schéma les étiquettes texte (RapidOCR ~0.15s) pour enrichir le contexte."""
    global _OCR_ENGINE
    if abs_image_path in _DIAGRAM_OCR_CACHE:
        return _DIAGRAM_OCR_CACHE[abs_image_path]
    try:
        from rapidocr_onnxruntime import RapidOCR

        if _OCR_ENGINE is None:
            _OCR_ENGINE = RapidOCR()
        result, _ = _OCR_ENGINE(abs_image_path)
        labels = " | ".join(
            str(item[1]).strip() for item in (result or []) if len(item) >= 2 and str(item[1]).strip()
        )
    except Exception:
        labels = ""
    _DIAGRAM_OCR_CACHE[abs_image_path] = labels
    return labels


@tool
def search_text(
    query: str,
    top_k: int = 10,
    access_groups: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Recherche hybride (BGE-M3 dense + BM25 lexical) dans la collection Qdrant `maintidoc_text`."""
    return hybrid_text_search(query=query, top_k=top_k, access_groups=access_groups)


@tool
def search_visual(
    visual_query_en: str,
    image_bytes: bytes | None = None,
    top_k: int = 6,
    access_groups: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Recherche visuelle CLIP dans la collection Qdrant `maintidoc_visual` (texte et/ou photo)."""
    return visual_clip_search(
        visual_query_en=visual_query_en,
        image_bytes=image_bytes,
        top_k=top_k,
        access_groups=access_groups,
    )


@tool
def fuse_and_rerank(
    query: str,
    text_hits: list[dict[str, Any]],
    visual_hits: list[dict[str, Any]],
    use_reranker: bool = True,
    max_images: int = 1,
    use_adapted_reranker: bool = False,
) -> dict[str, Any]:
    """Applique la fusion RRF (par page et par element_id) puis le reranker BAAI/bge-reranker-v2-m3."""
    rrf = fuse_rrf_pages_and_elements(text_hits=text_hits, visual_hits=visual_hits)
    reranked_texts = rerank_text_candidates(
        query=query,
        candidates=text_hits,
        top_n=8,
        enabled=use_reranker,
        use_adapted=use_adapted_reranker,
    )
    selected_texts, selected_images = build_vlm_context(
        reranked_texts=reranked_texts,
        visual_hits=visual_hits,
        rrf_result=rrf,
        max_images=max_images,
    )
    return {
        "rrf": rrf,
        "selected_texts": selected_texts,
        "selected_images": selected_images,
    }


@tool
def analyze_with_vlm(
    question: str,
    selected_texts: list[dict[str, Any]],
    selected_images: list[dict[str, Any]],
    mcp_history: list[dict[str, Any]] | None = None,
    user_image_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Synthétise une réponse structurée avec l'instance partagée ChatOllama (VLM) à partir des preuves."""
    evidence_lines: list[str] = []
    allowed_sources: list[dict[str, Any]] = []

    for item in selected_texts:
        doc_id = str(item.get("document_id", "SAN-MAN-001"))
        page = int(item.get("page", 1))
        eid = str(item.get("element_id", ""))
        kind = str(item.get("type", "texte"))
        evidence_lines.append(
            f"[SOURCE document_id={doc_id} | page={page} | element_id={eid} | type={kind}]\n"
            f"{item.get('text', '')}"
        )
        allowed_sources.append({"document_id": doc_id, "page": page, "element_id": eid})

    image_blobs: list[bytes] = []
    if user_image_bytes:
        image_blobs.append(user_image_bytes)

    # Sur CPU sans GPU, l'encodeur visuel ViT ajoute ~60-90s par schéma : on ne transmet les pixels bruts
    # des figures PDF que sur CUDA, si forcé par variable d'env, ou si la question porte sur un schéma/visuel.
    send_pdf_pixels = (
        get_compute_device() == "cuda"
        or os.getenv("MAINTIDOC_FORCE_VLM_IMAGES", "0").strip() == "1"
        or bool(VISUAL_INSPECTION_RE.search(question or ""))
    )

    for img in selected_images:
        doc_id = str(img.get("document_id", "SAN-MAN-001"))
        page = int(img.get("page", 1))
        eid = str(img.get("element_id", ""))
        abs_p = img.get("abs_image_path")
        if send_pdf_pixels and abs_p and Path(abs_p).is_file():
            image_blobs.append(Path(abs_p).read_bytes())
        ocr_labels = _get_diagram_ocr_labels(str(abs_p)) if (abs_p and Path(abs_p).is_file()) else ""
        ocr_suffix = f"\nÉtiquettes visibles dans le schéma ({eid}) : {ocr_labels}" if ocr_labels else ""
        evidence_lines.append(
            f"[SOURCE document_id={doc_id} | page={page} | element_id={eid} | type=image]\n"
            f"Schéma original joint ({eid}) : {img.get('text', '')}{ocr_suffix}"
        )
        allowed_sources.append({"document_id": doc_id, "page": page, "element_id": eid})

    for hist in mcp_history or []:
        tid = str(hist.get("ticket_id", ""))
        if not tid:
            continue
        desc = (
            f"Ticket {tid} ({hist.get('date', '')}) — Actif: {hist.get('asset', '')} — "
            f"Observation: {hist.get('observation', hist.get('description', ''))} — "
            f"Statut: {hist.get('status', '')}"
        )
        evidence_lines.append(
            f"[SOURCE document_id=MCP | page=0 | element_id={tid} | type=historique_mcp]\n{desc}"
        )
        allowed_sources.append({"document_id": "MCP", "page": 0, "element_id": tid})

    tpl = load_prompt_template("answer_v1")
    user_prompt = render_prompt(
        tpl["user"],
        question=question,
        has_user_image="oui" if user_image_bytes else "non",
        evidence_block="\n\n".join(evidence_lines),
        allowed_sources_json=json.dumps(allowed_sources, ensure_ascii=False),
    )

    parsed_resp, calls_used = invoke_structured_json(
        MaintiDocResponse,
        system_prompt=tpl["system"],
        user_prompt=user_prompt,
        image_blobs=image_blobs if image_blobs else None,
        max_retries=1,
    )
    return {
        "response": parsed_resp.model_dump(),
        "llm_calls": calls_used,
    }


# Liste officielle des outils LangChain exposés à l'Agent Documentaire
DOC_AGENT_TOOLS = [search_text, search_visual, fuse_and_rerank, analyze_with_vlm]


def run_doc_agent_standalone(
    question: str,
    image_bytes: bytes | None = None,
    mcp_history: list[dict[str, Any]] | None = None,
    use_reranker: bool = True,
    max_images: int = 1,
    current_llm_calls: int = 0,
    validate_citations_with_llm: bool = True,
    evidence_only: bool = False,
    access_groups: list[str] | None = None,
    use_adapted_reranker: bool = False,
) -> dict[str, Any]:
    """Exécute séquentiellement l'Agent Documentaire (utilisable seul hors LangGraph ou dans le nœud)."""
    llm_calls = 0
    groups = access_groups if access_groups is not None else ["maintenance"]

    # 1. Recherche hybride textuelle Qdrant EN PREMIER (BGE-M3 tourne avant tout chargement d'Ollama)
    text_hits = search_text.invoke({"query": question, "top_k": 10, "access_groups": groups})

    # 2. Reformulation automatique de la requête visuelle en anglais puis recherche CLIP (580 Mo)
    allow_vis_llm = (current_llm_calls + llm_calls + 2) <= MAX_LLM_CALLS and not evidence_only
    visual_query_en, vis_calls = generate_visual_query(question, allow_llm=allow_vis_llm)
    llm_calls += vis_calls

    visual_hits = search_visual.invoke(
        {
            "visual_query_en": visual_query_en,
            "image_bytes": image_bytes,
            "top_k": 6,
            "access_groups": groups,
        }
    )

    # 3. Fusion RRF (page + element_id) et reranking BGE multilingue
    fused = fuse_and_rerank.invoke(
        {
            "query": question,
            "text_hits": text_hits,
            "visual_hits": visual_hits,
            "use_reranker": use_reranker,
            "max_images": max_images,
            "use_adapted_reranker": use_adapted_reranker,
        }
    )
    selected_texts: list[dict[str, Any]] = fused["selected_texts"]
    selected_images: list[dict[str, Any]] = fused["selected_images"]
    rrf_result: dict[str, Any] = fused["rrf"]

    combined_evidence: list[dict[str, Any]] = [*selected_texts, *selected_images]
    for h in mcp_history or []:
        tid = str(h.get("ticket_id", ""))
        if tid:
            combined_evidence.append(
                {
                    "document_id": "MCP",
                    "page": 0,
                    "element_id": tid,
                    "all_element_ids": [tid],
                    "type": "mcp_history",
                    "text": f"{tid} | {h.get('asset', '')} | {h.get('observation', '')}",
                }
            )

    if not combined_evidence:
        empty_resp = MaintiDocResponse(
            status="needs_clarification",
            answer="Aucune preuve pertinente n'a été trouvée dans le manuel autorisé.",
            citations=[],
            uncertainties=["Corpus documentaire vide ou hors sujet pour cette question."],
            clarification_question="Pouvez-vous préciser l'identifiant d'équipement, le code d'alarme ou la section visée ?",
        )
        return {
            "visual_query_en": visual_query_en,
            "rrf_fusion": rrf_result,
            "evidence": [],
            "draft_answer": empty_resp.model_dump(),
            "citation_validations": [],
            "llm_calls": llm_calls,
        }

    if evidence_only:
        cits: list[CitationItem] = []
        seen_keys: set[tuple[str, int, str]] = set()
        for ev in [*selected_texts[:3], *selected_images[:1]]:
            doc_id = str(ev.get("document_id", "SAN-MAN-001"))
            page = int(ev.get("page", 1))
            eid = str(ev.get("element_id", ""))
            if eid and (doc_id, page, eid) not in seen_keys:
                seen_keys.add((doc_id, page, eid))
                cits.append(CitationItem(document_id=doc_id, page=page, element_id=eid))
        prep_resp = MaintiDocResponse(
            status="ticket_draft",
            answer="Preuves documentaires rassemblées pour la préparation du brouillon de ticket.",
            citations=cits,
            uncertainties=[],
        )
        prep_vals = [
            CitationValidation(
                citation=c,
                structural_valid=True,
                support_status="oui",
                reason="Source documentaire sélectionnée pour le brouillon de ticket.",
            ).model_dump()
            for c in cits
        ]
        return {
            "visual_query_en": visual_query_en,
            "rrf_fusion": rrf_result,
            "evidence": combined_evidence,
            "draft_answer": prep_resp.model_dump(),
            "citation_validations": prep_vals,
            "llm_calls": llm_calls,
        }

    # 4. Analyse multimodale avec le VLM
    vlm_out = analyze_with_vlm.invoke(
        {
            "question": question,
            "selected_texts": selected_texts,
            "selected_images": selected_images,
            "mcp_history": mcp_history or [],
            "user_image_bytes": image_bytes,
        }
    )
    llm_calls += int(vlm_out["llm_calls"])
    draft_dict: dict[str, Any] = vlm_out["response"]

    # 5. Validation à deux niveaux des citations (structurelle + soutien LLM/lexical selon budget restant)
    citations_objs = [CitationItem.model_validate(c) for c in draft_dict.get("citations", [])]
    remaining_budget = max(0, MAX_LLM_CALLS - (current_llm_calls + llm_calls))
    validations, val_calls = validate_citations_two_level(
        answer=str(draft_dict.get("answer", "")),
        citations=citations_objs,
        retrieved_evidence=combined_evidence,
        use_llm_support=validate_citations_with_llm and remaining_budget > 0,
        remaining_llm_budget=min(2, remaining_budget),
    )
    llm_calls += val_calls

    return {
        "visual_query_en": visual_query_en,
        "rrf_fusion": rrf_result,
        "evidence": combined_evidence,
        "draft_answer": draft_dict,
        "citation_validations": [v.model_dump() for v in validations],
        "llm_calls": llm_calls,
    }


def doc_agent_node(state: MaintiDocState) -> dict[str, Any]:
    """Nœud LangGraph de l'Agent Documentaire."""
    t0 = time.monotonic()
    question = state.get("question", "")
    res = run_doc_agent_standalone(
        question=question,
        image_bytes=state.get("image_bytes"),
        mcp_history=state.get("history") or [],
        use_reranker=bool(state.get("use_reranker", True)),
        max_images=int(state.get("max_images", 1)),
        current_llm_calls=int(state.get("n_llm_calls", 0)),
        evidence_only=is_ticket_draft_request(question),
        access_groups=state.get("access_groups"),
        use_adapted_reranker=bool(state.get("use_adapted_reranker", False)),
    )
    dt = time.monotonic() - t0
    msgs = list(state.get("messages") or [])
    msgs.append(
        {
            "role": "doc_agent",
            "content": f"Recherche Qdrant terminée ({len(res['evidence'])} preuves, requête CLIP='{res['visual_query_en']}').",
        }
    )
    return {
        "evidence": res["evidence"],
        "draft_answer": res["draft_answer"],
        "citation_validations": res["citation_validations"],
        "rrf_fusion": res["rrf_fusion"],
        "visual_query_en": res["visual_query_en"],
        "n_llm_calls": int(state.get("n_llm_calls", 0)) + int(res["llm_calls"]),
        "elapsed_active_s": float(state.get("elapsed_active_s", 0.0)) + dt,
        "doc_done": True,
        "messages": msgs,
    }
