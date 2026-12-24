"""Tests de l'Étape 2 : recherche hybride + CLIP, RRF page/element_id, reranker, citations et Agent Doc seul."""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from agents.doc_agent import run_doc_agent_standalone
from ingest import ingest_pdf
from rag.citations import validate_citations_two_level
from rag.config import DEFAULT_PDF_PATH
from rag.qdrant_store import get_qdrant_client
from rag.rerank import rerank_text_candidates
from rag.retrieval import (
    fuse_rrf_pages_and_elements,
    generate_visual_query,
    hybrid_text_search,
    visual_clip_search,
)
from rag.schemas import CitationItem


def test_retrieval_rrf_rerank_and_citations() -> None:
    """Vérifie la recherche multimodale, la fusion RRF double, le reranker (on/off) et les citations."""
    # S'assurer que l'index principal du projet est peuplé
    ingest_pdf(pdf_path=DEFAULT_PDF_PATH, reset=False, skip_if_unchanged=True)
    client, _ = get_qdrant_client()

    question = "Que signifie AL-01 ?"
    vis_q, _ = generate_visual_query(question, allow_llm=True)
    assert isinstance(vis_q, str) and len(vis_q) >= 3

    t_hits = hybrid_text_search(question, client=client, top_k=10)
    assert len(t_hits) >= 3

    # Test recherche visuelle texte->image ET image->image (mini image orange)
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(230, 140, 20)).save(buf, format="PNG")
    v_hits = visual_clip_search(vis_q, image_bytes=buf.getvalue(), client=client, top_k=5)
    assert len(v_hits) >= 1

    # Fusion RRF par page ET par element_id
    rrf = fuse_rrf_pages_and_elements(t_hits, v_hits)
    assert len(rrf["pages"]) >= 1
    assert len(rrf["elements"]) >= 1
    assert any(p["page"] == 5 for p in rrf["pages"][:3])

    # Reranker activé puis désactivé
    reranked_on = rerank_text_candidates(question, t_hits, top_n=5, enabled=True)
    reranked_off = rerank_text_candidates(question, t_hits, top_n=5, enabled=False)
    assert len(reranked_on) == 5 and reranked_on[0]["rerank_score"] is not None
    assert len(reranked_off) == 5 and reranked_off[0]["rerank_score"] is None

    # Validation des citations : 1 vraie citation + 1 citation inventée
    cits = [
        CitationItem(document_id="SAN-MAN-001", page=5, element_id="ALARM-TAB-01"),
        CitationItem(document_id="SAN-MAN-001", page=99, element_id="FIG-99"),
    ]
    validations, _ = validate_citations_two_level(
        answer="Le code AL-01 (Orange) correspond à un chemin Fibre Channel dégradé ; il faut vérifier DIAG-FC-01 et FIG-02.",
        citations=cits,
        retrieved_evidence=reranked_on,
        use_llm_support=True,
        remaining_llm_budget=1,
    )
    assert validations[0].structural_valid is True
    assert validations[0].support_status in {"oui", "partiel"}
    assert validations[1].structural_valid is False
    assert validations[1].support_status == "non"


def test_doc_agent_standalone_al01() -> None:
    """Vérifie le fonctionnement de l'Agent Documentaire seul (hors LangGraph) sur AL-01."""
    ingest_pdf(pdf_path=DEFAULT_PDF_PATH, reset=False, skip_if_unchanged=True)
    res = run_doc_agent_standalone("Que signifie AL-01 ?")
    draft = res["draft_answer"]
    assert draft["status"] == "answered"
    assert any(
        c["page"] == 5 and c["element_id"] in {"ALARM-TAB-01", "AL-01"}
        for c in draft["citations"]
    )
