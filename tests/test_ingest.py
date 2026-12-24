"""Tests d'acceptation de l'Étape 1 : ingestion PDF, payloads Qdrant, page 8/9, top-3 AL-01 et 0 doublon."""
from __future__ import annotations

from pathlib import Path

from ingest import ingest_pdf
from rag.config import DEFAULT_PDF_PATH, TEXT_COLLECTION, VISUAL_COLLECTION, get_document_id
from rag.qdrant_store import count_collection_points, get_qdrant_client, scroll_all_payloads
from rag.retrieval import hybrid_text_search


def test_ingest_idempotence_and_payloads(tmp_path: Path) -> None:
    """Vérifie l'ingestion complète, les métadonnées, la page 8/9 et l'absence de doublons à la réingestion."""
    qdrant_dir = tmp_path / "qdrant_test_ingest"
    doc_id = get_document_id()

    # Première ingestion en mode local isolé
    first_summary = ingest_pdf(
        pdf_path=DEFAULT_PDF_PATH,
        reset=True,
        qdrant_local_path=qdrant_dir,
        force_local=True,
    )
    assert first_summary["total_text_in_qdrant"] > 20
    assert first_summary["total_visual_in_qdrant"] == 6  # Couverture + FIG-01..FIG-05

    # Réingestion du même PDF -> 0 doublon créé
    second_summary = ingest_pdf(
        pdf_path=DEFAULT_PDF_PATH,
        reset=False,
        qdrant_local_path=qdrant_dir,
        force_local=True,
    )
    assert second_summary["total_text_in_qdrant"] == first_summary["total_text_in_qdrant"]
    assert second_summary["total_visual_in_qdrant"] == first_summary["total_visual_in_qdrant"]

    client, _ = get_qdrant_client(local_path=qdrant_dir, force_local=True)
    assert count_collection_points(client, TEXT_COLLECTION, doc_id) == first_summary["total_text_in_qdrant"]
    assert count_collection_points(client, VISUAL_COLLECTION, doc_id) == 6

    all_text_payloads = scroll_all_payloads(client, TEXT_COLLECTION)
    required_keys = {
        "document_id",
        "revision",
        "page",
        "element_id",
        "type",
        "text",
        "image_path",
        "access_groups",
        "content_sha256",
    }
    for p in all_text_payloads:
        assert required_keys <= set(p.keys())
        assert p["revision"] == "1.1"
        assert "maintenance" in p["access_groups"]
        if p["type"] == "tableau":
            assert isinstance(p.get("row"), dict)

    # Page 8 (réellement vide hors pied de page) ignorée ; bloc "Conseils d'indexation" (page 9) conservé
    assert not any(p["page"] == 8 for p in all_text_payloads)
    assert any(
        p["page"] == 9 and "Conseils d'indexation" in p["text"]
        for p in all_text_payloads
    )

    # Test d'acceptation Étape 1 : la requête "AL-01" renvoie en top 3 la ligne de tableau AL-01 (page 5)
    hits = hybrid_text_search("AL-01", client=client, top_k=3)
    assert len(hits) >= 1
    assert any(
        h["page"] == 5
        and h["type"] == "tableau"
        and "AL-01" in h["text"]
        and h["element_id"] == "ALARM-TAB-01"
        for h in hits[:3]
    )
