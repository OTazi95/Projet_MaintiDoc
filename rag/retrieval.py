"""Recherche multimodale hybride (BGE-M3 dense + BM25 lexical + CLIP texte/image) et fusion RRF."""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from rag.config import PROJECT_ROOT, TEXT_COLLECTION, VISUAL_COLLECTION, get_compute_device
from rag.embeddings import encode_clip_images, encode_clip_texts, encode_texts
from rag.llm_utils import invoke_structured_json, load_prompt_template, render_prompt
from rag.qdrant_store import get_qdrant_client, query_vector_collection, scroll_all_payloads
from rag.schemas import VisualQueryReply

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)


def _tokenize_bm25(text: str) -> list[str]:
    """Tokenisation conservant les codes techniques avec tirets (ex: al-01, fig-02, inc-117)."""
    tokens: list[str] = []
    for tok in TOKEN_RE.findall((text or "").lower()):
        tokens.append(tok)
        if "-" in tok:
            tokens.extend(p for p in tok.split("-") if p)
    return tokens


def _heuristic_visual_query(question: str) -> tuple[str, bool]:
    """Construit une requête visuelle CLIP anglaise ciblée si des termes métier SAN sont reconnus."""
    q_low = (question or "").lower()
    keywords: list[str] = []
    if any(w in q_low for w in ("architecture", "fig-01", "vue globale", "serveur", "topologie")):
        keywords.append("SAN storage logical architecture servers switches controllers diagram")
    if any(w in q_low for w in ("al-01", "fabric", "zoning", "mpio", "hba", "wwpn", "chemin", "fc", "fig-02")):
        keywords.append("Fibre Channel dual fabric switches HBA multipathing diagram")
    if any(w in q_low for w in ("al-02", "al-03", "disque", "b03", "b01", "controleur", "contrôleur", "enceinte", "tiroir", "raid", "fig-03")):
        keywords.append("controllers A and B disk enclosure drives B01 B02 B03 B04 B05 B06 diagram")
    if any(w in q_low for w in ("al-04", "voyant", "orange", "rouge", "vert", "led", "alarme", "panneau", "fig-04")):
        keywords.append("front panel status LED green orange red warning indicator")
    if any(w in q_low for w in ("workflow", "ticket", "escalade", "procedure", "procédure", "approbation", "fig-05")):
        keywords.append("maintenance alert workflow validation flowchart")
    if keywords:
        return " ".join(keywords), True
    return "SAN storage maintenance technical diagram", False


def generate_visual_query(question: str, allow_llm: bool = True) -> tuple[str, int]:
    """Reformule automatiquement la question française en requête visuelle anglaise courte pour CLIP.

    Retourne `(visual_query_en, n_llm_calls)`.
    """
    heuristic_q, matched_domain = _heuristic_visual_query(question)
    # Sur CPU, si le lexique métier SAN couvre déjà exactement la demande, éviter un appel LLM superflu
    if matched_domain and get_compute_device() != "cuda":
        return heuristic_q, 0

    if allow_llm:
        try:
            tpl = load_prompt_template("visual_query_v1")
            reply, calls = invoke_structured_json(
                VisualQueryReply,
                system_prompt=tpl["system"],
                user_prompt=render_prompt(tpl["user"], question=question),
                max_retries=1,
            )
            q_en = reply.visual_query_en.strip()
            if q_en:
                return q_en, calls
        except Exception as exc:
            logger.warning("Repli heuristique pour la requête CLIP (%s).", exc)

    return heuristic_q, 0


def hybrid_text_search(
    query: str,
    client: QdrantClient | None = None,
    top_k: int = 10,
    rrf_k: int = 60,
    access_groups: list[str] | None = None,
    query_vector: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Recherche hybride dans `maintidoc_text` combinant BGE-M3 dense et BM25 lexical par RRF."""
    active_client = client or get_qdrant_client()[0]
    groups = access_groups or ["maintenance"]

    q_vec = query_vector if query_vector is not None else encode_texts([query])[0]
    dense_hits = query_vector_collection(
        active_client,
        TEXT_COLLECTION,
        query_vector=q_vec,
        top_k=max(top_k, 12),
        access_groups=groups,
    )
    if not dense_hits:
        return []

    # Branche lexicale BM25 sur le corpus autorisé de la collection texte
    all_docs = [
        d
        for d in scroll_all_payloads(active_client, TEXT_COLLECTION)
        if any(g in (d.get("access_groups") or []) for g in groups)
    ]

    bm25_hits: list[dict[str, Any]] = []
    q_tokens = _tokenize_bm25(query)
    if all_docs and q_tokens:
        tokenized_corpus = [
            _tokenize_bm25(f"{d.get('element_id', '')} {d.get('text', '')}")
            for d in all_docs
        ]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = np.asarray(bm25.get_scores(q_tokens), dtype=np.float32)
        top_indices = np.argsort(-scores)[: max(top_k, 12)]
        for rank, idx in enumerate(top_indices, start=1):
            sc = float(scores[int(idx)])
            if sc <= 0.0:
                continue
            doc = dict(all_docs[int(idx)])
            doc["rank"] = rank
            doc["bm25_score"] = sc
            bm25_hits.append(doc)

    # Fusion RRF entre dense BGE-M3 et lexical BM25 au niveau point_id
    by_pid: dict[str, dict[str, Any]] = {}
    rrf_scores: dict[str, float] = defaultdict(float)

    for h in dense_hits:
        pid = h["point_id"]
        by_pid[pid] = dict(h)
        by_pid[pid]["dense_score"] = h["score"]
        rrf_scores[pid] += 1.0 / (rrf_k + int(h["rank"]))

    for h in bm25_hits:
        pid = h["point_id"]
        if pid not in by_pid:
            by_pid[pid] = dict(h)
            by_pid[pid]["dense_score"] = 0.0
        else:
            by_pid[pid]["bm25_score"] = h["bm25_score"]
        rrf_scores[pid] += 1.0 / (rrf_k + int(h["rank"]))

    ranked_pids = sorted(
        rrf_scores,
        key=lambda pid: (-rrf_scores[pid], -float(by_pid[pid].get("dense_score", 0.0))),
    )[:top_k]

    results: list[dict[str, Any]] = []
    for rank, pid in enumerate(ranked_pids, start=1):
        item = by_pid[pid]
        item["rank"] = rank
        item["hybrid_rrf_score"] = float(rrf_scores[pid])
        results.append(item)
    return results


def visual_clip_search(
    visual_query_en: str,
    image_bytes: bytes | None = None,
    client: QdrantClient | None = None,
    top_k: int = 6,
    rrf_k: int = 60,
    access_groups: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Recherche visuelle CLIP dans `maintidoc_visual` (texte->image + image->image si photo fournie)."""
    active_client = client or get_qdrant_client()[0]
    groups = access_groups or ["maintenance"]

    txt_vec = encode_clip_texts([visual_query_en])[0]
    text_to_img_hits = query_vector_collection(
        active_client,
        VISUAL_COLLECTION,
        query_vector=txt_vec,
        top_k=top_k,
        access_groups=groups,
    )

    if not image_bytes:
        return text_to_img_hits

    img_vec = encode_clip_images([image_bytes])[0]
    img_to_img_hits = query_vector_collection(
        active_client,
        VISUAL_COLLECTION,
        query_vector=img_vec,
        top_k=top_k,
        access_groups=groups,
    )

    # Fusion RRF des branches CLIP texte->image et image->image
    by_pid: dict[str, dict[str, Any]] = {}
    scores: dict[str, float] = defaultdict(float)
    for branch in (text_to_img_hits, img_to_img_hits):
        for h in branch:
            pid = h["point_id"]
            if pid not in by_pid or h["score"] > by_pid[pid]["score"]:
                by_pid[pid] = dict(h)
            scores[pid] += 1.0 / (rrf_k + int(h["rank"]))

    ordered = sorted(scores, key=lambda pid: (-scores[pid], -by_pid[pid]["score"]))[:top_k]
    merged: list[dict[str, Any]] = []
    for rank, pid in enumerate(ordered, start=1):
        entry = by_pid[pid]
        entry["rank"] = rank
        entry["visual_rrf_score"] = float(scores[pid])
        merged.append(entry)
    return merged


def fuse_rrf_pages_and_elements(
    text_hits: list[dict[str, Any]],
    visual_hits: list[dict[str, Any]],
    k: int = 60,
) -> dict[str, list[dict[str, Any]]]:
    """Fusionne les candidats textuels et visuels par RRF à la fois par `page` ET par `element_id`."""
    page_scores: dict[int, float] = defaultdict(float)
    page_sources: dict[int, set[str]] = defaultdict(set)

    elem_scores: dict[str, float] = defaultdict(float)
    elem_pages: dict[str, int] = {}
    elem_sources: dict[str, set[str]] = defaultdict(set)

    for branch_name, hits in (("texte", text_hits), ("visuel", visual_hits)):
        best_page_rank: dict[int, int] = {}
        best_elem_rank: dict[str, int] = {}

        for h in hits:
            rank = int(h.get("rank", 1))
            page = int(h.get("page", 0))
            if page > 0:
                best_page_rank[page] = min(rank, best_page_rank.get(page, 10**9))

            # Crédit à l'element_id principal et aux figures/éléments explicitement référencés
            eids = [str(h.get("element_id", ""))] + [
                str(x) for x in (h.get("all_element_ids") or [])
            ]
            for eid in eids:
                if not eid:
                    continue
                best_elem_rank[eid] = min(rank, best_elem_rank.get(eid, 10**9))
                if eid not in elem_pages and page > 0 and eid == h.get("element_id"):
                    elem_pages[eid] = page

        for p, rnk in best_page_rank.items():
            page_scores[p] += 1.0 / (k + rnk)
            page_sources[p].add(branch_name)

        for eid, rnk in best_elem_rank.items():
            elem_scores[eid] += 1.0 / (k + rnk)
            elem_sources[eid].add(branch_name)

    # Compléter la page des figures connues depuis les hits visuels
    for vh in visual_hits:
        eid = str(vh.get("element_id", ""))
        if eid and int(vh.get("page", 0)) > 0:
            elem_pages[eid] = int(vh["page"])

    pages_ranked = [
        {
            "page": p,
            "rrf_score": round(page_scores[p], 6),
            "sources": sorted(page_sources[p]),
        }
        for p in sorted(page_scores, key=lambda x: (-page_scores[x], x))
    ]
    elements_ranked = [
        {
            "element_id": eid,
            "page": elem_pages.get(eid, 0),
            "rrf_score": round(elem_scores[eid], 6),
            "sources": sorted(elem_sources[eid]),
        }
        for eid in sorted(elem_scores, key=lambda x: (-elem_scores[x], x))
    ]
    return {"pages": pages_ranked, "elements": elements_ranked}


def resolve_image_path(rel_or_abs: str | None) -> Path | None:
    """Résout un chemin d'image stocké dans le payload en chemin absolu valide."""
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    if p.is_Absolute() if hasattr(p, "is_Absolute") else p.is_absolute():
        return p if p.is_file() else None
    candidate = PROJECT_ROOT / p
    return candidate if candidate.is_file() else None


def build_vlm_context(
    reranked_texts: list[dict[str, Any]],
    visual_hits: list[dict[str, Any]],
    rrf_result: dict[str, list[dict[str, Any]]],
    max_images: int = 2,
    max_chars: int | None = None,
    top_pages: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construit le paquet borné de preuves (extraits + max 1-2 images originales) pour le VLM."""
    is_cuda = get_compute_device() == "cuda"
    if max_chars is None:
        max_chars = 6500 if is_cuda else 2600
    max_text_items = 8 if is_cuda else 6
    selected_pages = {item["page"] for item in rrf_result["pages"][:top_pages]}
    top_elements = {item["element_id"] for item in rrf_result["elements"][:8]}

    # Exclure les lignes du jeu d'évaluation (P07-Qxx) et de l'index annexe (P09-ANNEXE) tant que des preuves métier existent
    non_meta = [
        h
        for h in reranked_texts
        if not re.match(r"^(?:P\d+-Q\d+|P09-ANNEXE-)", str(h.get("element_id", "")))
    ]
    ordered_texts = non_meta if non_meta else reranked_texts

    chosen_texts: list[dict[str, Any]] = []
    used_chars = 0

    # Conserver les meilleurs candidats rerankés (en priorisant les pages/éléments retenus, sans perdre le top-2 métier)
    for idx, hit in enumerate(ordered_texts):
        if len(chosen_texts) >= max_text_items:
            break
        if idx >= 3 and hit.get("page") not in selected_pages and hit.get("element_id") not in top_elements:
            continue
        if used_chars >= max_chars:
            break
        raw_txt = str(hit.get("text", "")).strip()
        if not raw_txt:
            continue
        clipped = raw_txt[: min(1800, max_chars - used_chars)]
        entry = dict(hit)
        entry["text"] = clipped
        chosen_texts.append(entry)
        used_chars += len(clipped)

    # Sélection des schémas originaux pertinents (en priorisant les pages des meilleures preuves métier retenues)
    chosen_images: list[dict[str, Any]] = []
    top_text_pages = {int(t.get("page", 0)) for t in chosen_texts[:3] if int(t.get("page", 0)) not in (0, 7, 9)}
    schema_hits = [v for v in visual_hits if str(v.get("element_id", "")).startswith("FIG-")]
    ordered_visuals = sorted(
        schema_hits or visual_hits,
        key=lambda v: (
            0 if int(v.get("page", 0)) in top_text_pages else 1,
            0 if v.get("element_id") in top_elements else 1,
            0 if v.get("page") in selected_pages else 1,
            int(v.get("rank", 99)),
        ),
    )
    for v in ordered_visuals:
        if len(chosen_images) >= max_images:
            break
        if v.get("page") in selected_pages or v.get("element_id") in top_elements or int(v.get("page", 0)) in top_text_pages:
            abs_p = resolve_image_path(v.get("image_path"))
            if abs_p is not None:
                v_copy = dict(v)
                v_copy["abs_image_path"] = str(abs_p)
                chosen_images.append(v_copy)

    return chosen_texts, chosen_images
