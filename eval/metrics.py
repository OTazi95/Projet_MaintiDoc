"""Métriques de recherche d'information pour MaintiDoc (Étape 6) : Recall@k, nDCG@k et MRR@k."""
from __future__ import annotations

import math
from typing import Any


def _norm(eid: str) -> str:
    """Normalise un identifiant d'élément pour la comparaison."""
    return (eid or "").strip().upper()


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    """Calcule Recall@k : proportion des références attendues présentes dans le top-k."""
    rel = {_norm(r) for r in relevant_ids if _norm(r)}
    if not rel:
        return 0.0
    top_k = {_norm(x) for x in retrieved_ids[:k] if _norm(x)}
    return len(rel & top_k) / float(len(rel))


def mrr_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    """Calcule le Reciprocal Rank (MRR@k) du premier élément pertinent trouvé dans le top-k."""
    rel = {_norm(r) for r in relevant_ids if _norm(r)}
    if not rel:
        return 0.0
    for rank, item in enumerate(retrieved_ids[:k], start=1):
        if _norm(item) in rel:
            return 1.0 / float(rank)
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    """Calcule le Normalized Discounted Cumulative Gain binaire (nDCG@k) sans compter de doublons."""
    rel = {_norm(r) for r in relevant_ids if _norm(r)}
    if not rel:
        return 0.0

    dcg = 0.0
    seen: set[str] = set()
    for rank, item in enumerate(retrieved_ids[:k], start=1):
        norm_item = _norm(item)
        if norm_item in rel and norm_item not in seen:
            seen.add(norm_item)
            dcg += 1.0 / math.log2(rank + 1.0)

    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def expand_hit_identifiers(hits: list[dict[str, Any]]) -> list[str]:
    """Extrait la liste ordonnée des identifiants uniques (element_id + alias de page/ligne) des hits."""
    ordered: list[str] = []
    for h in hits:
        candidates = [str(h.get("element_id", ""))] + [
            str(a) for a in (h.get("all_element_ids") or [])
        ]
        # Garder un représentant pertinent par rang de hit
        chosen = ""
        for c in candidates:
            cn = _norm(c)
            if cn and cn not in ordered:
                chosen = cn
                break
        if chosen:
            ordered.append(chosen)
        else:
            ordered.append(f"UNMATCHED_{len(ordered)}")
    return ordered


def select_best_id_per_hit(hits: list[dict[str, Any]], relevant_ids: set[str]) -> list[str]:
    """Représente chaque point récupéré (1 rang = 1 point) par son ID correspondant s'il porte l'alias attendu."""
    rel = {_norm(r) for r in relevant_ids if _norm(r)}
    ranked_ids: list[str] = []
    for idx, h in enumerate(hits):
        all_ids = {_norm(str(h.get("element_id", "")))} | {
            _norm(str(x)) for x in (h.get("all_element_ids") or [])
        }
        matched = rel & all_ids
        if matched:
            # Préférer un ID pertinent non encore vu à un rang supérieur
            unseen = [m for m in sorted(matched) if m not in ranked_ids]
            ranked_ids.append(unseen[0] if unseen else sorted(matched)[0])
        else:
            primary = _norm(str(h.get("element_id", ""))) or f"HIT_{idx}"
            ranked_ids.append(primary)
    return ranked_ids


def aggregate_ranking_metrics(
    per_query_rankings: list[tuple[list[dict[str, Any]], set[str]]],
) -> dict[str, float]:
    """Calcule la moyenne de Recall@5, nDCG@5 et MRR@10 sur un lot de requêtes annotées."""
    if not per_query_rankings:
        return {"recall_at_5": 0.0, "ndcg_at_5": 0.0, "mrr_at_10": 0.0}

    recalls, ndcgs, mrrs = [], [], []
    for hits, rel_set in per_query_rankings:
        ranked_ids = select_best_id_per_hit(hits, rel_set)
        recalls.append(recall_at_k(ranked_ids, rel_set, k=5))
        ndcgs.append(ndcg_at_k(ranked_ids, rel_set, k=5))
        mrrs.append(mrr_at_k(ranked_ids, rel_set, k=10))

    n = float(len(per_query_rankings))
    return {
        "recall_at_5": round(sum(recalls) / n, 4),
        "ndcg_at_5": round(sum(ndcgs) / n, 4),
        "mrr_at_10": round(sum(mrrs) / n, 4),
    }
