"""Gestion de la connexion Qdrant (serveur ou fallback local) et des collections."""
from __future__ import annotations

import atexit
import logging
import socket
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from rag.config import (
    TEXT_COLLECTION,
    TEXT_EMBED_DIM,
    VISUAL_COLLECTION,
    VISUAL_EMBED_DIM,
    get_qdrant_settings,
)

logger = logging.getLogger(__name__)

# Cache de connexion pour éviter le verrouillage concurrent du dossier local Qdrant
_CLIENT_CACHE: dict[tuple[str, str], tuple[QdrantClient, str]] = {}
_UNREACHABLE_URLS: set[str] = set()


def _is_tcp_endpoint_reachable(url: str, timeout: float = 0.15) -> bool:
    """Vérifie en < 150 ms si le port TCP du serveur Qdrant écoute (évite les 2s de timeout IPv6 Windows)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip()
    if not host:
        return False
    probe_host = "127.0.0.1" if host.lower() == "localhost" else host
    port = parsed.port or (443 if parsed.scheme == "https" else 6333)
    try:
        with socket.create_connection((probe_host, port), timeout=timeout):
            return True
    except OSError:
        return False


def make_deterministic_point_id(document_id: str, content_sha256: str) -> str:
    """Génère un UUID5 déterministe dérivé du document_id et du sha256 du contenu."""
    seed = f"{document_id}:{content_sha256}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def get_qdrant_client(
    url: str | None = None,
    local_path: Path | str | None = None,
    force_local: bool = False,
) -> tuple[QdrantClient, str]:
    """Connecte Qdrant sur le serveur HTTP (défaut localhost:6333) avec repli local persistant."""
    cfg_url, cfg_local = get_qdrant_settings()
    target_url = (url if url is not None else cfg_url).strip()
    target_local = Path(local_path) if local_path is not None else cfg_local
    local_only = force_local or target_url.lower() in {"", "local", "none", "file"}
    cache_key = ("local_only" if local_only else target_url, str(target_local.resolve()))

    if cache_key in _CLIENT_CACHE:
        return _CLIENT_CACHE[cache_key]

    if not local_only and target_url not in _UNREACHABLE_URLS:
        if _is_tcp_endpoint_reachable(target_url):
            try:
                remote_client = QdrantClient(url=target_url, timeout=2.0, check_compatibility=False)
                remote_client.get_collections()
                _CLIENT_CACHE[cache_key] = (remote_client, f"server ({target_url})")
                return _CLIENT_CACHE[cache_key]
            except Exception as exc:
                _UNREACHABLE_URLS.add(target_url)
                logger.info(
                    "Mode Qdrant local activé (%s) — serveur %s indisponible (%s).",
                    target_local,
                    target_url,
                    exc,
                )
        else:
            _UNREACHABLE_URLS.add(target_url)
            logger.info(
                "Mode Qdrant local activé (%s) — aucun serveur Docker actif sur %s.",
                target_local,
                target_url,
            )

    try:
        target_local.mkdir(parents=True, exist_ok=True)
        local_client = QdrantClient(path=str(target_local))
        _CLIENT_CACHE[cache_key] = (local_client, f"local ({target_local})")
        return _CLIENT_CACHE[cache_key]
    except Exception as exc:
        raise RuntimeError(
            f"Impossible d'initialiser Qdrant ni sur {target_url} ni en local dans {target_local}: {exc}"
        ) from exc


def close_cached_qdrant_clients() -> None:
    """Ferme proprement les clients Qdrant mis en cache avant l'arrêt de l'interpréteur."""
    for client, _ in list(_CLIENT_CACHE.values()):
        try:
            client.close()
        except Exception:
            pass
    _CLIENT_CACHE.clear()


atexit.register(close_cached_qdrant_clients)


def ensure_collections(client: QdrantClient, reset: bool = False) -> None:
    """Crée les collections `maintidoc_text` (1024d) et `maintidoc_visual` (512d) si absentes."""
    specs = [
        (TEXT_COLLECTION, TEXT_EMBED_DIM),
        (VISUAL_COLLECTION, VISUAL_EMBED_DIM),
    ]
    for name, dim in specs:
        exists = client.collection_exists(name)
        if exists and reset:
            client.delete_collection(name)
            exists = False
        if not exists:
            client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )


def get_indexed_document_hash(client: QdrantClient, document_id: str) -> str | None:
    """Récupère le sha256 du PDF actuellement indexé pour `document_id`, ou None si absent."""
    if not client.collection_exists(TEXT_COLLECTION):
        return None
    doc_filter = Filter(
        must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
    )
    points, _ = client.scroll(
        collection_name=TEXT_COLLECTION,
        scroll_filter=doc_filter,
        limit=1,
        with_payload=True,
        with_vectors=False,
    )
    if not points:
        return None
    payload = points[0].payload or {}
    return payload.get("document_sha256")


def delete_document_points(client: QdrantClient, document_id: str) -> None:
    """Supprime tous les points associés à `document_id` dans les deux collections."""
    doc_filter = Filter(
        must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
    )
    for col in (TEXT_COLLECTION, VISUAL_COLLECTION):
        if client.collection_exists(col):
            client.delete(
                collection_name=col,
                points_selector=FilterSelector(filter=doc_filter),
            )


def upsert_points(
    client: QdrantClient,
    collection_name: str,
    records: list[dict[str, Any]],
    vectors: list[list[float]],
) -> int:
    """Insère ou met à jour des points de manière idempotente via leurs UUID5 déterministes."""
    if not records:
        return 0
    points = [
        PointStruct(
            id=rec["point_id"],
            vector=vec,
            payload=rec["payload"],
        )
        for rec, vec in zip(records, vectors, strict=True)
    ]
    client.upsert(collection_name=collection_name, points=points)
    return len(points)


def count_collection_points(
    client: QdrantClient,
    collection_name: str,
    document_id: str | None = None,
) -> int:
    """Compte le nombre exact de points dans une collection (filtré optionnellement par document)."""
    if not client.collection_exists(collection_name):
        return 0
    count_filter = None
    if document_id:
        count_filter = Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        )
    return int(client.count(collection_name=collection_name, count_filter=count_filter, exact=True).count)


def query_vector_collection(
    client: QdrantClient,
    collection_name: str,
    query_vector: list[float],
    top_k: int = 8,
    access_groups: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Interroge une collection Qdrant avec compatibilité qdrant-client >= 1.16 (`query_points`)."""
    if not client.collection_exists(collection_name):
        return []

    q_filter = None
    if access_groups:
        q_filter = Filter(
            must=[FieldCondition(key="access_groups", match=MatchAny(any=access_groups))]
        )

    if hasattr(client, "query_points"):
        res = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        scored_points = res.points
    else:
        scored_points = client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )

    hits: list[dict[str, Any]] = []
    for rank, sp in enumerate(scored_points, start=1):
        payload = dict(sp.payload or {})
        hits.append(
            {
                "point_id": str(sp.id),
                "rank": rank,
                "score": float(sp.score or 0.0),
                **payload,
            }
        )
    return hits


def scroll_all_payloads(client: QdrantClient, collection_name: str) -> list[dict[str, Any]]:
    """Récupère l'ensemble des payloads d'une collection (utile pour l'hybride lexical BM25)."""
    if not client.collection_exists(collection_name):
        return []
    out: list[dict[str, Any]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=128,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            out.append({"point_id": str(p.id), **(p.payload or {})})
        if offset is None:
            break
    return out
