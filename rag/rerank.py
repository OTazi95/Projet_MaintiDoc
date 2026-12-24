"""Reranker multilingue BAAI/bge-reranker-v2-m3 désactivable par option, supportant l'adaptateur fine-tuné.

Sur Windows/CPU à mémoire virtuelle contrainte, l'inférence du CrossEncoder (560M) s'exécute dans un
sous-processus éphémère dédié afin que son empreinte C++ (~2,3 Go) ne s'additionne jamais à celle de BGE-M3
déjà mis en cache dans le processus principal.
"""
from __future__ import annotations

import concurrent.futures
import logging
import multiprocessing
from pathlib import Path
from typing import Any

from rag.config import DATA_DIR, RERANKER_MODEL, get_compute_device, get_free_commit_mb
from rag.llm_utils import unload_ollama_if_low_commit

logger = logging.getLogger(__name__)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

DEFAULT_ADAPTER_PATH = DATA_DIR / "models" / "reranker_adapter.pt"


def release_reranker(force_if_tight_ram: bool = False) -> None:
    """No-op de compatibilité : l'exécution en sous-processus restitue immédiatement 100 % de la RAM à l'OS."""


def force_release_reranker() -> None:
    """No-op de compatibilité."""


def _worker_score_pairs(
    pairs: list[tuple[str, str]],
    device: str,
    use_adapted: bool,
    adapter_path_str: str,
) -> list[float]:
    """Charge le CrossEncoder (et la tête adaptée si demandée), score les paires puis restitue la RAM."""
    import os

    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    import torch
    from sentence_transformers import CrossEncoder

    free_mb = get_free_commit_mb()
    tight_ram = free_mb is not None and free_mb < 2500.0
    dtype = torch.bfloat16 if (device == "cuda" or tight_ram) else torch.float32
    try:
        ce = CrossEncoder(
            RERANKER_MODEL,
            device=device,
            max_length=256,
            model_kwargs={"dtype": dtype},
            local_files_only=True,
        )
    except Exception:
        ce = CrossEncoder(
            RERANKER_MODEL,
            device=device,
            max_length=256,
            model_kwargs={"dtype": dtype},
        )

    adapter_p = Path(adapter_path_str)
    if use_adapted and adapter_p.is_file() and hasattr(ce.model, "classifier"):
        state = torch.load(adapter_p, map_location=device, weights_only=True)
        ce.model.classifier.load_state_dict(state["classifier"])
        ce.model.classifier.to(dtype=dtype)

    scores = ce.predict(pairs, batch_size=10, show_progress_bar=False)
    return [float(s) for s in scores]


def score_pairs_isolated(
    pairs: list[tuple[str, str]],
    use_adapted: bool = False,
    adapter_path: Path | None = None,
) -> list[float]:
    """Score une liste de paires (requête, passage) dans un sous-processus mémoire isolé."""
    if not pairs:
        return []
    unload_ollama_if_low_commit(min_free_mb=5500.0)
    target_adapter = str(adapter_path or DEFAULT_ADAPTER_PATH)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx, max_tasks_per_child=1) as pool:
        return pool.submit(
            _worker_score_pairs,
            pairs,
            get_compute_device(),
            use_adapted,
            target_adapter,
        ).result()


def rerank_text_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    top_n: int = 8,
    enabled: bool = True,
    use_adapted: bool = False,
    adapter_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Reclasse les 8-10 candidats textuels avec BAAI/bge-reranker-v2-m3 (d'origine ou adapté)."""
    if not candidates:
        return []

    pool = [dict(c) for c in candidates[:10]]
    if not enabled:
        for idx, item in enumerate(pool[:top_n], start=1):
            item["rerank_score"] = None
            item["rank"] = idx
        return pool[:top_n]

    pairs = [(query, str(c.get("text", ""))) for c in pool]
    scores = score_pairs_isolated(pairs, use_adapted=use_adapted, adapter_path=adapter_path)

    for item, sc in zip(pool, scores, strict=True):
        item["rerank_score"] = float(sc)

    pool.sort(key=lambda x: float(x.get("rerank_score", -1e9)), reverse=True)
    reranked = pool[:top_n]
    for idx, item in enumerate(reranked, start=1):
        item["rank"] = idx
    return reranked
