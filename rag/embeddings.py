"""Encodeurs d'embeddings BGE-M3 (1024d) et CLIP ViT-B/32 (512d) isolés en mémoire.

Sur machine 16 Go faisant cohabiter Docker Desktop (Qdrant) et Ollama (VLM), chaque appel
d'encodage s'exécute en float32 AVX2 rapide dans un sous-processus éphémère (`max_tasks_per_child=1`)
afin que 100 % de la mémoire C++/PyTorch (~2,9 Go) soit restituée à Windows avant l'appel du Reranker ou d'Ollama.
"""
from __future__ import annotations

import concurrent.futures
import io
import logging
import multiprocessing
from pathlib import Path

import numpy as np
from PIL import Image

from rag.config import TEXT_EMBED_MODEL, VISUAL_EMBED_MODEL, get_compute_device, get_free_commit_mb
from rag.llm_utils import unload_ollama_if_low_commit

logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


def release_all_encoders() -> None:
    """No-op de compatibilité : les sous-processus restituent immédiatement toute la mémoire à l'OS."""


def force_release_text_encoder() -> None:
    """No-op de compatibilité."""


def _worker_encode_texts(texts: list[str], device: str) -> list[list[float]]:
    """Encode des textes avec BAAI/bge-m3 (float32 AVX2 si RAM suffisante, bfloat16 sinon) puis quitte."""
    import os

    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    import torch
    from sentence_transformers import SentenceTransformer

    free_mb = get_free_commit_mb()
    tight_ram = free_mb is not None and free_mb < 2500.0
    dtype = torch.bfloat16 if (device == "cuda" or tight_ram) else torch.float32
    try:
        encoder = SentenceTransformer(
            TEXT_EMBED_MODEL,
            device=device,
            model_kwargs={"dtype": dtype},
            local_files_only=True,
        )
    except Exception:
        encoder = SentenceTransformer(
            TEXT_EMBED_MODEL,
            device=device,
            model_kwargs={"dtype": dtype},
        )
    arr = np.asarray(
        encoder.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    return arr.tolist()


def _worker_encode_clip_texts(queries: list[str], device: str) -> list[list[float]]:
    """Encode des requêtes anglaises CLIP (512d) dans un sous-processus éphémère."""
    import os

    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    from sentence_transformers import SentenceTransformer

    try:
        clip = SentenceTransformer(VISUAL_EMBED_MODEL, device=device, local_files_only=True)
    except Exception:
        clip = SentenceTransformer(VISUAL_EMBED_MODEL, device=device)
    arr = np.asarray(
        clip.encode(queries, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    return arr.tolist()


def _worker_encode_clip_images(png_blobs: list[bytes], device: str) -> list[list[float]]:
    """Encode des images PNG/JPEG dans l'espace CLIP (512d) dans un sous-processus éphémère."""
    import os

    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    from sentence_transformers import SentenceTransformer

    try:
        clip = SentenceTransformer(VISUAL_EMBED_MODEL, device=device, local_files_only=True)
    except Exception:
        clip = SentenceTransformer(VISUAL_EMBED_MODEL, device=device)
    pil_images = [Image.open(io.BytesIO(b)).convert("RGB") for b in png_blobs]
    try:
        arr = np.asarray(
            clip.encode(pil_images, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        return arr.tolist()
    finally:
        for im in pil_images:
            im.close()


def encode_texts(texts: list[str]) -> list[list[float]]:
    """Calcule les vecteurs BGE-M3 normalisés (1024d) sans retenir de mémoire PyTorch dans le processus parent."""
    if not texts:
        return []
    unload_ollama_if_low_commit(min_free_mb=5500.0)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx, max_tasks_per_child=1) as pool:
        return pool.submit(_worker_encode_texts, texts, get_compute_device()).result()


def encode_clip_texts(queries: list[str]) -> list[list[float]]:
    """Encode des requêtes textuelles dans l'espace CLIP (512d) avec libération mémoire immédiate."""
    if not queries:
        return []
    unload_ollama_if_low_commit(min_free_mb=4000.0)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx, max_tasks_per_child=1) as pool:
        return pool.submit(_worker_encode_clip_texts, queries, get_compute_device()).result()


def encode_clip_images(images_or_paths: list[Path | bytes | Image.Image]) -> list[list[float]]:
    """Encode des images PIL, octets ou chemins fichiers dans l'espace CLIP (512d)."""
    if not images_or_paths:
        return []
    unload_ollama_if_low_commit(min_free_mb=4000.0)
    blobs: list[bytes] = []
    for item in images_or_paths:
        if isinstance(item, Image.Image):
            buf = io.BytesIO()
            item.convert("RGB").save(buf, format="PNG")
            blobs.append(buf.getvalue())
        elif isinstance(item, (bytes, bytearray)):
            blobs.append(bytes(item))
        else:
            blobs.append(Path(item).read_bytes())

    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx, max_tasks_per_child=1) as pool:
        return pool.submit(_worker_encode_clip_images, blobs, get_compute_device()).result()
