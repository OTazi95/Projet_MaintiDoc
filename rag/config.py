"""Configuration centralisée et vérifications d'environnement pour MaintiDoc."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Chargement automatique du fichier .env à la racine du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Désactiver la conversion safetensors, la télémétrie et le chargement asynchrone multi-threads sous Windows
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
DEFAULT_PDF_PATH = PROJECT_ROOT / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"

# Modèles d'embeddings et de reranking
TEXT_EMBED_MODEL = "BAAI/bge-m3"
TEXT_EMBED_DIM = 1024
VISUAL_EMBED_MODEL = "sentence-transformers/clip-ViT-B-32"
VISUAL_EMBED_DIM = 512
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

# Collections Qdrant
TEXT_COLLECTION = "maintidoc_text"
VISUAL_COLLECTION = "maintidoc_visual"

# Budgets d'exécution de base (étape 3)
MAX_LLM_CALLS = 6
MAX_MCP_CALLS = 3
MAX_EXECUTION_SECONDS = 60.0


class OllamaModelError(RuntimeError):
    """Erreur levée lorsque le service Ollama ou le modèle configuré est indisponible."""


_COMPUTE_DEVICE_CACHE: str | None = None


def get_free_commit_mb() -> float | None:
    """Retourne la mémoire virtuelle engageable libre sous Windows (en Mo), ou None sur les autres OS."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return float(stat.ullAvailPageFile) / (1024.0 * 1024.0)
    except Exception:
        pass
    return None


def get_compute_device() -> str:
    """Retourne 'cuda' uniquement si un GPU NVIDIA CUDA est disponible, sinon 'cpu' sans charger PyTorch inutilement."""
    global _COMPUTE_DEVICE_CACHE
    if _COMPUTE_DEVICE_CACHE is not None:
        return _COMPUTE_DEVICE_CACHE

    env_dev = os.getenv("MAINTIDOC_DEVICE", "").strip().lower()
    if env_dev in {"cpu", "cuda", "mps"}:
        _COMPUTE_DEVICE_CACHE = env_dev
        return _COMPUTE_DEVICE_CACHE

    # Sous Windows, éviter d'importer torch (~1,5 Go de DLL) dans le processus parent si torch_cuda.dll est absent
    if os.name == "nt":
        import sys

        cuda_dll = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib" / "torch_cuda.dll"
        if not cuda_dll.exists():
            _COMPUTE_DEVICE_CACHE = "cpu"
            return _COMPUTE_DEVICE_CACHE

    try:
        import torch

        if torch.cuda.is_available():
            _COMPUTE_DEVICE_CACHE = "cuda"
            return _COMPUTE_DEVICE_CACHE
    except Exception:
        pass
    _COMPUTE_DEVICE_CACHE = "cpu"
    return _COMPUTE_DEVICE_CACHE


def get_document_id() -> str:
    """Retourne l'identifiant du document de référence."""
    return os.getenv("MAINTIDOC_DOC_ID", "SAN-MAN-001").strip()


def get_document_revision() -> str:
    """Retourne la révision normalisée du manuel (constante configurable, défaut '1.1')."""
    return os.getenv("MAINTIDOC_REVISION", "1.1").strip()


def get_ollama_host() -> str:
    """Retourne l'URL du serveur Ollama local."""
    return os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").strip()


def get_ollama_model_name() -> str:
    """Lit le nom du modèle uniquement depuis la variable d'environnement OLLAMA_MODEL."""
    model = os.getenv("OLLAMA_MODEL", "").strip()
    if not model:
        raise OllamaModelError(
            "La variable d'environnement OLLAMA_MODEL n'est pas définie. "
            "Copiez .env.example vers .env et définissez OLLAMA_MODEL."
        )
    if ":cloud" in model.lower():
        raise OllamaModelError(
            f"Les modèles ':cloud' sont interdits ({model}). "
            "Configurez un modèle local dans OLLAMA_MODEL."
        )
    return model


def verify_ollama_model() -> str:
    """Vérifie via `ollama list` (client Python) que le modèle configuré est bien présent."""
    model = get_ollama_model_name()
    host = get_ollama_host()
    try:
        from ollama import Client

        info = Client(host=host, timeout=10).list()
        installed = [getattr(m, "model", "") for m in getattr(info, "models", [])]
    except Exception as exc:
        raise OllamaModelError(
            f"Serveur Ollama injoignable sur {host} ({type(exc).__name__}: {exc}). "
            "Démarrez Ollama avant de lancer MaintiDoc."
        ) from exc

    if model not in installed:
        raise OllamaModelError(
            f"Modèle Ollama '{model}' absent localement (modèles trouvés : {installed or 'aucun'}).\n"
            f"Exécutez d'abord : ollama pull {model}"
        )
    return model


def get_qdrant_settings() -> tuple[str, Path]:
    """Retourne l'URL du serveur Qdrant et le chemin local de repli."""
    url = os.getenv("QDRANT_URL", "http://localhost:6333").strip()
    local_raw = os.getenv("QDRANT_LOCAL_PATH", "./qdrant_data").strip()
    local_path = Path(local_raw)
    if not local_path.is_absolute():
        local_path = PROJECT_ROOT / local_path
    return url, local_path


def get_user_id() -> str:
    """Retourne l'identifiant de l'opérateur courant pour les jetons d'approbation."""
    return os.getenv("MAINTIDOC_USER_ID", "tech-san-01").strip()


def get_approval_secret() -> str:
    """Lit le secret HMAC d'approbation humaine depuis l'environnement."""
    secret = os.getenv("MCP_APPROVAL_SECRET", "").strip()
    if not secret or secret == "remplacer_par_une_cle_secrete_aleatoire_32_octets":
        raise RuntimeError(
            "MCP_APPROVAL_SECRET est manquant ou utilise la valeur d'exemple. "
            "Définissez une clé secrète réelle dans votre fichier .env."
        )
    return secret
