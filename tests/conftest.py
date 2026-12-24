"""Configuration globale pytest : vérifie au démarrage que le modèle OLLAMA_MODEL est installé."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.config import OllamaModelError, verify_ollama_model


@pytest.fixture(scope="session", autouse=True)
def verify_ollama_at_startup() -> str:
    """Vérifie via `ollama list` au démarrage des tests que OLLAMA_MODEL est présent."""
    try:
        return verify_ollama_model()
    except OllamaModelError as err:
        pytest.exit(f"\n[ARRÊT PROPRE PYTEST] {err}\n", returncode=1)
