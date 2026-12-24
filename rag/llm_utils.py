"""Instance partagée ChatOllama (LangChain) et validation JSON structurée avec retry."""
from __future__ import annotations

import base64
import json
import logging
import os
import re
from typing import Any, TypeVar

import yaml
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from rag.config import (
    PROMPTS_DIR,
    get_compute_device,
    get_free_commit_mb,
    get_ollama_host,
    get_ollama_model_name,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Instance unique partagée entre les trois agents (température 0, mode JSON, keep_alive en mémoire)
_SHARED_LLM: ChatOllama | None = None
_SHARED_LLM_KEY: tuple[str, int, int] | None = None


def unload_ollama_if_low_commit(min_free_mb: float = 5500.0) -> None:
    """Libère `llama-server` d'Ollama avant un sous-processus PyTorch si la mémoire virtuelle libre est basse."""
    free_mb = get_free_commit_mb()
    if free_mb is None or free_mb >= min_free_mb:
        return
    try:
        import time
        import httpx

        host = get_ollama_host()
        model = get_ollama_model_name()
        httpx.post(
            f"{host}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=8.0,
        )
        for _ in range(16):
            now_free = get_free_commit_mb()
            if now_free is None or now_free >= 4200.0:
                break
            time.sleep(0.15)
    except Exception as exc:
        logger.debug("Impossible de décharger préventivement Ollama : %s", exc)


def get_shared_chat_ollama(num_ctx: int = 4096, num_predict: int = 450) -> ChatOllama:
    """Retourne l'unique instance ChatOllama partagée par l'ensemble des agents."""
    global _SHARED_LLM, _SHARED_LLM_KEY
    model_name = get_ollama_model_name()
    cache_key = (model_name, num_ctx, num_predict)
    if _SHARED_LLM is None or _SHARED_LLM_KEY != cache_key:
        # Sur machine sans CUDA PyTorch (ex. iGPU/pilote ancien), forcer num_gpu=0 évite le crash serveur Ollama
        gpu_layers = None if get_compute_device() == "cuda" else 0
        default_ka = "15m" if get_compute_device() == "cuda" else "5m"
        keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", default_ka).strip() or default_ka
        _SHARED_LLM = ChatOllama(
            model=model_name,
            base_url=get_ollama_host(),
            temperature=0,
            reasoning=False,
            format="json",
            num_ctx=num_ctx,
            num_predict=num_predict,
            num_gpu=gpu_layers,
            keep_alive=keep_alive,
        )
        _SHARED_LLM_KEY = cache_key
    return _SHARED_LLM


def load_prompt_template(prompt_name: str) -> dict[str, str]:
    """Charge un prompt versionné depuis `prompts/<prompt_name>.yaml`."""
    filename = prompt_name if prompt_name.endswith(".yaml") else f"{prompt_name}.yaml"
    path = PROMPTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Fichier prompt introuvable : {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "system" not in data or "user" not in data:
        raise ValueError(f"Prompt YAML invalide ({path}) : clés 'system' et 'user' attendues.")
    return {
        "version": str(data.get("version", "1.0")),
        "system": str(data["system"]),
        "user": str(data["user"]),
    }


def render_prompt(template_str: str, **kwargs: Any) -> str:
    """Remplace uniquement les balises `{cle}` déclarées, sans altérer les exemples JSON `{...}`."""
    rendered = template_str
    for key, val in kwargs.items():
        rendered = rendered.replace(f"{{{key}}}", str(val))
    return rendered


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extrait proprement un dictionnaire JSON d'une réponse texte (même entourée de ```json)."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(cleaned[start : end + 1])
        else:
            raise

    if not isinstance(parsed, dict):
        raise ValueError("La sortie JSON du modèle doit être un objet dictionnaire.")
    return parsed


def _compress_image_for_vlm(blob: bytes, max_side: tuple[int, int] | None = None) -> tuple[bytes, str]:
    """Redimensionne l'image sur la grille 28px du VLM pour limiter le coût ViT sur CPU."""
    import io
    from PIL import Image

    if max_side is None:
        max_side = (560, 384) if get_compute_device() == "cuda" else (280, 196)

    with Image.open(io.BytesIO(blob)) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail(max_side)
        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=82, optimize=True)
        return out.getvalue(), "image/jpeg"


def _build_human_message(user_text: str, image_blobs: list[bytes] | None = None) -> HumanMessage:
    """Construit un HumanMessage LangChain texte ou multimodal (images encodées en base64)."""
    if not image_blobs:
        return HumanMessage(content=user_text)

    content_blocks: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for blob in image_blobs:
        resized, mime = _compress_image_for_vlm(blob)
        b64 = base64.b64encode(resized).decode("ascii")
        content_blocks.append(
            {
                "type": "image_url",
                "image_url": f"data:{mime};base64,{b64}",
            }
        )
    return HumanMessage(content=content_blocks)


def invoke_structured_json(
    schema_cls: type[T],
    system_prompt: str,
    user_prompt: str,
    image_blobs: list[bytes] | None = None,
    max_retries: int = 1,
) -> tuple[T, int]:
    """Appelle l'instance partagée ChatOllama et valide la réponse JSON avec Pydantic (1 retry max).

    Retourne `(objet_pydantic_valide, nb_appels_llm_effectues)`.
    """
    from rag.embeddings import release_all_encoders
    from rag.rerank import release_reranker

    release_all_encoders()
    release_reranker(force_if_tight_ram=True)

    model_name = get_ollama_model_name()
    llm = get_shared_chat_ollama()
    calls_made = 0
    last_error: Exception | None = None
    last_raw = ""

    for attempt in range(max_retries + 1):
        effective_user = user_prompt
        if attempt > 0:
            effective_user = (
                f"{user_prompt}\n\n"
                f"CORRECTION FORMAT : ta réponse précédente n'était pas un JSON valide "
                f"conforme au schéma ({last_error}). Réponds UNIQUEMENT avec un objet JSON strict."
            )

        messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            _build_human_message(effective_user, image_blobs=image_blobs),
        ]
        # Qwen3-VL ignore parfois `think=False` sous Ollama et génère des centaines de tokens <think> vides :
        # pré-remplir un bloc <think></think> fermé force la génération directe du JSON dès le 1er token.
        if "qwen3" in model_name.lower():
            messages.append(AIMessage(content="<think>\n</think>\n"))

        try:
            response = llm.invoke(messages)
        except Exception as exc:
            raise RuntimeError(
                f"Échec d'appel au modèle Ollama ({model_name}) : {type(exc).__name__}: {exc}"
            ) from exc

        calls_made += 1
        content = response.content
        last_raw = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        if not last_raw.strip():
            last_raw = str(response.additional_kwargs.get("reasoning_content") or "")

        try:
            data = extract_json_object(last_raw)
            validated = schema_cls.model_validate(data)
            return validated, calls_made
        except (json.JSONDecodeError, ValueError, ValidationError) as exc:
            last_error = exc
            logger.warning(
                "JSON invalide ou non conforme au schéma %s (tentative %d/%d) : %s",
                schema_cls.__name__,
                attempt + 1,
                max_retries + 1,
                exc,
            )

    raise ValueError(
        f"Impossible d'obtenir un JSON valide conforme à {schema_cls.__name__} après "
        f"{calls_made} appel(s). Dernière erreur : {last_error} | Brut : {last_raw[:300]!r}"
    )
