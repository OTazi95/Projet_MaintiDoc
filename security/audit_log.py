"""Journalisation minimale d'audit et métriques d'observabilité (Étapes 5 & 7, compatible LLMography).

Conformément à la Section 9 du cahier des charges, seules les métadonnées techniques
et les événements d'accès sont enregistrés par défaut (aucun contenu brut ni secret).
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from rag.config import DATA_DIR, get_ollama_model_name

DEFAULT_AUDIT_LOG_FILE = DATA_DIR / "audit_logs.jsonl"


def get_audit_log_path() -> Path:
    """Retourne le chemin du journal d'audit JSONL (surchargeable par variable d'environnement)."""
    override = os.getenv("MAINTIDOC_AUDIT_LOG_FILE", "").strip()
    return Path(override) if override else DEFAULT_AUDIT_LOG_FILE


def sha256_short(value: str) -> str:
    """Empreinte SHA-256 tronquée (16 caractères) pour tracer une requête sans stocker son texte brut."""
    return hashlib.sha256((value or "").encode("utf-8")).hexdigest()[:16]


def log_audit_event(
    event_type: str,
    user_id: str = "tech-san-01",
    role: str = "technicien",
    access_groups: list[str] | None = None,
    thread_id: str | None = None,
    question: str | None = None,
    status: str | None = None,
    n_llm_calls: int = 0,
    n_mcp_calls: int = 0,
    latency_s: float | None = None,
    citations: list[dict[str, Any]] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ajoute un événement structuré (sans contenu brut ni secret) au journal JSONL."""
    try:
        model_name = get_ollama_model_name()
    except Exception:
        model_name = "unconfigured"

    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "thread_id": thread_id,
        "user_id": user_id,
        "role": role,
        "access_groups": access_groups or ["maintenance"],
        "question_sha256": sha256_short(question) if question else None,
        "status": status,
        "n_llm_calls": int(n_llm_calls),
        "n_mcp_calls": int(n_mcp_calls),
        "latency_s": round(float(latency_s), 3) if latency_s is not None else None,
        "citations": [
            {
                "document_id": c.get("document_id"),
                "page": c.get("page"),
                "element_id": c.get("element_id"),
            }
            for c in (citations or [])
            if isinstance(c, dict)
        ],
        "model": model_name,
        "prompt_versions": {
            "answer": "v1.0",
            "visual_query": "v1.0",
            "evidence_check": "v1.0",
            "supervisor": "v1.0",
            "ticket_draft": "v1.0",
        },
    }
    if extra_meta:
        # Filtrer défensivement toute clé pouvant ressembler à un secret
        safe_meta = {
            k: v
            for k, v in extra_meta.items()
            if not any(s in k.lower() for s in ("secret", "token", "password", "raw_text"))
        }
        record["meta"] = safe_meta

    path = get_audit_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def read_audit_logs(limit: int = 100) -> list[dict[str, Any]]:
    """Lit les derniers événements du journal d'audit JSONL (du plus récent au plus ancien)."""
    path = get_audit_log_path()
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    parsed: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    parsed.reverse()
    return parsed


def compute_monitoring_metrics() -> dict[str, Any]:
    """Calcule les indicateurs d'observabilité (latences médiane et p95, compteurs, refus RBAC)."""
    logs = read_audit_logs(limit=1000)
    latencies = [
        float(entry["latency_s"])
        for entry in logs
        if entry.get("latency_s") is not None and entry.get("event_type") == "rag_query"
    ]
    status_counts: dict[str, int] = {}
    event_counts: dict[str, int] = {}
    total_llm = 0
    total_mcp = 0

    for entry in logs:
        ev = str(entry.get("event_type", "unknown"))
        event_counts[ev] = event_counts.get(ev, 0) + 1
        st = entry.get("status")
        if st:
            status_counts[str(st)] = status_counts.get(str(st), 0) + 1
        total_llm += int(entry.get("n_llm_calls", 0))
        total_mcp += int(entry.get("n_mcp_calls", 0))

    median_lat = float(np.median(latencies)) if latencies else 0.0
    p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0

    return {
        "total_events": len(logs),
        "total_queries": event_counts.get("rag_query", 0),
        "rbac_denials": event_counts.get("rbac_denied", 0) + event_counts.get("auth_denied", 0),
        "tickets_approved": event_counts.get("ticket_approved", 0),
        "tickets_refused": event_counts.get("ticket_refused", 0),
        "latency_median_s": round(median_lat, 3),
        "latency_p95_s": round(p95_lat, 3),
        "total_llm_calls": total_llm,
        "total_mcp_calls": total_mcp,
        "status_distribution": status_counts,
        "event_distribution": event_counts,
    }
