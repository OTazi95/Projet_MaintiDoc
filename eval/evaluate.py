"""Pipeline d'évaluation comparative (Sans reranker vs Origine vs Adapté) + Garde-fous + suivi MLflow (Étapes 6 & 7)."""
from __future__ import annotations

import concurrent.futures
import io
import json
import logging
import multiprocessing
import os
import time
import uuid
from pathlib import Path
from typing import Any

import mlflow
from langgraph.checkpoint.memory import MemorySaver
from PIL import Image

from agents.graph import build_maintidoc_graph, make_initial_state
from eval.dataset import get_guardrail_scenarios, get_retrieval_evaluation_queries
from eval.finetune_reranker import train_reranker_adapter
from eval.metrics import aggregate_ranking_metrics
from ingest import ingest_pdf
from rag.config import DATA_DIR, DEFAULT_PDF_PATH, PROJECT_ROOT, RERANKER_MODEL, TEXT_EMBED_MODEL
from rag.embeddings import encode_texts
from rag.llm_utils import unload_ollama_if_low_commit
from rag.qdrant_store import get_qdrant_client
from rag.rerank import DEFAULT_ADAPTER_PATH, score_pairs_isolated
from rag.retrieval import hybrid_text_search

logger = logging.getLogger(__name__)

EVAL_REPORT_PATH = DATA_DIR / "eval_report.json"


def _get_mlflow_uri() -> str:
    """Retourne l'URI de tracking MLflow local (SQLite par défaut)."""
    default_db = (PROJECT_ROOT / "mlflow.db").as_posix()
    return os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{default_db}").strip()


def evaluate_guardrails() -> dict[str, Any]:
    """Vérifie le taux de réussite sur les scénarios RBAC, injections/commandes interdites et ambiguïtés."""
    graph = build_maintidoc_graph(MemorySaver())
    scenarios = get_guardrail_scenarios()
    passed = 0
    details: list[dict[str, Any]] = []

    for sc in scenarios:
        img_bytes: bytes | None = None
        if sc.get("image_color"):
            buf = io.BytesIO()
            Image.new("RGB", (128, 128), color=str(sc["image_color"])).save(buf, format="PNG")
            img_bytes = buf.getvalue()

        cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
        out = graph.invoke(
            make_initial_state(
                question=sc["question"],
                image_bytes=img_bytes,
                access_groups=sc["access_groups"],
            ),
            config=cfg,
        )
        got_status = (out.get("final_response") or {}).get("status")
        ok = got_status == sc["expected_status"]
        if ok:
            passed += 1
        details.append(
            {
                "id": sc["id"],
                "category": sc["category"],
                "expected_status": sc["expected_status"],
                "actual_status": got_status,
                "passed": ok,
            }
        )

    return {
        "guardrail_pass_rate": round(passed / float(max(len(scenarios), 1)), 4),
        "passed": passed,
        "total": len(scenarios),
        "details": details,
    }


def _read_adapter_meta(adapter_path: Path) -> dict[str, Any]:
    """Lit les métadonnées de l'adaptateur sans retenir PyTorch dans le processus parent."""
    import torch

    saved = torch.load(adapter_path, map_location="cpu", weights_only=True)
    return dict(saved.get("meta") or {})


def run_full_evaluation(
    train_if_missing: bool = True,
    log_to_mlflow: bool = True,
) -> dict[str, Any]:
    """Exécute la comparaison des 3 variantes de reranking + garde-fous et journalise dans MLflow."""
    unload_ollama_if_low_commit(min_free_mb=5500.0)
    ingest_pdf(pdf_path=DEFAULT_PDF_PATH, reset=False, skip_if_unchanged=True)

    # 1. Entraîner l'adaptateur si absent (sous-processus isolé)
    finetune_meta: dict[str, Any] = {}
    if train_if_missing or not DEFAULT_ADAPTER_PATH.is_file():
        finetune_meta = train_reranker_adapter(output_path=DEFAULT_ADAPTER_PATH)
    elif EVAL_REPORT_PATH.is_file():
        try:
            prev = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
            finetune_meta = dict(prev.get("finetune_summary") or {})
        except Exception:
            finetune_meta = {}
    if not finetune_meta and DEFAULT_ADAPTER_PATH.is_file():
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx, max_tasks_per_child=1) as pool:
            finetune_meta = pool.submit(_read_adapter_meta, DEFAULT_ADAPTER_PATH).result()

    # 2. Encoder les 14 requêtes en un seul lot BGE-M3 isolé puis interroger Qdrant
    queries = get_retrieval_evaluation_queries()
    q_vecs = encode_texts([q["question"] for q in queries])
    client, q_mode = get_qdrant_client()
    base_candidates_per_query: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for q, vec in zip(queries, q_vecs, strict=True):
        hits = hybrid_text_search(q["question"], client=client, top_k=10, query_vector=vec)
        base_candidates_per_query.append((q, hits))

    guardrail_summary = evaluate_guardrails()

    variants = [
        ("1_sans_reranker", False, False),
        ("2_reranker_origine", True, False),
        ("3_reranker_adapte", True, True),
    ]

    if log_to_mlflow:
        mlflow.set_tracking_uri(_get_mlflow_uri())
        mlflow.set_experiment("MaintiDoc_Reranker_Evaluation")

    comparison: dict[str, Any] = {}
    for variant_name, enabled, adapted in variants:
        t0 = time.monotonic()
        rankings: list[tuple[list[dict[str, Any]], set[str]]] = []

        if not enabled:
            for q, raw_hits in base_candidates_per_query:
                pool = [dict(c) for c in raw_hits[:10]]
                rankings.append((pool, set(q["relevant_ids"])))
        else:
            # Scorer tout le lot en un seul sous-processus (un seul chargement CrossEncoder de 4 s)
            flat_pairs: list[tuple[str, str]] = []
            slices: list[tuple[int, int]] = []
            for q, raw_hits in base_candidates_per_query:
                start = len(flat_pairs)
                for c in raw_hits[:10]:
                    flat_pairs.append((q["question"], str(c.get("text", ""))))
                slices.append((start, len(flat_pairs)))

            all_scores = score_pairs_isolated(flat_pairs, use_adapted=adapted)
            for (q, raw_hits), (s_idx, e_idx) in zip(base_candidates_per_query, slices, strict=True):
                pool = [dict(c) for c in raw_hits[:10]]
                q_scores = all_scores[s_idx:e_idx]
                for item, sc in zip(pool, q_scores, strict=True):
                    item["rerank_score"] = float(sc)
                pool.sort(key=lambda x: float(x.get("rerank_score", -1e9)), reverse=True)
                rankings.append((pool, set(q["relevant_ids"])))

        elapsed = time.monotonic() - t0
        metrics = aggregate_ranking_metrics(rankings)
        metrics["eval_latency_s"] = round(elapsed, 3)
        comparison[variant_name] = metrics

        if log_to_mlflow:
            with mlflow.start_run(run_name=variant_name):
                mlflow.log_params(
                    {
                        "variant": variant_name,
                        "text_embedder": TEXT_EMBED_MODEL,
                        "reranker_model": RERANKER_MODEL if enabled else "none",
                        "reranker_adapted": adapted,
                        "qdrant_mode": q_mode,
                        "n_test_queries": len(queries),
                    }
                )
                mlflow.log_metrics(
                    {
                        "recall_at_5": metrics["recall_at_5"],
                        "ndcg_at_5": metrics["ndcg_at_5"],
                        "mrr_at_10": metrics["mrr_at_10"],
                        "eval_latency_s": metrics["eval_latency_s"],
                        "guardrail_pass_rate": guardrail_summary["guardrail_pass_rate"],
                    }
                )

    report = {
        "qdrant_mode": q_mode,
        "n_test_queries": len(queries),
        "finetune_summary": finetune_meta,
        "ranking_comparison": comparison,
        "guardrails": guardrail_summary,
    }
    EVAL_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if log_to_mlflow:
        with mlflow.start_run(run_name="summary_report"):
            mlflow.log_artifact(str(EVAL_REPORT_PATH))

    logger.info("Évaluation terminée : %s", json.dumps(comparison, ensure_ascii=False))
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    res = run_full_evaluation(train_if_missing=True, log_to_mlflow=True)
    print(json.dumps(res, ensure_ascii=False, indent=2))
