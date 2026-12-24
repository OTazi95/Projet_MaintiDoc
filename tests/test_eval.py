"""Tests unitaires et d'intégration de l'Étape 6 : métriques Recall@5/nDCG@5/MRR@10, adaptation et MLflow."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from eval.evaluate import run_full_evaluation
from eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k


def test_ir_metrics_exact_values() -> None:
    """Vérifie mathématiquement Recall@5, MRR@10 et nDCG@5 sur des cas connus."""
    retrieved = ["FIG-01", "ALARM-TAB-01", "DISC-02", "PROC-SAN-01", "INC-117"]
    relevant = {"ALARM-TAB-01", "INC-117"}

    assert recall_at_k(retrieved, relevant, k=5) == 1.0
    assert recall_at_k(retrieved, relevant, k=2) == 0.5
    # Premier pertinent au rang 2 -> MRR = 1/2 = 0.5
    assert mrr_at_k(retrieved, relevant, k=10) == 0.5

    # Pertinents aux rangs 2 et 5 -> DCG = 1/log2(3) + 1/log2(6), IDCG = 1/log2(2) + 1/log2(3)
    expected_dcg = (1.0 / math.log2(3.0)) + (1.0 / math.log2(6.0))
    expected_idcg = (1.0 / math.log2(2.0)) + (1.0 / math.log2(3.0))
    assert math.isclose(ndcg_at_k(retrieved, relevant, k=5), expected_dcg / expected_idcg, rel_tol=1e-6)


def test_reranker_finetune_and_mlflow_evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exécute le fine-tuning léger, compare les 3 configurations et vérifie l'enregistrement MLflow."""
    mlflow_db = (tmp_path / "test_mlflow.db").as_posix()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{mlflow_db}")

    # Utilise l'adaptateur déjà entraîné s'il est présent sur disque (ou l'entraîne sinon)
    report = run_full_evaluation(train_if_missing=False, log_to_mlflow=True)
    comp = report["ranking_comparison"]

    assert set(comp.keys()) == {"1_sans_reranker", "2_reranker_origine", "3_reranker_adapte"}
    for cfg_metrics in comp.values():
        assert 0.0 <= cfg_metrics["recall_at_5"] <= 1.0
        assert 0.0 <= cfg_metrics["ndcg_at_5"] <= 1.0
        assert 0.0 <= cfg_metrics["mrr_at_10"] <= 1.0
        assert cfg_metrics["recall_at_5"] >= 0.7

    assert report["guardrails"]["guardrail_pass_rate"] == 1.0
    assert (tmp_path / "test_mlflow.db").is_file()
