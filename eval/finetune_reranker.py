"""Fine-tuning ciblé et léger de la tête de classification de BAAI/bge-reranker-v2-m3 (Étape 6).

Exécuté dans un sous-processus isolé pour ne jamais cumuler en RAM les poids de BGE-M3 et du CrossEncoder.
Sauvegarde uniquement la tête `reranker_adapter.pt` (~4 Mo sur disque).
"""
from __future__ import annotations

import concurrent.futures
import copy
import logging
import multiprocessing
from pathlib import Path
from typing import Any

from eval.dataset import get_reranker_training_triplets
from rag.config import RERANKER_MODEL, get_compute_device
from rag.rerank import DEFAULT_ADAPTER_PATH

logger = logging.getLogger(__name__)


def _worker_train_adapter(
    output_path_str: str,
    epochs: int,
    lr: float,
    margin: float,
    seed: int,
    device: str,
) -> dict[str, Any]:
    """Entraîne la tête `classifier` dans un sous-processus dédié puis libère toute la mémoire à la sortie."""
    import os

    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
    import torch
    import torch.nn.functional as F
    from sentence_transformers import CrossEncoder

    torch.manual_seed(seed)
    splits = get_reranker_training_triplets()
    train_items = splits["train"]
    val_items = splits["val"]

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    try:
        ce = CrossEncoder(
            RERANKER_MODEL,
            device=device,
            model_kwargs={"dtype": dtype},
            local_files_only=True,
        )
    except Exception:
        ce = CrossEncoder(
            RERANKER_MODEL,
            device=device,
            model_kwargs={"dtype": dtype},
        )

    full_model = ce.model
    backbone = getattr(full_model, "roberta", None) or getattr(full_model, "base_model")
    classifier = copy.deepcopy(full_model.classifier).to(torch.float32).to("cpu")

    def _extract_cls(pairs: list[tuple[str, str]]) -> torch.Tensor:
        feats: list[torch.Tensor] = []
        backbone.eval()
        with torch.no_grad():
            for start in range(0, len(pairs), 8):
                batch = pairs[start : start + 8]
                encoded = ce.tokenizer(
                    [p[0] for p in batch],
                    [p[1] for p in batch],
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="pt",
                ).to(device)
                outputs = backbone(**encoded, return_dict=True)
                feats.append(outputs.last_hidden_state[:, :1, :].detach().cpu().to(torch.float32))
        return torch.cat(feats, dim=0)

    tr_pos_x = _extract_cls([(x["query"], x["positive"]) for x in train_items])
    tr_neg_x = _extract_cls([(x["query"], x["hard_negative"]) for x in train_items])
    va_pos_x = _extract_cls([(x["query"], x["positive"]) for x in val_items])
    va_neg_x = _extract_cls([(x["query"], x["hard_negative"]) for x in val_items])

    classifier.eval()
    with torch.no_grad():
        init_pos = classifier(va_pos_x).squeeze(-1)
        init_neg = classifier(va_neg_x).squeeze(-1)
        init_val_acc = float((init_pos > init_neg).to(torch.float32).mean().item())
        init_val_margin = float((init_pos - init_neg).mean().item())

    optimizer = torch.optim.AdamW(classifier.parameters(), lr=lr, weight_decay=1e-2)
    best_state = copy.deepcopy(classifier.state_dict())
    best_val_loss = float("inf")
    best_val_acc = init_val_acc
    best_val_margin = init_val_margin

    for _ in range(1, epochs + 1):
        classifier.train()
        optimizer.zero_grad()
        pos_logits = classifier(tr_pos_x).squeeze(-1)
        neg_logits = classifier(tr_neg_x).squeeze(-1)
        rank_loss = F.relu(margin - (pos_logits - neg_logits)).mean()
        bce_loss = 0.5 * (
            F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
            + F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
        )
        loss = rank_loss + 0.3 * bce_loss
        loss.backward()
        optimizer.step()

        classifier.eval()
        with torch.no_grad():
            vp = classifier(va_pos_x).squeeze(-1)
            vn = classifier(va_neg_x).squeeze(-1)
            v_loss = float(
                (
                    F.relu(margin - (vp - vn)).mean()
                    + 0.15
                    * (
                        F.binary_cross_entropy_with_logits(vp, torch.ones_like(vp))
                        + F.binary_cross_entropy_with_logits(vn, torch.zeros_like(vn))
                    )
                ).item()
            )
            if v_loss <= best_val_loss:
                best_val_loss = v_loss
                best_val_acc = float((vp > vn).to(torch.float32).mean().item())
                best_val_margin = float((vp - vn).mean().item())
                best_state = copy.deepcopy(classifier.state_dict())

    output_path = Path(output_path_str)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "base_model": RERANKER_MODEL,
        "train_triplets": len(train_items),
        "val_triplets": len(val_items),
        "epochs": epochs,
        "lr": lr,
        "init_val_pairwise_acc": round(init_val_acc, 4),
        "best_val_pairwise_acc": round(best_val_acc, 4),
        "init_val_logit_margin": round(init_val_margin, 4),
        "best_val_logit_margin": round(best_val_margin, 4),
        "adapter_path": str(output_path),
    }
    torch.save({"classifier": best_state, "meta": summary}, output_path)
    summary["adapter_size_mb"] = round(output_path.stat().st_size / (1024 * 1024), 2)
    return summary


def train_reranker_adapter(
    output_path: Path = DEFAULT_ADAPTER_PATH,
    epochs: int = 35,
    lr: float = 2e-4,
    margin: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Lance l'entraînement de l'adaptateur reranker dans un sous-processus isolé."""
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx, max_tasks_per_child=1) as pool:
        summary = pool.submit(
            _worker_train_adapter,
            str(output_path),
            epochs,
            lr,
            margin,
            seed,
            get_compute_device(),
        ).result()
    logger.info("Adaptateur reranker sauvegardé : %s", summary)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    train_reranker_adapter()
