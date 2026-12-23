"""Controlled continual learning baselines on frozen Spark-X2.6-4B representations.

1. Naive SeqLoRA: Shared low-rank bottleneck adapter + shared 25-class readout head,
   trained sequentially with AdamW and zero forgetting protection.
2. EWC (Elastic Weight Consolidation): Exact same architecture as Naive SeqLoRA,
   regularized with cumulative diagonal Fisher Information across completed tasks.
3. Zero-Shot Base Evaluator: Real Spark-X2.6-4B thinking-OFF inference on each task.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone import BaseSparkBackbone
from benchmark_data import TaskSpec


@dataclass
class BaselineConfig:
    hidden_size: int = 2560
    total_classes: int = 25
    adapter_rank: int = 32
    adapter_lr: float = 4e-3
    weight_decay: float = 1e-2
    epochs_per_task: int = 60
    batch_size: int = 25
    ewc_lambda: float = 25.0


class SharedSeqLoRANet(nn.Module):
    """Shared low-rank residual adapter + unified classification head (no bank isolation)."""

    def __init__(self, cfg: BaselineConfig, seed: int = 42) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.cfg = cfg
        self.lora_A = nn.Parameter(torch.randn(cfg.adapter_rank, cfg.hidden_size) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(cfg.adapter_rank, cfg.adapter_rank))
        self.head = nn.Linear(cfg.hidden_size + cfg.adapter_rank, cfg.total_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x.float(), dim=-1)
        h = F.gelu(x_norm @ self.lora_A.T)
        h = h + h @ self.lora_B.T
        feat = torch.cat([x_norm, h], dim=-1)
        return self.head(feat)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, seen_classes: int | None = None) -> torch.Tensor:
        self.eval()
        logits = self.forward(x)
        if seen_classes is not None and seen_classes < self.cfg.total_classes:
            logits = logits[:, :seen_classes]
        return logits.argmax(dim=-1)


def train_naive_seqlora_task(
    model: SharedSeqLoRANet,
    x_train: torch.Tensor,
    y_global: torch.Tensor,
    cfg: BaselineConfig,
    seed: int,
    task_id: int,
) -> dict[str, float]:
    """Train Naive SeqLoRA sequentially on Task k with zero protection."""
    x_norm = F.normalize(x_train.float(), dim=-1)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.adapter_lr, weight_decay=cfg.weight_decay
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + task_id * 101)
    n = x_norm.shape[0]
    bs = min(cfg.batch_size, n)
    final_loss = 0.0

    model.train()
    for _ in range(cfg.epochs_per_task):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            opt.zero_grad(set_to_none=True)
            logits = model(x_norm[idx])
            loss = F.cross_entropy(logits, y_global[idx])
            loss.backward()
            opt.step()
            final_loss = float(loss.item())

    with torch.no_grad():
        acc = float((model(x_norm).argmax(dim=-1) == y_global).float().mean().item() * 100.0)
    return {"final_loss": round(final_loss, 5), "train_acc_pct": round(acc, 2)}


class EWCState:
    """Cumulative multi-task diagonal Fisher Information Matrix + parameter snapshots."""

    def __init__(self) -> None:
        self.snapshots: list[dict[str, torch.Tensor]] = []
        self.fishers: list[dict[str, torch.Tensor]] = []

    def register_task(
        self, model: SharedSeqLoRANet, x_train: torch.Tensor, y_global: torch.Tensor
    ) -> None:
        model.eval()
        x_norm = F.normalize(x_train.float(), dim=-1)
        fisher: dict[str, torch.Tensor] = {
            name: torch.zeros_like(p) for name, p in model.named_parameters()
        }
        n = x_norm.shape[0]
        # Exact empirical Fisher: average of squared per-sample NLL gradients.
        for i in range(n):
            model.zero_grad(set_to_none=True)
            logits = model(x_norm[i : i + 1])
            loss = F.cross_entropy(logits, y_global[i : i + 1])
            loss.backward()
            for name, p in model.named_parameters():
                if p.grad is not None:
                    fisher[name] += p.grad.detach() ** 2
        for name in fisher:
            fisher[name] = fisher[name] / max(1, n)

        snap = {name: p.detach().clone() for name, p in model.named_parameters()}
        self.fishers.append(fisher)
        self.snapshots.append(snap)

    def penalty(self, model: SharedSeqLoRANet) -> torch.Tensor:
        loss = torch.zeros((), dtype=torch.float32)
        for fisher, snap in zip(self.fishers, self.snapshots):
            for name, p in model.named_parameters():
                loss = loss + torch.sum(fisher[name] * (p - snap[name]) ** 2)
        return loss


def train_ewc_task(
    model: SharedSeqLoRANet,
    ewc: EWCState,
    x_train: torch.Tensor,
    y_global: torch.Tensor,
    cfg: BaselineConfig,
    seed: int,
    task_id: int,
) -> dict[str, float]:
    """Train EWC SeqLoRA sequentially on Task k with cumulative Fisher penalty."""
    x_norm = F.normalize(x_train.float(), dim=-1)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.adapter_lr, weight_decay=cfg.weight_decay
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + task_id * 101)
    n = x_norm.shape[0]
    bs = min(cfg.batch_size, n)
    final_ce = 0.0
    final_pen = 0.0

    model.train()
    for _ in range(cfg.epochs_per_task):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            opt.zero_grad(set_to_none=True)
            logits = model(x_norm[idx])
            loss_ce = F.cross_entropy(logits, y_global[idx])
            if ewc.fishers:
                loss_pen = 0.5 * cfg.ewc_lambda * ewc.penalty(model)
            else:
                loss_pen = torch.zeros((), dtype=torch.float32)
            (loss_ce + loss_pen).backward()
            opt.step()
            final_ce = float(loss_ce.item())
            final_pen = float(loss_pen.item())

    with torch.no_grad():
        acc = float((model(x_norm).argmax(dim=-1) == y_global).float().mean().item() * 100.0)

    ewc.register_task(model, x_norm, y_global)
    return {
        "final_ce": round(final_ce, 5),
        "final_ewc_penalty": round(final_pen, 5),
        "train_acc_pct": round(acc, 2),
    }


def evaluate_zero_shot_base(
    backbone: BaseSparkBackbone,
    tasks: list[TaskSpec],
    max_per_task: int | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Evaluate real frozen Spark-X2.6-4B zero-shot accuracy (thinking OFF)."""
    per_task_acc: list[float] = []
    details: list[dict[str, Any]] = []
    for task in tasks:
        examples = list(task.test)
        if max_per_task is not None:
            examples = examples[:max_per_task]
        correct = 0
        sample_logs = []
        for idx, ex in enumerate(examples):
            prompt = f"{task.description}\n\nInput: {ex.text}"
            pred, _, raw = backbone.score_zero_shot_choices(
                prompt=prompt, choices=list(task.label_descriptions)
            )
            hit = int(pred == ex.local_label)
            correct += hit
            if idx < 3:
                sample_logs.append(
                    {
                        "gold": task.label_names[ex.local_label],
                        "pred": task.label_names[pred] if 0 <= pred < len(task.label_names) else "invalid",
                        "raw": raw[:40],
                    }
                )
        acc = 100.0 * correct / max(1, len(examples))
        per_task_acc.append(round(acc, 2))
        details.append(
            {
                "task_id": task.task_id,
                "name": task.name,
                "correct": correct,
                "total": len(examples),
                "acc_pct": round(acc, 2),
                "samples": sample_logs,
            }
        )
        if show_progress:
            print(f"  [Zero-Shot Base] {task.name}: {correct}/{len(examples)} = {acc:.2f}%")

    return {
        "per_task_acc_pct": per_task_acc,
        "avg_acc_pct": round(float(np.mean(per_task_acc)), 2),
        "details": details,
    }
