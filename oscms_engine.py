"""OS-CMS: Orthogonal Sparse Continuum Memory System for Spark-X2.6-4B.

Three-timescale continual learning around a strictly frozen Spark-X2.6-4B core:
1. Slow Core: Frozen Spark-X2.6-4B embeddings (0% base drift).
2. Medium-Speed Routed Sparse Memory Banks: Per-task key-value bank
   (slots_per_bank=32, top-k retrieval) anchored to normalized prototypes,
   values updated strictly with plain SGD (momentum=0.0), and permanently
   frozen with SHA-256 checksum verification once a task completes.
   Inference uses 100% task-free Calibrated Mahalanobis / Cosine Prototype Routing.
3. Fast Orthogonal Plasticity & Surprise-Gated Micro-Replay: Per-bank low-rank
   residual adapter (A_k, B_k) trained with AdamW under explicit scale-invariant
   orthogonality regularization sum_{j<k} ||A_k A_j^T||_F^2, plus a 5%
   surprise-gated episodic buffer (50% highest-loss + 50% diverse) for Sleep
   Cycle routing boundary calibration.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class OSCMSConfig:
    hidden_size: int = 2560
    slots_per_bank: int = 32
    top_k_slots: int = 8
    slot_temperature: float = 0.12
    adapter_rank: int = 32
    adapter_scale: float = 3.0
    sgd_lr: float = 2.0
    adamw_lr: float = 0.02
    adamw_weight_decay: float = 2e-2
    ortho_lambda: float = 10.0
    epochs_per_task: int = 120
    batch_size: int = 25
    # Routing defaults (calibrated further in Sleep Cycle)
    var_shrinkage: float = 0.25
    var_eps: float = 1e-4
    route_temperature: float = 0.04
    route_top_m_slots: int = 3
    w_cos_proto: float = 0.10
    w_cos_centroid: float = 0.10
    w_maha: float = 0.15
    w_slot_topk: float = 1.00
    # Surprise-gated episodic buffer (5% per task: 50% highest-loss, 50% diverse)
    buffer_fraction: float = 0.05
    sleep_epochs: int = 60
    sleep_lr: float = 0.04
    sleep_reg: float = 3.0


def _tensor_sha256(tensor: torch.Tensor) -> str:
    arr = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def _l2_normalize_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def _kmeans_prototypes(
    x: torch.Tensor,
    y_local: torch.Tensor,
    num_slots: int,
    num_classes: int,
    seed: int = 42,
    iters: int = 15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build normalized prototype keys stratified across task classes.

    Returns (keys [num_slots, d], unique_mask [num_slots]) where unique_mask marks
    non-duplicated prototypes so small live-taught banks cannot inflate top-k routing.
    """
    rng = np.random.default_rng(seed)
    x_np = _l2_normalize_np(x.detach().cpu().numpy().astype(np.float64))
    y_np = y_local.detach().cpu().numpy()
    n, d = x_np.shape

    base_per_cls = max(1, num_slots // max(1, num_classes))
    rem = max(0, num_slots - base_per_cls * num_classes)

    chosen: list[np.ndarray] = []
    unique_flags: list[bool] = []
    for c in range(num_classes):
        idx = np.where(y_np == c)[0]
        k_c = base_per_cls + (1 if c < rem else 0)
        if len(idx) == 0:
            continue
        xc = x_np[idx]
        if len(xc) <= k_c:
            for j in range(k_c):
                vec = xc[j % len(xc)].copy()
                is_unique = j < len(xc)
                if not is_unique:
                    noise = rng.normal(0.0, 1e-3, size=d)
                    vec = _l2_normalize_np(vec + noise)
                chosen.append(vec)
                unique_flags.append(is_unique)
            continue

        first = int(rng.integers(0, len(xc)))
        centers = [xc[first]]
        for _ in range(1, k_c):
            c_mat = np.stack(centers, axis=0)
            sims = xc @ c_mat.T
            max_sim = sims.max(axis=1)
            nxt = int(np.argmin(max_sim))
            centers.append(xc[nxt])
        c_mat = _l2_normalize_np(np.stack(centers, axis=0))

        for _ in range(iters):
            assign = np.argmax(xc @ c_mat.T, axis=1)
            new_centers = c_mat.copy()
            for j in range(k_c):
                members = xc[assign == j]
                if len(members) > 0:
                    new_centers[j] = _l2_normalize_np(members.mean(axis=0))
            if np.allclose(new_centers, c_mat, atol=1e-6):
                break
            c_mat = new_centers
        chosen.extend([row for row in c_mat])
        unique_flags.extend([True] * len(c_mat))

    while len(chosen) < num_slots:
        chosen.append(x_np[int(rng.integers(0, n))].copy())
        unique_flags.append(False)
    chosen = chosen[:num_slots]
    unique_flags = unique_flags[:num_slots]
    keys = _l2_normalize_np(np.stack(chosen, axis=0)).astype(np.float32)
    mask = torch.tensor(unique_flags, dtype=torch.bool)
    return torch.from_numpy(keys), mask


def _orthogonal_init_A(
    rank: int,
    hidden_size: int,
    prev_As: list[torch.Tensor],
    generator: torch.Generator,
) -> torch.Tensor:
    """Initialize A_k with orthonormal rows projected orthogonal to frozen {A_j}_{j<k}."""
    raw = torch.randn(rank, hidden_size, generator=generator, dtype=torch.float32)
    if prev_As:
        stacked = torch.cat([F.normalize(a.detach().float(), dim=-1) for a in prev_As], dim=0)
        if stacked.shape[0] > 0:
            q, _ = torch.linalg.qr(stacked.T, mode="reduced")
            raw = raw - (raw @ q) @ q.T
    q_new, _ = torch.linalg.qr(raw.T, mode="reduced")
    A = q_new.T.contiguous()
    if A.shape[0] < rank:
        pad = torch.randn(rank - A.shape[0], hidden_size, generator=generator)
        A = torch.cat([A, F.normalize(pad, dim=-1)], dim=0)
    return F.normalize(A[:rank], dim=-1).contiguous()


class SparseMemoryBank(nn.Module):
    """Per-task routed sparse key-value bank paired with a low-rank orthogonal adapter."""

    def __init__(
        self,
        bank_id: int,
        class_ids: list[int],
        label_names: list[str],
        cfg: OSCMSConfig,
        prev_As: list[torch.Tensor],
        init_keys: torch.Tensor,
        x_stats: torch.Tensor,
        y_local: torch.Tensor,
        routing_slot_mask: torch.Tensor | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.bank_id = bank_id
        self.class_ids = list(class_ids)
        self.label_names = list(label_names)
        self.num_classes = len(class_ids)
        self.slots_per_bank = cfg.slots_per_bank
        self.top_k_slots = min(cfg.top_k_slots, cfg.slots_per_bank)
        self.route_top_m_slots = min(cfg.route_top_m_slots, cfg.slots_per_bank)
        self.slot_temperature = cfg.slot_temperature
        self.adapter_scale = cfg.adapter_scale
        self.is_frozen = False
        self._checksum: str | None = None

        # Raw normalized sparse memory keys (strictly anchored to task prototypes).
        keys_norm = F.normalize(init_keys.float(), dim=-1)
        self.register_buffer("keys", keys_norm)
        if routing_slot_mask is None:
            routing_slot_mask = torch.ones(cfg.slots_per_bank, dtype=torch.bool)
        self.register_buffer("routing_slot_mask", routing_slot_mask.bool())

        # Bank-local mean prototype (eliminates LLM embedding anisotropy with ZERO cross-bank leak).
        x_norm = F.normalize(x_stats.float(), dim=-1)
        mu = x_norm.mean(dim=0)
        mu_norm = F.normalize(mu, dim=0)
        self.register_buffer("mu", mu)
        self.register_buffer("mu_norm", mu_norm)

        # Bank-centered normalized keys for sharp within-task sparse retrieval.
        keys_c = F.normalize(keys_norm - mu.unsqueeze(0), dim=-1)
        self.register_buffer("keys_local_centered", keys_c)

        # Sparse memory values — updated strictly by plain SGD (momentum=0.0).
        self.values = nn.Parameter(torch.zeros(cfg.slots_per_bank, self.num_classes))

        # Low-rank orthogonal residual adapter (A_k, B_k) — updated strictly by AdamW.
        # Rows of A_k are unit-normalized inside forward & orthogonality loss so Bank 0
        # can never explode in norm and choke later banks' plasticity.
        gen = torch.Generator(device="cpu").manual_seed(seed + 1009 * (bank_id + 1))
        init_A = _orthogonal_init_A(cfg.adapter_rank, cfg.hidden_size, prev_As, gen)
        self.A = nn.Parameter(init_A)
        self.B = nn.Parameter(torch.zeros(self.num_classes, cfg.adapter_rank))

        # Class-level sub-centroids for routing.
        centroids = []
        for c in range(self.num_classes):
            mask = y_local == c
            if mask.any():
                centroids.append(F.normalize(x_norm[mask].mean(dim=0), dim=0))
            else:
                centroids.append(mu_norm.clone())
        self.register_buffer("class_centroids", torch.stack(centroids, dim=0))

        # Regularized shrinkage diagonal inverse variance (Mahalanobis routing).
        if x_norm.shape[0] > 1:
            raw_var = x_norm.var(dim=0, unbiased=True)
        else:
            raw_var = torch.full((cfg.hidden_size,), 1e-3, dtype=torch.float32)
        mean_var = raw_var.mean().clamp(min=cfg.var_eps)
        shrunk_var = (1.0 - cfg.var_shrinkage) * raw_var + cfg.var_shrinkage * mean_var
        inv_var = 1.0 / (shrunk_var + cfg.var_eps)
        self.register_buffer("inv_var", inv_var)
        self.register_buffer("mean_var", mean_var)

        with torch.no_grad():
            own_d2 = ((x_norm - self.mu.unsqueeze(0)) ** 2 * self.inv_var.unsqueeze(0)).mean(dim=-1)
            self.register_buffer("own_maha_mean", own_d2.mean().clamp(min=1e-4))
            self.register_buffer("own_maha_std", own_d2.std(unbiased=False).clamp(min=0.05))

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute local class logits using bank-centered sparse retrieval + orthogonal adapter."""
        x_norm = F.normalize(x.float(), dim=-1)
        x_c = F.normalize(x_norm - self.mu.unsqueeze(0), dim=-1)

        # Sparse top-k retrieval over bank-centered prototype keys (anisotropy removed!).
        sims = x_c @ self.keys_local_centered.T
        topk_vals, topk_idx = torch.topk(sims, k=self.top_k_slots, dim=-1)
        attn = F.softmax(topk_vals / self.slot_temperature, dim=-1)
        sparse_weights = torch.zeros_like(sims)
        sparse_weights.scatter_(dim=-1, index=topk_idx, src=attn)
        mem_logits = sparse_weights @ self.values

        # Scale-invariant low-rank orthogonal residual adapter: B_k (Â_k x_c)
        A_unit = F.normalize(self.A, dim=-1)
        adapter_h = x_c @ A_unit.T
        adapter_logits = adapter_h @ self.B.T
        return mem_logits + self.adapter_scale * adapter_logits

    def routing_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute task-free per-sample routing features for this bank (no task anchor bias)."""
        x_norm = F.normalize(x.float(), dim=-1)
        # Standardized negative diagonal Mahalanobis distance (shift-invariant to mean anisotropy).
        d2_maha = ((x_norm - self.mu.unsqueeze(0)) ** 2 * self.inv_var.unsqueeze(0)).mean(dim=-1)
        neg_maha_z = -(d2_maha - self.own_maha_mean) / self.own_maha_std

        cos_proto = x_norm @ self.mu_norm
        cos_centroid = (x_norm @ self.class_centroids.T).max(dim=-1).values
        unique_keys = self.keys[self.routing_slot_mask]
        if unique_keys.shape[0] == 0:
            unique_keys = self.keys
        slot_sims = x_norm @ unique_keys.T
        k_eff = min(self.route_top_m_slots, unique_keys.shape[0])
        cos_slot_topk = slot_sims.topk(k=k_eff, dim=-1).values.mean(dim=-1)

        return {
            "cos_proto": cos_proto,
            "cos_centroid": cos_centroid,
            "cos_slot_topk": cos_slot_topk,
            "neg_maha_z": neg_maha_z,
            "raw_d2_maha": d2_maha,
        }

    def state_digest(self) -> str:
        """SHA-256 checksum over all learned parameters and routing buffers."""
        h = hashlib.sha256()
        for name, param in sorted(self.named_parameters()):
            h.update(name.encode("utf-8"))
            h.update(_tensor_sha256(param).encode("utf-8"))
        for name, buf in sorted(self.named_buffers()):
            h.update(name.encode("utf-8"))
            h.update(_tensor_sha256(buf).encode("utf-8"))
        return h.hexdigest()

    def freeze(self) -> str:
        """Strictly freeze all bank parameters and record immutable checksum."""
        for p in self.parameters():
            p.requires_grad = False
        self.is_frozen = True
        self._checksum = self.state_digest()
        return self._checksum

    def verify_integrity(self) -> bool:
        if not self.is_frozen or self._checksum is None:
            return False
        return self.state_digest() == self._checksum


class SurpriseEpisodicBuffer:
    """5% episodic buffer: 50% highest-loss (surprising) + 50% diverse samples."""

    def __init__(self, buffer_fraction: float = 0.05) -> None:
        self.buffer_fraction = buffer_fraction
        self.embeddings: list[torch.Tensor] = []
        self.bank_ids: list[torch.Tensor] = []
        self.local_labels: list[torch.Tensor] = []
        self.global_labels: list[torch.Tensor] = []
        self.stats: list[dict[str, Any]] = []

    def add_task_samples(
        self,
        x: torch.Tensor,
        y_local: torch.Tensor,
        y_global: torch.Tensor,
        per_sample_losses: torch.Tensor,
        bank_id: int,
    ) -> dict[str, Any]:
        n = x.shape[0]
        budget = max(2, int(round(self.buffer_fraction * n)))
        budget = min(budget, n)
        n_surprise = max(1, budget // 2)
        n_diverse = max(0, budget - n_surprise)

        losses_np = per_sample_losses.detach().cpu().numpy()
        order_desc = np.argsort(-losses_np)
        surprise_idx = [int(i) for i in order_desc[:n_surprise]]

        x_norm = _l2_normalize_np(x.detach().cpu().numpy().astype(np.float64))
        remaining = [i for i in range(n) if i not in surprise_idx]
        diverse_idx: list[int] = []
        if n_diverse > 0 and remaining:
            selected = list(surprise_idx)
            for _ in range(min(n_diverse, len(remaining))):
                sel_mat = x_norm[selected]
                best_cand = None
                best_min_sim = float("inf")
                for cand in remaining:
                    max_sim = float((sel_mat @ x_norm[cand]).max())
                    if max_sim < best_min_sim:
                        best_min_sim = max_sim
                        best_cand = cand
                if best_cand is not None:
                    diverse_idx.append(best_cand)
                    selected.append(best_cand)
                    remaining.remove(best_cand)

        chosen = sorted(surprise_idx + diverse_idx)
        idx_t = torch.tensor(chosen, dtype=torch.long)
        self.embeddings.append(x[idx_t].detach().cpu())
        self.bank_ids.append(torch.full((len(chosen),), bank_id, dtype=torch.long))
        self.local_labels.append(y_local[idx_t].detach().cpu())
        self.global_labels.append(y_global[idx_t].detach().cpu())

        stat = {
            "bank_id": bank_id,
            "task_size": n,
            "kept": len(chosen),
            "fraction": round(len(chosen) / max(1, n), 4),
            "n_surprise": len(surprise_idx),
            "n_diverse": len(diverse_idx),
            "mean_surprise_loss": float(losses_np[surprise_idx].mean()),
            "mean_task_loss": float(losses_np.mean()),
        }
        self.stats.append(stat)
        return stat

    def get_all(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.cat(self.embeddings, dim=0),
            torch.cat(self.bank_ids, dim=0),
            torch.cat(self.local_labels, dim=0),
            torch.cat(self.global_labels, dim=0),
        )

    def total_samples(self) -> int:
        return sum(int(t.shape[0]) for t in self.embeddings)


class OSCMSModel(nn.Module):
    """Task-free continual learner composed of frozen Spark-X2.6-4B sparse banks."""

    def __init__(self, cfg: OSCMSConfig, seed: int = 42) -> None:
        super().__init__()
        self.cfg = cfg
        self.seed = seed
        self.banks = nn.ModuleList()
        self.buffer = SurpriseEpisodicBuffer(cfg.buffer_fraction)
        self.global_class_to_bank: dict[int, tuple[int, int]] = {}
        self.total_classes = 0

        self.route_log_weights = nn.Parameter(
            torch.tensor(
                [
                    math.log(max(cfg.w_cos_proto, 1e-4)),
                    math.log(max(cfg.w_cos_centroid, 1e-4)),
                    math.log(max(cfg.w_maha, 1e-4)),
                    math.log(max(cfg.w_slot_topk, 1e-4)),
                ],
                dtype=torch.float32,
            )
        )
        self.route_log_temp = nn.Parameter(
            torch.tensor(math.log(max(cfg.route_temperature, 1e-3)), dtype=torch.float32)
        )
        self.bank_biases = nn.ParameterList()

        self.ortho_logs: list[dict[str, float]] = []
        self.sleep_logs: list[dict[str, float]] = []
        self.integrity_history: list[bool] = []

    def _effective_routing_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = torch.exp(self.route_log_weights.clamp(min=-6.0, max=2.5))
        tau = torch.exp(self.route_log_temp.clamp(min=math.log(0.01), max=math.log(1.0)))
        return w, tau

    def compute_routing_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute task-free routing logits across all active banks: (batch, num_banks)."""
        if len(self.banks) == 0:
            raise RuntimeError("No memory banks registered in OS-CMS.")
        w, tau = self._effective_routing_weights()
        cols = []
        for k, bank in enumerate(self.banks):
            feats = bank.routing_features(x)
            neg_maha = feats["neg_maha_z"].clamp(min=-4.0, max=4.0) / 10.0
            score = (
                w[0] * feats["cos_proto"]
                + w[1] * feats["cos_centroid"]
                + w[2] * neg_maha
                + w[3] * feats["cos_slot_topk"]
                + self.bank_biases[k]
            )
            cols.append(score / tau)
        return torch.stack(cols, dim=-1)

    def predict_global_logprobs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Task-free probabilistic prediction over all seen global classes."""
        route_logits = self.compute_routing_logits(x)
        route_log_probs = F.log_softmax(route_logits, dim=-1)
        route_probs = torch.exp(route_log_probs)

        batch_size = x.shape[0]
        global_lp = torch.full(
            (batch_size, self.total_classes), -1e9, dtype=torch.float32, device=x.device
        )
        for k, bank in enumerate(self.banks):
            local_logits = bank.forward_logits(x)
            local_lp = F.log_softmax(local_logits, dim=-1)
            combined = route_log_probs[:, k : k + 1] + local_lp
            for local_c, global_c in enumerate(bank.class_ids):
                global_lp[:, global_c] = combined[:, local_c]
        return global_lp, route_probs

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> dict[str, Any]:
        """Task-free inference returning global class, predicted bank, and confidence."""
        self.eval()
        global_lp, route_probs = self.predict_global_logprobs(x)
        class_probs = torch.exp(global_lp)
        return {
            "pred_global": global_lp.argmax(dim=-1),
            "pred_bank": route_probs.argmax(dim=-1),
            "bank_conf": route_probs.max(dim=-1).values,
            "cls_conf": class_probs.max(dim=-1).values,
            "route_probs": route_probs,
            "global_log_probs": global_lp,
        }

    def add_and_train_task(
        self,
        x_train: torch.Tensor,
        y_local: torch.Tensor,
        y_global: torch.Tensor,
        class_ids: list[int],
        label_names: list[str],
        epochs: int | None = None,
        run_sleep_cycle: bool = True,
    ) -> dict[str, Any]:
        """Allocate Bank k, train with SGD (values) + AdamW (orthogonal adapter), freeze strictly."""
        torch.manual_seed(self.seed + len(self.banks) * 17)
        bank_id = len(self.banks)
        x_norm = F.normalize(x_train.float(), dim=-1)

        init_keys, unique_mask = _kmeans_prototypes(
            x_norm,
            y_local,
            num_slots=self.cfg.slots_per_bank,
            num_classes=len(class_ids),
            seed=self.seed + bank_id * 31,
        )

        # Unit-row-normalized snapshots of frozen previous adapters ensure scale-invariant orthogonality.
        prev_As = [F.normalize(b.A.detach().float(), dim=-1).clone() for b in self.banks]

        bank = SparseMemoryBank(
            bank_id=bank_id,
            class_ids=class_ids,
            label_names=label_names,
            cfg=self.cfg,
            prev_As=prev_As,
            init_keys=init_keys,
            x_stats=x_norm,
            y_local=y_local,
            routing_slot_mask=unique_mask,
            seed=self.seed,
        )
        self.banks.append(bank)
        self.bank_biases.append(nn.Parameter(torch.zeros((), dtype=torch.float32)))

        for local_c, global_c in enumerate(class_ids):
            self.global_class_to_bank[global_c] = (bank_id, local_c)
        self.total_classes = max(self.total_classes, max(class_ids) + 1)

        # Precompute orthonormal basis Q of span(prev_As) for exact complement projection.
        prev_Q: torch.Tensor | None = None
        if prev_As:
            stacked = torch.cat(prev_As, dim=0)
            prev_Q, _ = torch.linalg.qr(stacked.T, mode="reduced")

        # Optimizer Separation Rule:
        #   - Plain SGD (zero momentum leak) for sparse memory values
        #   - Fresh AdamW strictly for orthogonal adapter (A_k, B_k)
        opt_values = torch.optim.SGD(
            [bank.values], lr=self.cfg.sgd_lr, momentum=0.0, weight_decay=0.0
        )
        opt_adapter = torch.optim.AdamW(
            [bank.A, bank.B],
            lr=self.cfg.adamw_lr,
            weight_decay=self.cfg.adamw_weight_decay,
        )

        n_epochs = self.cfg.epochs_per_task if epochs is None else epochs
        n_samples = x_norm.shape[0]
        batch_size = min(self.cfg.batch_size, n_samples)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + bank_id * 101)

        bank.train()
        final_ce = 0.0
        final_ortho = 0.0
        for _ in range(n_epochs):
            perm = torch.randperm(n_samples, generator=gen)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                xb = x_norm[idx]
                yb = y_local[idx]

                opt_values.zero_grad(set_to_none=True)
                opt_adapter.zero_grad(set_to_none=True)

                logits = bank.forward_logits(xb)
                loss_ce = F.cross_entropy(logits, yb)

                # Explicit scale-invariant orthogonality penalty: sum_{j < k} ||Â_k Â_j^T||_F^2
                A_unit = F.normalize(bank.A, dim=-1)
                loss_ortho = torch.zeros((), dtype=torch.float32)
                for prev_A in prev_As:
                    gram = A_unit @ prev_A.T
                    loss_ortho = loss_ortho + torch.sum(gram * gram)

                total_loss = loss_ce + self.cfg.ortho_lambda * loss_ortho
                total_loss.backward()

                opt_values.step()
                opt_adapter.step()

                # Maintain exact unit-row norm & strict orthogonality in the complement of prev_As.
                with torch.no_grad():
                    if prev_Q is not None:
                        bank.A.data = bank.A.data - (bank.A.data @ prev_Q) @ prev_Q.T
                    bank.A.data = F.normalize(bank.A.data, dim=-1)

                final_ce = float(loss_ce.item())
                final_ortho = float(loss_ortho.item())

        max_frob = 0.0
        max_cos = 0.0
        with torch.no_grad():
            Ak_norm = F.normalize(bank.A.float(), dim=-1)
            for prev_A in prev_As:
                gram = Ak_norm @ prev_A.T
                frob = float(torch.linalg.matrix_norm(gram, ord="fro").item())
                cos_val = float(gram.abs().max().item())
                max_frob = max(max_frob, frob)
                max_cos = max(max_cos, cos_val)

            bank.eval()
            full_logits = bank.forward_logits(x_norm)
            sample_losses = F.cross_entropy(full_logits, y_local, reduction="none")
            train_acc = float((full_logits.argmax(dim=-1) == y_local).float().mean().item() * 100.0)

        checksum = bank.freeze()
        all_intact = self.verify_all_frozen_banks()
        self.integrity_history.append(all_intact)
        if not all_intact:
            raise RuntimeError("Frozen bank integrity check FAILED after training new bank!")

        buf_stat = self.buffer.add_task_samples(
            x_norm, y_local, y_global, sample_losses, bank_id
        )

        ortho_stat = {
            "bank_id": bank_id,
            "final_ce": round(final_ce, 5),
            "final_ortho_loss": round(final_ortho, 8),
            "max_frob_overlap": round(max_frob, 8),
            "max_row_cosine": round(max_cos, 8),
            "train_acc_pct": round(train_acc, 2),
        }
        self.ortho_logs.append(ortho_stat)

        sleep_stat: dict[str, float] = {}
        if run_sleep_cycle and len(self.banks) >= 2:
            sleep_stat = self.run_sleep_cycle()

        return {
            "bank_id": bank_id,
            "checksum": checksum[:16],
            "all_frozen_intact": all_intact,
            "ortho": ortho_stat,
            "buffer": buf_stat,
            "sleep": sleep_stat,
        }

    def run_sleep_cycle(self) -> dict[str, float]:
        """Calibrate ONLY routing scalars/biases on the 5% surprise-gated buffer."""
        xb, bank_y, _, _ = self.buffer.get_all()
        if xb.shape[0] == 0 or len(self.banks) < 2:
            return {}

        prior_lw = torch.tensor(
            [
                math.log(max(self.cfg.w_cos_proto, 1e-4)),
                math.log(max(self.cfg.w_cos_centroid, 1e-4)),
                math.log(max(self.cfg.w_maha, 1e-4)),
                math.log(max(self.cfg.w_slot_topk, 1e-4)),
            ],
            dtype=torch.float32,
        )
        prior_lt = torch.tensor(
            math.log(max(self.cfg.route_temperature, 1e-3)), dtype=torch.float32
        )

        for b in self.banks:
            for p in b.parameters():
                assert not p.requires_grad, f"Bank {b.bank_id} leaked requires_grad=True!"

        router_params = [self.route_log_weights, self.route_log_temp] + list(self.bank_biases)
        opt = torch.optim.Adam(router_params, lr=self.cfg.sleep_lr)

        with torch.no_grad():
            init_logits = self.compute_routing_logits(xb)
            init_loss = float(F.cross_entropy(init_logits, bank_y).item())
            init_acc = float((init_logits.argmax(dim=-1) == bank_y).float().mean().item() * 100.0)

        for _ in range(self.cfg.sleep_epochs):
            opt.zero_grad(set_to_none=True)
            r_logits = self.compute_routing_logits(xb)
            loss_route = F.cross_entropy(r_logits, bank_y)
            reg_w = torch.sum((self.route_log_weights - prior_lw) ** 2)
            reg_t = (self.route_log_temp - prior_lt) ** 2
            reg_b = sum(torch.sum(bias**2) for bias in self.bank_biases)
            loss = loss_route + self.cfg.sleep_reg * (reg_w + reg_t + 3.0 * reg_b)
            loss.backward()
            opt.step()

        with torch.no_grad():
            final_logits = self.compute_routing_logits(xb)
            final_loss = float(F.cross_entropy(final_logits, bank_y).item())
            final_acc = float((final_logits.argmax(dim=-1) == bank_y).float().mean().item() * 100.0)
            assert self.verify_all_frozen_banks(), "Frozen bank corrupted during Sleep Cycle!"
            w, tau = self._effective_routing_weights()

        stat = {
            "num_banks": len(self.banks),
            "buffer_samples": int(xb.shape[0]),
            "init_route_loss": round(init_loss, 4),
            "final_route_loss": round(final_loss, 4),
            "init_route_acc_pct": round(init_acc, 2),
            "final_route_acc_pct": round(final_acc, 2),
            "route_temp": round(float(tau.item()), 4),
            "weights": [round(float(v), 4) for v in w.tolist()],
            "biases": [round(float(b.item()), 4) for b in self.bank_biases],
        }
        self.sleep_logs.append(stat)
        return stat

    def verify_all_frozen_banks(self) -> bool:
        return all(b.verify_integrity() for b in self.banks)

    def get_label_name(self, global_class_id: int) -> str:
        bank_id, local_c = self.global_class_to_bank[global_class_id]
        return self.banks[bank_id].label_names[local_c]

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        banks_meta = [
            {
                "bank_id": b.bank_id,
                "class_ids": b.class_ids,
                "label_names": b.label_names,
                "checksum": b._checksum,
                "state_dict": b.state_dict(),
            }
            for b in self.banks
        ]
        payload = {
            "cfg": self.cfg.__dict__,
            "seed": self.seed,
            "total_classes": self.total_classes,
            "global_class_to_bank": self.global_class_to_bank,
            "route_log_weights": self.route_log_weights.detach().cpu(),
            "route_log_temp": self.route_log_temp.detach().cpu(),
            "bank_biases": [b.detach().cpu() for b in self.bank_biases],
            "banks_meta": banks_meta,
            "buffer": {
                "embeddings": self.buffer.embeddings,
                "bank_ids": self.buffer.bank_ids,
                "local_labels": self.buffer.local_labels,
                "global_labels": self.buffer.global_labels,
                "stats": self.buffer.stats,
            },
            "ortho_logs": self.ortho_logs,
            "sleep_logs": self.sleep_logs,
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "OSCMSModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = OSCMSConfig(**payload["cfg"])
        model = cls(cfg=cfg, seed=payload["seed"])
        model.total_classes = payload["total_classes"]
        model.global_class_to_bank = dict(payload["global_class_to_bank"])
        with torch.no_grad():
            model.route_log_weights.copy_(payload["route_log_weights"])
            model.route_log_temp.copy_(payload["route_log_temp"])
        for bm, bias_t in zip(payload["banks_meta"], payload["bank_biases"]):
            dummy_x = torch.zeros(1, cfg.hidden_size)
            dummy_y = torch.zeros(1, dtype=torch.long)
            bank = SparseMemoryBank(
                bank_id=bm["bank_id"],
                class_ids=bm["class_ids"],
                label_names=bm["label_names"],
                cfg=cfg,
                prev_As=[],
                init_keys=torch.zeros(cfg.slots_per_bank, cfg.hidden_size),
                x_stats=dummy_x,
                y_local=dummy_y,
                seed=model.seed,
            )
            bank.load_state_dict(bm["state_dict"])
            bank.freeze()
            if bm["checksum"] and bank._checksum != bm["checksum"]:
                raise RuntimeError(f"Checksum mismatch loading bank {bm['bank_id']}!")
            model.banks.append(bank)
            model.bank_biases.append(nn.Parameter(bias_t.clone()))
        buf = payload["buffer"]
        model.buffer.embeddings = buf["embeddings"]
        model.buffer.bank_ids = buf["bank_ids"]
        model.buffer.local_labels = buf["local_labels"]
        model.buffer.global_labels = buf["global_labels"]
        model.buffer.stats = buf["stats"]
        model.ortho_logs = payload["ortho_logs"]
        model.sleep_logs = payload["sleep_logs"]
        return model
