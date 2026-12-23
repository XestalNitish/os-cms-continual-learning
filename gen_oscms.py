"""Gen-OS-CMS: Generative Orthogonal Sparse Continuum Memory System.

Additive Phase 2 upgrade over OS-CMS for frozen Spark-X2.6-4B (Track B native):
1. Frozen Sparse Generative Memory Capsules per bank (SHA-256 verified, 0% drift).
2. Contrastive Margin Calibration (Sleep Cycle): keeps all frozen bank prototypes
   strictly untouched while learning a lightweight per-bank orthogonal projection
   + discriminative margin head via Hard-Negative Triplet Margin Loss using the
   5% surprise-gated episodic buffer + hard negatives from frozen bank prototypes.
   Strictly enforces routing_slot_mask so padded slots are never scored.
3. Uncertainty-Aware Top-2 Blending & OOD Base-Passthrough Gate:
   - Computes per-bank calibrated leave-one-out similarity threshold tau_k (5th pct).
     Queries falling below every bank's threshold route to BASE_PASSTHROUGH
     (zero injected memory context -> untouched base Spark-X2.6-4B).
   - If top-1 vs top-2 margin < delta, blends top sparse capsules from both banks.
4. Track B Generative Capsule Injection within a strict <= 250 injected-token cap.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class MemoryCapsule:
    """Compact structured fact/API/rule entry stored inside a frozen bank."""

    capsule_id: str
    title: str
    content: str
    example_query: str


@dataclass
class GenOSCMSConfig:
    hidden_size: int = 2560
    slots_per_bank: int = 32
    top_k_capsules: int = 3
    max_injected_tokens: int = 250
    # Base Phase 1 routing weights (for comparison & OOD anchor)
    route_top_m_slots: int = 3
    var_shrinkage: float = 0.25
    var_eps: float = 1e-4
    w_slot_topk: float = 1.00
    w_cos_proto: float = 0.10
    w_maha: float = 0.15
    # Phase 2 Contrastive Margin Calibration
    metric_rank: int = 32
    contrastive_margin: float = 0.12
    contrastive_weight: float = 0.15
    ortho_lambda: float = 5.0
    sleep_epochs: int = 80
    sleep_lr: float = 0.005
    sleep_weight_decay: float = 1e-2
    buffer_fraction: float = 0.05
    # OOD Base-Passthrough & Top-2 Uncertainty Blending
    ood_percentile: float = 5.0
    ood_margin_slack: float = 0.10
    uncertainty_delta: float = 0.025
    enable_ood_gate: bool = True
    enable_top2_fallback: bool = True


def estimate_tokens(text: str) -> int:
    """Conservative token estimator (~1.35 tokens/word or chars/3.5, whichever is larger)."""
    if not text:
        return 0
    by_words = int(math.ceil(len(text.split()) * 1.35))
    by_chars = int(math.ceil(len(text) / 3.5))
    return max(1, by_words, by_chars)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _l2_normalize_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def _build_unique_prototype_keys(
    x_norm: torch.Tensor, max_slots: int, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select up to max_slots normalized prototypes and mark padded slots False."""
    n, d = x_norm.shape
    if n <= max_slots:
        keys = torch.zeros(max_slots, d, dtype=torch.float32)
        mask = torch.zeros(max_slots, dtype=torch.bool)
        keys[:n] = x_norm.float()
        mask[:n] = True
        return keys, mask

    # Farthest-point diverse seeding + spherical k-means when n > max_slots.
    rng = np.random.default_rng(seed)
    x_np = _l2_normalize_np(x_norm.detach().cpu().numpy().astype(np.float64))
    centers = [x_np[int(rng.integers(0, n))]]
    for _ in range(1, max_slots):
        sims = x_np @ np.stack(centers, axis=0).T
        nxt = int(np.argmin(sims.max(axis=1)))
        centers.append(x_np[nxt])
    c_mat = _l2_normalize_np(np.stack(centers, axis=0))
    for _ in range(12):
        assign = np.argmax(x_np @ c_mat.T, axis=1)
        new_c = c_mat.copy()
        for j in range(max_slots):
            mem = x_np[assign == j]
            if len(mem) > 0:
                new_c[j] = _l2_normalize_np(mem.mean(axis=0))
        if np.allclose(new_c, c_mat, atol=1e-6):
            break
        c_mat = new_c
    keys = torch.from_numpy(_l2_normalize_np(c_mat).astype(np.float32))
    mask = torch.ones(max_slots, dtype=torch.bool)
    return keys, mask


def _orthogonal_init_P(
    rank: int, hidden_size: int, prev_Ps: list[torch.Tensor], generator: torch.Generator
) -> torch.Tensor:
    """Initialize orthonormal rows projected orthogonal to frozen {P_j}_{j<k}."""
    raw = torch.randn(rank, hidden_size, generator=generator, dtype=torch.float32)
    if prev_Ps:
        stacked = torch.cat([F.normalize(p.detach().float(), dim=-1) for p in prev_Ps], dim=0)
        if stacked.shape[0] > 0:
            q, _ = torch.linalg.qr(stacked.T, mode="reduced")
            raw = raw - (raw @ q) @ q.T
    q_new, _ = torch.linalg.qr(raw.T, mode="reduced")
    P = q_new.T.contiguous()
    if P.shape[0] < rank:
        pad = torch.randn(rank - P.shape[0], hidden_size, generator=generator)
        P = torch.cat([P, F.normalize(pad, dim=-1)], dim=0)
    return F.normalize(P[:rank], dim=-1).contiguous()


class GenMemoryBank(nn.Module):
    """Frozen per-task bank holding sparse generative capsules & prototype geometry."""

    def __init__(
        self,
        bank_id: int,
        task_name: str,
        x_train: torch.Tensor,
        capsules: Sequence[MemoryCapsule],
        capsule_keys: torch.Tensor,
        cfg: GenOSCMSConfig,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.bank_id = bank_id
        self.task_name = task_name
        self.capsules = list(capsules)
        self.route_top_m_slots = cfg.route_top_m_slots
        self.is_frozen = False
        self._checksum: str | None = None

        x_norm = F.normalize(x_train.float(), dim=-1)
        cap_keys = F.normalize(capsule_keys.float(), dim=-1)
        self.register_buffer("capsule_keys", cap_keys)

        keys, mask = _build_unique_prototype_keys(x_norm, cfg.slots_per_bank, seed=seed + bank_id * 31)
        self.register_buffer("keys", keys)
        self.register_buffer("routing_slot_mask", mask)

        mu = x_norm.mean(dim=0)
        mu_norm = F.normalize(mu, dim=0)
        self.register_buffer("mu", mu)
        self.register_buffer("mu_norm", mu_norm)

        if x_norm.shape[0] > 1:
            raw_var = x_norm.var(dim=0, unbiased=True)
        else:
            raw_var = torch.full((cfg.hidden_size,), 1e-3, dtype=torch.float32)
        mean_var = raw_var.mean().clamp(min=cfg.var_eps)
        shrunk_var = (1.0 - cfg.var_shrinkage) * raw_var + cfg.var_shrinkage * mean_var
        inv_var = 1.0 / (shrunk_var + cfg.var_eps)
        self.register_buffer("inv_var", inv_var)

        with torch.no_grad():
            own_d2 = ((x_norm - self.mu.unsqueeze(0)) ** 2 * self.inv_var.unsqueeze(0)).mean(dim=-1)
            self.register_buffer("own_maha_mean", own_d2.mean().clamp(min=1e-4))
            self.register_buffer("own_maha_std", own_d2.std(unbiased=False).clamp(min=0.05))

            # Calibrate OOD similarity threshold tau_k using leave-one-out top-m similarity.
            sims = x_norm @ x_norm.T
            if x_norm.shape[0] > 1:
                sims.fill_diagonal_(-1e9)
                k_eff = min(cfg.route_top_m_slots, x_norm.shape[0] - 1)
                loo_scores = sims.topk(k=k_eff, dim=-1).values.mean(dim=-1).cpu().numpy()
                tau_raw = float(np.percentile(loo_scores, cfg.ood_percentile))
                tau_k = tau_raw - cfg.ood_margin_slack
                self.register_buffer("ood_mean", torch.tensor(float(loo_scores.mean()), dtype=torch.float32))
                self.register_buffer("ood_std", torch.tensor(max(float(loo_scores.std()), 1e-3), dtype=torch.float32))
            else:
                tau_k = 0.85
                self.register_buffer("ood_mean", torch.tensor(0.90, dtype=torch.float32))
                self.register_buffer("ood_std", torch.tensor(0.05, dtype=torch.float32))
            self.register_buffer("tau_ood", torch.tensor(tau_k, dtype=torch.float32))

    def unique_keys(self) -> torch.Tensor:
        uk = self.keys[self.routing_slot_mask]
        return uk if uk.shape[0] > 0 else self.keys

    def base_routing_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x_norm = F.normalize(x.float(), dim=-1)
        uk = self.unique_keys()
        sims = x_norm @ uk.T
        k_eff = min(self.route_top_m_slots, uk.shape[0])
        cos_slot_topk = sims.topk(k=k_eff, dim=-1).values.mean(dim=-1)
        cos_proto = x_norm @ self.mu_norm
        d2_maha = ((x_norm - self.mu.unsqueeze(0)) ** 2 * self.inv_var.unsqueeze(0)).mean(dim=-1)
        neg_maha_z = -(d2_maha - self.own_maha_mean) / self.own_maha_std
        return {
            "cos_slot_topk": cos_slot_topk,
            "cos_proto": cos_proto,
            "neg_maha_z": neg_maha_z,
            "ood_margin": cos_slot_topk - self.tau_ood,
        }

    def retrieve_capsules(
        self, x_single: torch.Tensor, top_k: int = 3
    ) -> list[tuple[MemoryCapsule, float]]:
        """Retrieve top-k sparse memory capsules matching a single query vector (d,)."""
        if not self.capsules:
            return []
        q = F.normalize(x_single.float().view(1, -1), dim=-1)
        sims = (q @ self.capsule_keys.T).squeeze(0)
        k_eff = min(top_k, sims.shape[0])
        vals, idxs = torch.topk(sims, k=k_eff)
        return [(self.capsules[int(i)], float(v)) for v, i in zip(vals.tolist(), idxs.tolist())]

    def state_digest(self) -> str:
        """SHA-256 digest over frozen buffers AND stored generative capsules."""
        h = hashlib.sha256()
        h.update(self.task_name.encode("utf-8"))
        for c in self.capsules:
            h.update(f"{c.capsule_id}|{c.title}|{c.content}\n".encode("utf-8"))
        for name, buf in sorted(self.named_buffers()):
            h.update(name.encode("utf-8"))
            h.update(_tensor_sha256(buf).encode("utf-8"))
        return h.hexdigest()

    def freeze(self) -> str:
        for p in self.parameters():
            p.requires_grad = False
        self.is_frozen = True
        self._checksum = self.state_digest()
        return self._checksum

    def verify_integrity(self) -> bool:
        return bool(self.is_frozen and self._checksum is not None and self.state_digest() == self._checksum)


class ContrastiveMetricHead(nn.Module):
    """Lightweight per-bank orthogonal discriminative metric head updated in Sleep Cycle.

    Scores bank k via:
      - An orthogonal low-rank subspace projection P_k (rank x d, unit-row-normed)
        measuring cosine alignment against bank k's frozen unique prototype keys.
      - A unit-regularized discriminative linear margin vector w_k (centered).
    """

    def __init__(
        self,
        bank_id: int,
        hidden_size: int,
        rank: int,
        prev_Ps: list[torch.Tensor],
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.bank_id = bank_id
        gen = torch.Generator(device="cpu").manual_seed(seed + 4099 * (bank_id + 1))
        init_P = _orthogonal_init_P(rank, hidden_size, prev_Ps, gen)
        self.P = nn.Parameter(init_P)
        self.w = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def score_delta(
        self,
        x_norm: torch.Tensor,
        anchor: torch.Tensor,
        bank_unique_keys: torch.Tensor,
        top_m: int = 3,
        exclude_self: bool = False,
    ) -> torch.Tensor:
        xc = F.normalize(x_norm - anchor.unsqueeze(0), dim=-1)
        kc = F.normalize(bank_unique_keys - anchor.unsqueeze(0), dim=-1)

        P_unit = F.normalize(self.P, dim=-1)
        px = F.normalize(xc @ P_unit.T, dim=-1)
        pk = F.normalize(kc @ P_unit.T, dim=-1)
        raw_sims = px @ pk.T
        if exclude_self:
            orig_sims = x_norm @ bank_unique_keys.T
            raw_sims = raw_sims.masked_fill(orig_sims > 0.9995, -1e9)
        k_eff = min(top_m, max(1, pk.shape[0] - (1 if exclude_self else 0)))
        proj_sim = raw_sims.topk(k=k_eff, dim=-1).values.mean(dim=-1)

        # Discriminative margin direction (separates hard lexical-overlap pairs cleanly).
        lin_score = xc @ self.w + self.b
        return 0.08 * proj_sim + 0.92 * lin_score


def build_injected_prompt(
    user_query: str,
    capsules: Sequence[tuple[int, MemoryCapsule, float]],
    max_tokens: int = 250,
) -> tuple[str, str | None, int]:
    """Assemble (user_query, system_prompt_or_None, injected_tokens) under token cap."""
    if not capsules:
        return user_query, None, 0

    header = (
        "Use ONLY the relevant retrieved memory entry below to answer accurately. "
        "Follow exact commands, API function/parameter names, JSON schema keys/enums, "
        "and numeric policies verbatim. Return ONLY the requested answer/code/JSON "
        "with no extra commentary or markdown fences unless requested."
    )
    lines: list[str] = ["Retrieved Memory:"]
    used = estimate_tokens(header + "\n" + lines[0])
    included = 0
    for bank_id, cap, _ in capsules:
        entry = f"- [B{bank_id}:{cap.capsule_id}] {cap.title}: {cap.content}"
        cost = estimate_tokens(entry)
        if included > 0 and used + cost > max_tokens:
            break
        if included == 0 and used + cost > max_tokens:
            # Hard-trim single oversized entry defensively to guarantee cap.
            avail_chars = max(40, int((max_tokens - used) * 3.0))
            entry = entry[:avail_chars]
            cost = estimate_tokens(entry)
        lines.append(entry)
        used += cost
        included += 1

    sys_prompt = header + "\n" + "\n".join(lines)
    return user_query, sys_prompt, used


class GenOSCMS(nn.Module):
    """Task-free Generative Orthogonal Sparse Continuum Memory System."""

    def __init__(self, cfg: GenOSCMSConfig, seed: int = 42) -> None:
        super().__init__()
        self.cfg = cfg
        self.seed = seed
        self.banks = nn.ModuleList()
        self.metric_heads = nn.ModuleList()
        self.buffer_x: list[torch.Tensor] = []
        self.buffer_bank_id: list[torch.Tensor] = []
        self.global_anchor: torch.Tensor | None = None
        self.buffer_stats: list[dict[str, Any]] = []
        self.sleep_logs: list[dict[str, Any]] = []
        self.ortho_logs: list[dict[str, Any]] = []

    def _update_buffer(self, x_norm: torch.Tensor, bank_id: int) -> dict[str, Any]:
        """Store 5% surprise-gated samples (50% farthest-from-mean surprising + 50% diverse)."""
        n = x_norm.shape[0]
        budget = max(2, int(round(self.cfg.buffer_fraction * n)))
        budget = min(budget, n)
        n_surp = max(1, budget // 2)
        n_div = max(0, budget - n_surp)

        # Compute intra-bank surprise score (lowest cosine to bank mean / neighbors).
        mu = F.normalize(x_norm.mean(dim=0), dim=0)
        surprise = -(x_norm @ mu)
        order = torch.argsort(surprise, descending=True).tolist()
        surp_idx = order[:n_surp]

        remaining = [i for i in range(n) if i not in surp_idx]
        div_idx: list[int] = []
        x_np = x_norm.detach().cpu().numpy()
        selected = list(surp_idx)
        for _ in range(min(n_div, len(remaining))):
            sel_mat = x_np[selected]
            cand = min(remaining, key=lambda c: float((sel_mat @ x_np[c]).max()))
            div_idx.append(cand)
            selected.append(cand)
            remaining.remove(cand)

        chosen = sorted(surp_idx + div_idx)
        idx_t = torch.tensor(chosen, dtype=torch.long)
        self.buffer_x.append(x_norm[idx_t].detach().cpu())
        self.buffer_bank_id.append(torch.full((len(chosen),), bank_id, dtype=torch.long))
        stat = {
            "bank_id": bank_id,
            "task_size": n,
            "kept": len(chosen),
            "n_surprise": len(surp_idx),
            "n_diverse": len(div_idx),
        }
        self.buffer_stats.append(stat)
        return stat

    def _compute_phase1_scores(self, x: torch.Tensor, exclude_self: bool = False) -> torch.Tensor:
        """Exact Phase 1 calibrated cosine + prototype + shrinkage Mahalanobis scores."""
        x_norm = F.normalize(x.float(), dim=-1)
        cols = []
        for bank in self.banks:
            f = bank.base_routing_features(x_norm)
            if exclude_self:
                uk = bank.unique_keys()
                sims = x_norm @ uk.T
                sims = sims.masked_fill(sims > 0.9995, -1e9)
                k_eff = min(bank.route_top_m_slots, max(1, uk.shape[0] - 1))
                cos_slot = sims.topk(k=k_eff, dim=-1).values.mean(dim=-1)
            else:
                cos_slot = f["cos_slot_topk"]
            neg_maha = f["neg_maha_z"].clamp(min=-4.0, max=4.0) / 10.0
            s = (
                self.cfg.w_slot_topk * cos_slot
                + self.cfg.w_cos_proto * f["cos_proto"]
                + self.cfg.w_maha * neg_maha
            )
            cols.append(s)
        return torch.stack(cols, dim=-1)

    def _compute_contrastive_scores(
        self,
        x: torch.Tensor,
        base_scores: torch.Tensor | None = None,
        exclude_self: bool = False,
    ) -> torch.Tensor:
        x_norm = F.normalize(x.float(), dim=-1)
        if base_scores is None:
            base_scores = self._compute_phase1_scores(x_norm, exclude_self=exclude_self)
        if self.global_anchor is None or len(self.metric_heads) != len(self.banks):
            return base_scores
        deltas = []
        for k, (bank, head) in enumerate(zip(self.banks, self.metric_heads)):
            deltas.append(
                head.score_delta(
                    x_norm,
                    self.global_anchor,
                    bank.unique_keys(),
                    top_m=self.cfg.route_top_m_slots,
                    exclude_self=exclude_self,
                )
            )
        delta_mat = torch.stack(deltas, dim=-1)
        return base_scores + self.cfg.contrastive_weight * delta_mat

    def _compute_ood_margins(self, x: torch.Tensor) -> torch.Tensor:
        cols = []
        for bank in self.banks:
            cols.append(bank.base_routing_features(x)["ood_margin"])
        return torch.stack(cols, dim=-1)

    def add_bank(
        self,
        task_name: str,
        x_train: torch.Tensor,
        capsules: Sequence[MemoryCapsule],
        capsule_keys: torch.Tensor,
        run_sleep_cycle: bool = True,
    ) -> dict[str, Any]:
        """Add & permanently freeze a new generative memory bank, then calibrate router."""
        bank_id = len(self.banks)
        x_norm = F.normalize(x_train.float(), dim=-1)
        bank = GenMemoryBank(
            bank_id=bank_id,
            task_name=task_name,
            x_train=x_norm,
            capsules=capsules,
            capsule_keys=capsule_keys,
            cfg=self.cfg,
            seed=self.seed,
        )
        checksum = bank.freeze()
        self.banks.append(bank)

        # Allocate companion lightweight orthogonal discriminative metric head.
        prev_Ps = [F.normalize(h.P.detach().float(), dim=-1).clone() for h in self.metric_heads]
        head = ContrastiveMetricHead(
            bank_id=bank_id,
            hidden_size=self.cfg.hidden_size,
            rank=self.cfg.metric_rank,
            prev_Ps=prev_Ps,
            seed=self.seed,
        )
        self.metric_heads.append(head)

        if not self.verify_all_frozen_banks():
            raise RuntimeError("Frozen bank integrity FAILED after adding new bank!")

        buf_stat = self._update_buffer(x_norm, bank_id)

        sleep_stat: dict[str, Any] = {}
        if run_sleep_cycle and len(self.banks) >= 2:
            sleep_stat = self.run_contrastive_sleep_cycle()

        return {
            "bank_id": bank_id,
            "task_name": task_name,
            "num_capsules": len(capsules),
            "tau_ood": round(float(bank.tau_ood.item()), 4),
            "checksum": checksum[:16],
            "all_frozen_intact": self.verify_all_frozen_banks(),
            "buffer": buf_stat,
            "sleep": sleep_stat,
        }

    def run_contrastive_sleep_cycle(self) -> dict[str, Any]:
        """Calibrate lightweight orthogonal metric heads with Hard-Negative Triplet Margin Loss.

        Training data = 5% surprise-gated episodic buffer + already-stored frozen prototype
        keys K_j from every frozen bank (zero extra raw replay data; all banks stay frozen!).
        """
        num_banks = len(self.banks)
        if num_banks < 2:
            return {}

        # Assemble calibration samples strictly from frozen bank keys + 5% episodic buffer.
        xs_list: list[torch.Tensor] = []
        ys_list: list[torch.Tensor] = []
        for k, bank in enumerate(self.banks):
            uk = bank.unique_keys().detach()
            xs_list.append(uk)
            ys_list.append(torch.full((uk.shape[0],), k, dtype=torch.long))
        if self.buffer_x:
            xs_list.append(torch.cat(self.buffer_x, dim=0))
            ys_list.append(torch.cat(self.buffer_bank_id, dim=0))

        X = F.normalize(torch.cat(xs_list, dim=0), dim=-1)
        Y = torch.cat(ys_list, dim=0)

        # Anchor centering vector strictly from mean of frozen bank centroids (balanced across banks).
        bank_mus = torch.stack([b.mu_norm.detach() for b in self.banks], dim=0)
        self.global_anchor = bank_mus.mean(dim=0).detach().clone()

        # Verify every frozen bank holds zero trainable parameters!
        for b in self.banks:
            for p in b.parameters():
                assert not p.requires_grad, f"Frozen bank {b.bank_id} leaked gradient!"

        params = list(self.metric_heads.parameters())
        base_scores_const = self._compute_phase1_scores(X, exclude_self=True).detach()
        anchor = self.global_anchor
        xc_all = F.normalize(X - anchor.unsqueeze(0), dim=-1).detach()
        kc_list = [
            F.normalize(b.unique_keys().detach() - anchor.unsqueeze(0), dim=-1)
            for b in self.banks
        ]
        excl_masks = [
            (X @ b.unique_keys().detach().T) > 0.9995 for b in self.banks
        ]
        # Precompute balanced per-bank sample weights so small live-taught banks get equal priority.
        bank_counts = torch.bincount(Y, minlength=num_banks).float().clamp(min=1.0)
        sample_weights = (1.0 / bank_counts[Y])
        sample_weights = sample_weights / sample_weights.sum()

        # Deterministic balanced convex ridge initialization (zero bias drift, low seed variance)
        # computed strictly from frozen bank prototype keys + 5% episodic buffer.
        with torch.no_grad():
            n_cal = xc_all.shape[0]
            sw_sqrt = torch.sqrt(sample_weights * float(n_cal)).unsqueeze(1)  # mean weight = 1
            Xw = xc_all * sw_sqrt
            Y_oh = F.one_hot(Y, num_classes=num_banks).float()
            Yw = Y_oh * sw_sqrt
            G = Xw @ Xw.T + 0.10 * torch.eye(n_cal, dtype=torch.float32)
            W_init = torch.linalg.solve(G, Yw).T @ Xw  # (num_banks, d)
            for k, h in enumerate(self.metric_heads):
                h.w.data.copy_(W_init[k])
                h.b.data.zero_()

        # Fresh AdamW strictly over metric heads for orthogonal projection & margin polish.
        opt = torch.optim.AdamW(
            params, lr=0.005, weight_decay=self.cfg.sleep_weight_decay
        )
        n_sleep = min(self.cfg.sleep_epochs, 80)

        # Precompute block-diagonal mask to vectorize pairwise bank Gram orthogonality loss.
        ranks = [h.P.shape[0] for h in self.metric_heads]
        block_ids = torch.cat(
            [torch.full((rk,), k, dtype=torch.long) for k, rk in enumerate(ranks)]
        )
        cross_bank_mask = (block_ids.unsqueeze(1) != block_ids.unsqueeze(0)).float()

        m = self.cfg.contrastive_margin
        final_margin = 0.0
        final_ce = 0.0
        final_ortho = 0.0
        n = X.shape[0]
        arange_n = torch.arange(n)
        neg_mask = F.one_hot(Y, num_classes=num_banks).bool()
        top_m = self.cfg.route_top_m_slots

        for _ in range(n_sleep):
            opt.zero_grad(set_to_none=True)
            P_units = [F.normalize(h.P, dim=-1) for h in self.metric_heads]
            W_all = torch.stack([h.w for h in self.metric_heads], dim=0)  # (K, d)
            B_all = torch.stack([h.b for h in self.metric_heads], dim=0)  # (K,)
            lin_all = xc_all @ W_all.T + B_all.unsqueeze(0)  # (n, K)

            proj_cols = []
            for k in range(num_banks):
                Pu = P_units[k]
                px = F.normalize(xc_all @ Pu.T, dim=-1)
                pk = F.normalize(kc_list[k] @ Pu.T, dim=-1)
                raw_s = (px @ pk.T).masked_fill(excl_masks[k], -1e9)
                k_eff = min(top_m, max(1, pk.shape[0] - 1))
                proj_cols.append(raw_s.topk(k=k_eff, dim=-1).values.mean(dim=-1))
            proj_all = torch.stack(proj_cols, dim=-1)
            scores = base_scores_const + self.cfg.contrastive_weight * (
                0.08 * proj_all + 0.92 * lin_all
            )

            pos_scores = scores[arange_n, Y]
            hardest_neg = scores.masked_fill(neg_mask, -1e9).max(dim=-1).values

            # Balanced Triplet / Hard-Negative Margin Loss: max(0, s_neg - s_pos + m)
            loss_margin = torch.sum(sample_weights * F.relu(hardest_neg - pos_scores + m))
            loss_ce_vec = F.cross_entropy(scores * 12.0, Y, reduction="none")
            loss_ce = torch.sum(sample_weights * loss_ce_vec)

            # Vectorized exact orthogonality penalty across all bank pairs (i > j).
            P_all = torch.cat(P_units, dim=0)
            gram_all = P_all @ P_all.T
            loss_ortho = 0.5 * torch.sum((gram_all * gram_all) * cross_bank_mask)

            # Anchor close to convex optimum while eliminating bias drift across imbalanced banks.
            loss_w_reg = torch.sum((W_all - W_init) ** 2) * 0.10
            loss_b_reg = torch.sum(B_all * B_all) * 10.0
            total_loss = (
                loss_margin
                + 0.25 * loss_ce
                + self.cfg.ortho_lambda * loss_ortho
                + loss_w_reg
                + loss_b_reg
            )
            total_loss.backward()
            opt.step()

            with torch.no_grad():
                for h in self.metric_heads:
                    h.P.data = F.normalize(h.P.data, dim=-1)

            final_margin = float(loss_margin.item())
            final_ce = float(loss_ce.item())
            final_ortho = float(loss_ortho.item())

        # Compute max pairwise orthogonality overlap & calibration accuracy
        max_frob = 0.0
        with torch.no_grad():
            P_units = [F.normalize(h.P.detach(), dim=-1) for h in self.metric_heads]
            for i in range(num_banks):
                for j in range(i):
                    frob = float(torch.linalg.matrix_norm(P_units[i] @ P_units[j].T, ord="fro").item())
                    max_frob = max(max_frob, frob)
            final_scores = self._compute_contrastive_scores(X, base_scores=base_scores_const)
            cal_acc = float((final_scores.argmax(dim=-1) == Y).float().mean().item() * 100.0)
            assert self.verify_all_frozen_banks(), "Frozen bank corrupted during Contrastive Sleep!"

        stat = {
            "num_banks": num_banks,
            "cal_samples": n,
            "final_margin_loss": round(final_margin, 5),
            "final_ce_loss": round(final_ce, 5),
            "final_ortho_loss": round(final_ortho, 6),
            "max_proj_frob": round(max_frob, 6),
            "cal_acc_pct": round(cal_acc, 2),
        }
        self.sleep_logs.append(stat)
        return stat

    @torch.no_grad()
    def route_batch(
        self, x: torch.Tensor, mode: str = "phase2"
    ) -> dict[str, torch.Tensor]:
        """Task-free routing returning scores, top1, top2, margin, ood_flag.

        mode='phase1': Cosine/Mahalanobis baseline routing (no contrastive heads).
        mode='phase2': Contrastive Margin Routing + OOD gate + top-2 margin detection.
        """
        self.eval()
        x_norm = F.normalize(x.float(), dim=-1)
        base_scores = self._compute_phase1_scores(x_norm)
        scores = base_scores if mode == "phase1" else self._compute_contrastive_scores(x_norm, base_scores)
        ood_margins = self._compute_ood_margins(x_norm)
        max_ood_margin = ood_margins.max(dim=-1).values
        is_ood = max_ood_margin < 0.0 if (self.cfg.enable_ood_gate and mode == "phase2") else torch.zeros(x_norm.shape[0], dtype=torch.bool)

        if scores.shape[1] >= 2:
            top2_vals, top2_idx = torch.topk(scores, k=2, dim=-1)
            top1_idx = top2_idx[:, 0]
            top2_second = top2_idx[:, 1]
            margin = top2_vals[:, 0] - top2_vals[:, 1]
        else:
            top1_idx = torch.zeros(x_norm.shape[0], dtype=torch.long)
            top2_second = torch.zeros(x_norm.shape[0], dtype=torch.long)
            margin = torch.full((x_norm.shape[0],), 1.0, dtype=torch.float32)

        is_uncertain = (margin < self.cfg.uncertainty_delta) & (~is_ood) & (scores.shape[1] >= 2)
        return {
            "scores": scores,
            "base_scores": base_scores,
            "top1_bank": top1_idx,
            "top2_bank": top2_second,
            "margin": margin,
            "ood_margins": ood_margins,
            "max_ood_margin": max_ood_margin,
            "is_ood": is_ood,
            "is_uncertain": is_uncertain,
        }

    @torch.no_grad()
    def prepare_generation(
        self, query_text: str, query_emb: torch.Tensor
    ) -> dict[str, Any]:
        """Task-free route + sparse capsule retrieval + token-capped prompt builder."""
        if len(self.banks) == 0:
            return {
                "route_type": "BASE_PASSTHROUGH",
                "selected_banks": [],
                "is_ood": True,
                "is_uncertain": False,
                "margin": 1.0,
                "max_ood_margin": -1.0,
                "capsules": [],
                "user_prompt": query_text,
                "system_prompt": None,
                "injected_tokens": 0,
            }

        x = query_emb.float().view(1, -1)
        r = self.route_batch(x, mode="phase2")
        is_ood = bool(r["is_ood"][0].item())
        is_uncertain = bool(r["is_uncertain"][0].item())
        b1 = int(r["top1_bank"][0].item())
        b2 = int(r["top2_bank"][0].item())
        margin = float(r["margin"][0].item())
        max_ood_m = float(r["max_ood_margin"][0].item())

        if is_ood:
            return {
                "route_type": "BASE_PASSTHROUGH",
                "selected_banks": [],
                "is_ood": True,
                "is_uncertain": False,
                "margin": round(margin, 4),
                "max_ood_margin": round(max_ood_m, 4),
                "capsules": [],
                "user_prompt": query_text,
                "system_prompt": None,
                "injected_tokens": 0,
            }

        selected_caps: list[tuple[int, MemoryCapsule, float]] = []
        if is_uncertain and self.cfg.enable_top2_fallback and len(self.banks) >= 2:
            k1 = max(1, self.cfg.top_k_capsules - 1)
            k2 = max(1, self.cfg.top_k_capsules - k1)
            for cap, sc in self.banks[b1].retrieve_capsules(x[0], top_k=k1):
                selected_caps.append((b1, cap, sc))
            for cap, sc in self.banks[b2].retrieve_capsules(x[0], top_k=k2):
                selected_caps.append((b2, cap, sc))
            selected_banks = [b1, b2]
            route_type = "TOP2_BLEND"
        else:
            for cap, sc in self.banks[b1].retrieve_capsules(x[0], top_k=self.cfg.top_k_capsules):
                selected_caps.append((b1, cap, sc))
            selected_banks = [b1]
            route_type = "TOP1_BANK"

        user_p, sys_p, inj_tok = build_injected_prompt(
            query_text, selected_caps, max_tokens=self.cfg.max_injected_tokens
        )
        return {
            "route_type": route_type,
            "selected_banks": selected_banks,
            "is_ood": False,
            "is_uncertain": is_uncertain,
            "margin": round(margin, 4),
            "max_ood_margin": round(max_ood_m, 4),
            "capsules": [
                {"bank": b, "id": c.capsule_id, "title": c.title, "score": round(sc, 4)}
                for b, c, sc in selected_caps
            ],
            "user_prompt": user_p,
            "system_prompt": sys_p,
            "injected_tokens": inj_tok,
        }

    def verify_all_frozen_banks(self) -> bool:
        return all(b.verify_integrity() for b in self.banks)

    def all_capsules(self) -> list[tuple[int, MemoryCapsule]]:
        out: list[tuple[int, MemoryCapsule]] = []
        for b in self.banks:
            for c in b.capsules:
                out.append((b.bank_id, c))
        return out

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        banks_payload = [
            {
                "bank_id": b.bank_id,
                "task_name": b.task_name,
                "capsules": [c.__dict__ for c in b.capsules],
                "checksum": b._checksum,
                "state_dict": b.state_dict(),
            }
            for b in self.banks
        ]
        heads_payload = [h.state_dict() for h in self.metric_heads]
        torch.save(
            {
                "cfg": self.cfg.__dict__,
                "seed": self.seed,
                "global_anchor": self.global_anchor,
                "banks": banks_payload,
                "metric_heads": heads_payload,
                "buffer_x": self.buffer_x,
                "buffer_bank_id": self.buffer_bank_id,
                "buffer_stats": self.buffer_stats,
                "sleep_logs": self.sleep_logs,
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "GenOSCMS":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = GenOSCMSConfig(**payload["cfg"])
        model = cls(cfg=cfg, seed=payload["seed"])
        model.global_anchor = payload["global_anchor"]
        for bp, hp in zip(payload["banks"], payload["metric_heads"]):
            caps = [MemoryCapsule(**cd) for cd in bp["capsules"]]
            dummy_x = torch.zeros(1, cfg.hidden_size)
            dummy_ck = torch.zeros(max(1, len(caps)), cfg.hidden_size)
            bank = GenMemoryBank(
                bank_id=bp["bank_id"],
                task_name=bp["task_name"],
                x_train=dummy_x,
                capsules=caps,
                capsule_keys=dummy_ck,
                cfg=cfg,
                seed=model.seed,
            )
            bank.load_state_dict(bp["state_dict"])
            bank.freeze()
            if bp["checksum"] and bank._checksum != bp["checksum"]:
                raise RuntimeError(f"Checksum mismatch loading GenMemoryBank {bp['bank_id']}!")
            model.banks.append(bank)

            head = ContrastiveMetricHead(
                bank_id=bp["bank_id"],
                hidden_size=cfg.hidden_size,
                rank=cfg.metric_rank,
                prev_Ps=[],
                seed=model.seed,
            )
            head.load_state_dict(hp)
            model.metric_heads.append(head)
        model.buffer_x = payload["buffer_x"]
        model.buffer_bank_id = payload["buffer_bank_id"]
        model.buffer_stats = payload["buffer_stats"]
        model.sleep_logs = payload["sleep_logs"]
        return model
