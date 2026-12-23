"""Weight-OS-CMS (Phase 3.5, Route 3B): Dual-State Zero-Prompt-Token Continual Learning.

Operates strictly on Spark-X2.6-4B-Q4_K_M.gguf via official llama.cpp b13640:
- Frozen Slow Core: Spark-X2.6-4B-Q4_K_M.gguf base weights remain untouched (0% drift).
  Supports single-server `--pooling none --embd-normalize -1` to extract BOTH
  the unnormalized live step hidden state h_t AND the mean-pooled prompt state h_mean
  in a single forward pass (~4.2 GB RAM, 0 extra prompt tokens).
- Dual-State Conditioning (Solving the </think> Step-0 Branching Bottleneck):
  Each bank's orthogonal low-rank lm_head residual adapter (A_k: r x 2d, B_k: |V_k| x r)
  is conditioned on both centered states:
      z_t = normalize([normalize(h_t_norm - h_mu_k), alpha_mean * normalize(h_mean_norm - m_mu_k)])
  giving step t=0 full uncompressed access to prompt tokens (e.g., POL/SLA/CAP/VX/SDK)
  without injecting a single extra token into the prompt.
- Task-Free Contrastive Margin Router + OOD Gate:
  Balanced convex-ridge init (cw=0.15, tau_ood=LOO_p5-0.05 on h_mean). OOD queries
  route to BASE_PASSTHROUGH with logit_bias=None (raw untouched Spark-X2.6-4B).
- All completed banks are permanently frozen and verified with SHA-256 digests.
"""

from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone import LLAMA_SERVER_EXE, TRACK_B_DIR, current_rss_mb, format_spark_chat_thinking_off


ROOT_DIR = Path(__file__).resolve().parent


@dataclass
class WeightOSCMSConfig:
    hidden_size: int = 2560
    dual_state: bool = True
    use_step_pos: bool = False
    use_pos_readout: bool = True
    max_step_pos: int = 24
    alpha_mean_step0: float = 4.00
    alpha_mean_cont: float = 4.00
    ht_swap_p: float = 0.50
    adapter_rank: int = 32
    adapter_lr: float = 0.025
    adapter_weight_decay: float = 1e-2
    ortho_lambda: float = 8.0
    train_epochs: int = 200
    logit_scale: float = 45.0
    max_active_bias_tokens: int = 32
    # Task-free Contrastive Margin Router (balanced convex ridge tie-breaker)
    route_top_m_slots: int = 3
    var_shrinkage: float = 0.25
    var_eps: float = 1e-4
    w_slot_topk: float = 1.00
    w_cos_proto: float = 0.10
    w_maha: float = 0.15
    contrastive_weight: float = 0.15
    ood_percentile: float = 5.0
    ood_margin_slack: float = 0.05


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _orthogonal_init_A(
    rank: int, in_dim: int, prev_As: list[torch.Tensor], gen: torch.Generator
) -> torch.Tensor:
    raw = torch.randn(rank, in_dim, generator=gen, dtype=torch.float32)
    if prev_As:
        stacked = torch.cat([F.normalize(a.detach().float(), dim=-1) for a in prev_As], dim=0)
        if stacked.shape[0] > 0:
            q, _ = torch.linalg.qr(stacked.T, mode="reduced")
            raw = raw - (raw @ q) @ q.T
    q_new, _ = torch.linalg.qr(raw.T, mode="reduced")
    A = q_new.T.contiguous()
    if A.shape[0] < rank:
        pad = torch.randn(rank - A.shape[0], in_dim, generator=gen)
        A = torch.cat([A, F.normalize(pad, dim=-1)], dim=0)
    return F.normalize(A[:rank], dim=-1).contiguous()


def _build_dual_feature(
    h_t: torch.Tensor,
    h_mu: torch.Tensor,
    h_mean: torch.Tensor | None,
    m_mu: torch.Tensor | None,
    dual_state: bool,
    alpha_step0: float,
    alpha_cont: float,
    is_step0: torch.Tensor | bool | None = None,
) -> torch.Tensor:
    ht_n = F.normalize(h_t.float(), dim=-1)
    ht_c = F.normalize(ht_n - h_mu.unsqueeze(0), dim=-1)
    if not dual_state or h_mean is None or m_mu is None:
        return ht_c
    hm_n = F.normalize(h_mean.float(), dim=-1)
    hm_c = F.normalize(hm_n - m_mu.unsqueeze(0), dim=-1)
    if is_step0 is None:
        alpha = alpha_cont
    elif isinstance(is_step0, bool):
        alpha = alpha_step0 if is_step0 else alpha_cont
    else:
        alpha = torch.where(
            is_step0.bool().view(-1, 1),
            torch.full((ht_c.shape[0], 1), alpha_step0, dtype=torch.float32),
            torch.full((ht_c.shape[0], 1), alpha_cont, dtype=torch.float32),
        )
    return F.normalize(torch.cat([ht_c, alpha * hm_c], dim=-1), dim=-1)


class SparkRawActivationServer:
    """Single-process llama-server b13640 exposing raw pre-lm_head states + logit_bias."""

    def __init__(
        self,
        gguf_path: Path | None = None,
        exe_path: Path = LLAMA_SERVER_EXE,
        n_ctx: int = 1024,
        n_threads: int | None = None,
        pooling: str = "last",
    ) -> None:
        if gguf_path is None:
            matches = [p for p in TRACK_B_DIR.glob("*.gguf") if "Q4_K_M" in p.name]
            if not matches:
                raise FileNotFoundError(f"No Q4_K_M .gguf found in {TRACK_B_DIR}")
            gguf_path = matches[0]
        self.gguf_path = Path(gguf_path)
        self.exe_path = Path(exe_path)
        self.pooling = pooling
        self.model_id = f"bartowski/Spark-X2.6-4B-GGUF ({self.gguf_path.name})"
        if n_threads is None:
            n_threads = max(2, psutil.cpu_count(logical=False) or 4)
        self.n_threads = n_threads
        self.peak_server_rss_mb = 0.0

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = int(s.getsockname()[1])
        self.base_url = f"http://127.0.0.1:{self.port}"

        cmd = [
            str(self.exe_path),
            "-m", str(self.gguf_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(n_ctx),
            "-t", str(n_threads),
            "-tb", str(n_threads),
            "--embeddings",
            "--pooling", pooling,
            "--embd-normalize", "-1",
            "--n-gpu-layers", "0",
            "--no-warmup",
            "-np", "1",
        ]
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        ready = False
        for _ in range(120):
            if self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited rc={self._proc.returncode}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            self.close()
            raise TimeoutError("llama-server did not become healthy within 60s.")

        probe_last, _ = self.dual_hidden_states_raw("probe")
        self.hidden_size = int(probe_last.shape[0])
        eos_res = self.post_json("/tokenize", {"content": "<｜end▁of▁sentence｜>", "parse_special": True})
        self.eos_token_id = int(eos_res["tokens"][-1]) if eos_res.get("tokens") else 1
        self._update_peak_rss()

    def _update_peak_rss(self) -> float:
        if getattr(self, "_proc", None) is not None and self._proc.poll() is None:
            try:
                rss = psutil.Process(self._proc.pid).memory_info().rss / (1024**2)
                self.peak_server_rss_mb = max(self.peak_server_rss_mb, rss)
            except Exception:
                pass
        return self.peak_server_rss_mb

    def total_rss_mb(self) -> float:
        return current_rss_mb() + self._update_peak_rss()

    def post_json(self, endpoint: str, payload: dict[str, Any], timeout: int = 120) -> Any:
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def tokenize(self, text: str, parse_special: bool = False) -> list[int]:
        return [int(t) for t in self.post_json("/tokenize", {"content": text, "parse_special": parse_special})["tokens"]]

    def detokenize(self, token_ids: Sequence[int]) -> str:
        return str(self.post_json("/detokenize", {"tokens": [int(t) for t in token_ids]})["content"])

    def dual_hidden_states_raw(self, raw_prompt: str) -> tuple[np.ndarray, np.ndarray]:
        resp = self.post_json("/embedding", {"content": raw_prompt})
        arr = np.asarray(resp[0]["embedding"], dtype=np.float32)
        self._update_peak_rss()
        if arr.ndim == 2:
            return arr[-1], arr.mean(axis=0)
        return arr, arr

    def dual_hidden_states_ids(self, token_ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        resp = self.post_json("/embedding", {"content": [int(t) for t in token_ids]})
        arr = np.asarray(resp[0]["embedding"], dtype=np.float32)
        self._update_peak_rss()
        if arr.ndim == 2:
            return arr[-1], arr.mean(axis=0)
        return arr, arr

    def hidden_state_prompt_ids(self, token_ids: Sequence[int]) -> np.ndarray:
        last_v, _ = self.dual_hidden_states_ids(token_ids)
        return last_v

    def complete_raw(
        self,
        prompt_text_or_ids: str | Sequence[int],
        max_tokens: int = 128,
        logit_bias: list[list[float]] | None = None,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": prompt_text_or_ids if isinstance(prompt_text_or_ids, str) else [int(t) for t in prompt_text_or_ids],
            "n_predict": max_tokens,
            "temperature": 0.0,
            "cache_prompt": True,
            "return_tokens": True,
        }
        if logit_bias:
            payload["logit_bias"] = logit_bias
        if stop:
            payload["stop"] = stop
        resp = self.post_json("/completion", payload, timeout=180)
        self._update_peak_rss()
        return resp

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._proc = None


class OrthogonalLogitBank(nn.Module):
    """Frozen per-task Dual-State orthogonal lm_head residual adapter + routing stats."""

    def __init__(
        self,
        bank_id: int,
        task_name: str,
        vocab_ids: list[int],
        route_embs: torch.Tensor,
        cfg: WeightOSCMSConfig,
        prev_As: list[torch.Tensor],
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.bank_id = bank_id
        self.task_name = task_name
        self.vocab_ids = [int(v) for v in vocab_ids]
        self.vocab_size = len(self.vocab_ids)
        self.dual_state = cfg.dual_state
        self.use_step_pos = cfg.use_step_pos
        self.use_pos_readout = cfg.use_pos_readout
        self.max_step_pos = cfg.max_step_pos
        self.alpha_mean_step0 = cfg.alpha_mean_step0
        self.alpha_mean_cont = cfg.alpha_mean_cont
        self.logit_scale = cfg.logit_scale
        self.route_top_m_slots = cfg.route_top_m_slots
        self.is_frozen = False
        self._checksum: str | None = None

        in_dim = cfg.hidden_size * (2 if cfg.dual_state else 1)
        gen = torch.Generator(device="cpu").manual_seed(seed + 1301 * (bank_id + 1))
        init_A = _orthogonal_init_A(cfg.adapter_rank, in_dim, prev_As, gen)
        self.A = nn.Parameter(init_A)
        if cfg.use_pos_readout:
            self.B_pos = nn.Parameter(
                torch.zeros(cfg.max_step_pos, cfg.adapter_rank, self.vocab_size, dtype=torch.float32)
            )
            self.b_pos = nn.Parameter(torch.zeros(cfg.max_step_pos, self.vocab_size, dtype=torch.float32))
            self.B = None
            self.bias = None
            self.step_emb = None
        else:
            self.B_pos = None
            self.b_pos = None
            self.B = nn.Parameter(torch.zeros(self.vocab_size, cfg.adapter_rank, dtype=torch.float32))
            self.bias = nn.Parameter(torch.zeros(self.vocab_size, dtype=torch.float32))
            self.step_emb = nn.Parameter(torch.zeros(cfg.max_step_pos, cfg.adapter_rank, dtype=torch.float32))

        x_norm = F.normalize(route_embs.float(), dim=-1)
        self.register_buffer("keys", x_norm)
        mu = x_norm.mean(dim=0)
        self.register_buffer("mu", mu)
        self.register_buffer("mu_norm", F.normalize(mu, dim=0))
        self.register_buffer("h_mu", torch.zeros(cfg.hidden_size, dtype=torch.float32))
        self.register_buffer("m_mu", mu.clone())

        raw_var = x_norm.var(dim=0, unbiased=True) if x_norm.shape[0] > 1 else torch.full((cfg.hidden_size,), 1e-3)
        mean_var = raw_var.mean().clamp(min=cfg.var_eps)
        inv_var = 1.0 / ((1.0 - cfg.var_shrinkage) * raw_var + cfg.var_shrinkage * mean_var + cfg.var_eps)
        self.register_buffer("inv_var", inv_var)
        with torch.no_grad():
            own_d2 = ((x_norm - self.mu.unsqueeze(0)) ** 2 * inv_var.unsqueeze(0)).mean(dim=-1)
            self.register_buffer("own_maha_mean", own_d2.mean().clamp(min=1e-4))
            self.register_buffer("own_maha_std", own_d2.std(unbiased=False).clamp(min=0.05))
            sims = x_norm @ x_norm.T
            if x_norm.shape[0] > 1:
                sims.fill_diagonal_(-1e9)
                k_eff = min(cfg.route_top_m_slots, x_norm.shape[0] - 1)
                loo = sims.topk(k=k_eff, dim=-1).values.mean(dim=-1).cpu().numpy()
                tau_k = float(np.percentile(loo, cfg.ood_percentile)) - cfg.ood_margin_slack
            else:
                tau_k = 0.85
            self.register_buffer("tau_ood", torch.tensor(tau_k, dtype=torch.float32))

    def forward_logits(
        self,
        h_t: torch.Tensor,
        h_mean: torch.Tensor | None = None,
        is_step0: torch.Tensor | bool | None = None,
        step_ids: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        z = _build_dual_feature(
            h_t,
            self.h_mu,
            h_mean,
            self.m_mu,
            self.dual_state,
            self.alpha_mean_step0,
            self.alpha_mean_cont,
            is_step0=is_step0,
        )
        A_unit = F.normalize(self.A, dim=-1)
        h_adap = z @ A_unit.T
        if self.use_pos_readout and self.B_pos is not None and self.b_pos is not None and step_ids is not None:
            if isinstance(step_ids, int):
                pos_idx = torch.full((h_adap.shape[0],), min(step_ids, self.max_step_pos - 1), dtype=torch.long)
            else:
                pos_idx = step_ids.long().clamp(min=0, max=self.max_step_pos - 1)
            return torch.einsum("nr,nrv->nv", h_adap, self.B_pos[pos_idx]) + self.b_pos[pos_idx]
        if self.use_step_pos and self.step_emb is not None and step_ids is not None:
            if isinstance(step_ids, int):
                pos_idx = torch.full((h_adap.shape[0],), min(step_ids, self.max_step_pos - 1), dtype=torch.long)
            else:
                pos_idx = step_ids.long().clamp(min=0, max=self.max_step_pos - 1)
            h_adap = h_adap + self.step_emb[pos_idx]
        return h_adap @ self.B.T + self.bias

    def to_llama_logit_bias(
        self,
        h_t_single: torch.Tensor,
        h_mean_single: torch.Tensor | None = None,
        is_step0: bool = False,
        step_idx: int = 0,
        max_tokens: int = 32,
    ) -> list[list[float]]:
        with torch.no_grad():
            hm = None if h_mean_single is None else h_mean_single.view(1, -1)
            logits = self.forward_logits(
                h_t_single.view(1, -1), hm, is_step0=is_step0, step_ids=step_idx
            ).squeeze(0)
            winner_i = int(logits.argmax().item())
            centered = logits - logits.mean()
            max_abs = centered.abs().max().clamp(min=1e-6)
            scaled = (centered / max_abs) * self.logit_scale
            scaled[winner_i] = self.logit_scale
            if self.vocab_size <= max_tokens:
                return [
                    [int(tid), round(float(val), 3)]
                    for tid, val in zip(self.vocab_ids, scaled.tolist())
                ]
            top_idx = torch.topk(scaled.abs(), k=max_tokens - 1).indices.tolist()
            if winner_i not in top_idx:
                top_idx = [winner_i] + top_idx[: max_tokens - 1]
            return [[int(self.vocab_ids[i]), round(float(scaled[i].item()), 3)] for i in top_idx]

    def routing_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x_norm = F.normalize(x.float(), dim=-1)
        sims = x_norm @ self.keys.T
        k_eff = min(self.route_top_m_slots, self.keys.shape[0])
        cos_slot_topk = sims.topk(k=k_eff, dim=-1).values.mean(dim=-1)
        cos_proto = x_norm @ self.mu_norm
        d2 = ((x_norm - self.mu.unsqueeze(0)) ** 2 * self.inv_var.unsqueeze(0)).mean(dim=-1)
        neg_maha_z = -(d2 - self.own_maha_mean) / self.own_maha_std
        return {
            "cos_slot_topk": cos_slot_topk,
            "cos_proto": cos_proto,
            "neg_maha_z": neg_maha_z,
            "ood_margin": cos_slot_topk - self.tau_ood,
        }

    def state_digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.task_name.encode("utf-8"))
        h.update(str(self.vocab_ids).encode("utf-8"))
        for name, p in sorted(self.named_parameters()):
            h.update(name.encode("utf-8")); h.update(_tensor_sha256(p).encode("utf-8"))
        for name, b in sorted(self.named_buffers()):
            h.update(name.encode("utf-8")); h.update(_tensor_sha256(b).encode("utf-8"))
        return h.hexdigest()

    def freeze(self) -> str:
        for p in self.parameters():
            p.requires_grad = False
        self.is_frozen = True
        self._checksum = self.state_digest()
        return self._checksum

    def verify_integrity(self) -> bool:
        return bool(self.is_frozen and self._checksum is not None and self.state_digest() == self._checksum)


class WeightOSCMS(nn.Module):
    """Task-free Dual-State Zero-Prompt-Token Continual Learning Engine on Spark-X2.6-4B."""

    def __init__(self, cfg: WeightOSCMSConfig, seed: int = 42) -> None:
        super().__init__()
        self.cfg = cfg
        self.seed = seed
        self.banks = nn.ModuleList()
        self.router_W: torch.Tensor | None = None
        self.global_anchor: torch.Tensor | None = None
        self.ortho_logs: list[dict[str, Any]] = []

    def add_and_train_bank(
        self,
        task_name: str,
        route_embs: torch.Tensor,
        step_hidden_states: torch.Tensor,
        step_target_token_ids: torch.Tensor,
        eos_token_id: int,
        step_mean_states: torch.Tensor | None = None,
        step_is_zero: torch.Tensor | None = None,
        step_pos_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        torch.manual_seed(self.seed + len(self.banks) * 19)
        bank_id = len(self.banks)
        vocab_set = sorted(set([int(t) for t in step_target_token_ids.tolist()] + [int(eos_token_id)]))
        tok_to_local = {tid: idx for idx, tid in enumerate(vocab_set)}
        y_local = torch.tensor([tok_to_local[int(t)] for t in step_target_token_ids.tolist()], dtype=torch.long)

        prev_As = [F.normalize(b.A.detach().float(), dim=-1).clone() for b in self.banks]
        bank = OrthogonalLogitBank(
            bank_id=bank_id,
            task_name=task_name,
            vocab_ids=vocab_set,
            route_embs=route_embs,
            cfg=self.cfg,
            prev_As=prev_As,
            seed=self.seed,
        )

        H_n = F.normalize(step_hidden_states.float(), dim=-1)
        M_n = F.normalize(step_mean_states.float(), dim=-1) if step_mean_states is not None else None
        with torch.no_grad():
            bank.h_mu.copy_(H_n.mean(dim=0))
            if M_n is not None:
                bank.m_mu.copy_(M_n.mean(dim=0))

        prev_Q: torch.Tensor | None = None
        if prev_As:
            stacked = torch.cat(prev_As, dim=0)
            prev_Q, _ = torch.linalg.qr(stacked.T, mode="reduced")

        train_params = [bank.A]
        if bank.use_pos_readout and bank.B_pos is not None and bank.b_pos is not None:
            train_params.extend([bank.B_pos, bank.b_pos])
        else:
            train_params.extend([bank.B, bank.bias, bank.step_emb])
        opt = torch.optim.AdamW(
            train_params,
            lr=self.cfg.adapter_lr,
            weight_decay=self.cfg.adapter_weight_decay,
        )
        final_ce = 0.0
        final_ortho = 0.0
        for _ in range(self.cfg.train_epochs):
            opt.zero_grad(set_to_none=True)
            H_in = H_n
            if self.cfg.ht_swap_p > 0.0 and H_n.shape[0] > 1:
                perm = torch.randperm(H_n.shape[0])
                sw = torch.rand(H_n.shape[0], 1) < self.cfg.ht_swap_p
                if step_is_zero is not None:
                    sw = sw & (~step_is_zero.bool().view(-1, 1))
                H_in = torch.where(sw, H_n[perm], H_n)
            logits = bank.forward_logits(H_in, M_n, is_step0=step_is_zero, step_ids=step_pos_ids)
            loss_ce = F.cross_entropy(logits, y_local)
            A_unit = F.normalize(bank.A, dim=-1)
            loss_ortho = torch.zeros((), dtype=torch.float32)
            for pA in prev_As:
                gram = A_unit @ pA.T
                loss_ortho = loss_ortho + torch.sum(gram * gram)
            (loss_ce + self.cfg.ortho_lambda * loss_ortho).backward()
            opt.step()
            with torch.no_grad():
                if prev_Q is not None:
                    bank.A.data = bank.A.data - (bank.A.data @ prev_Q) @ prev_Q.T
                bank.A.data = F.normalize(bank.A.data, dim=-1)
            final_ce = float(loss_ce.item())
            final_ortho = float(loss_ortho.item())

        max_frob = 0.0
        with torch.no_grad():
            Ak = F.normalize(bank.A.float(), dim=-1)
            for pA in prev_As:
                max_frob = max(max_frob, float(torch.linalg.matrix_norm(Ak @ pA.T, ord="fro").item()))
            train_acc = float(
                (
                    bank.forward_logits(H_n, M_n, is_step0=step_is_zero, step_ids=step_pos_ids).argmax(dim=-1)
                    == y_local
                ).float().mean().item()
                * 100.0
            )

        checksum = bank.freeze()
        self.banks.append(bank)
        assert self.verify_all_frozen_banks(), "Frozen bank checksum FAILED!"
        self._calibrate_router()

        stat = {
            "bank_id": bank_id,
            "task_name": task_name,
            "vocab_size": len(vocab_set),
            "dual_state": self.cfg.dual_state,
            "tau_ood": round(float(bank.tau_ood.item()), 4),
            "step_train_acc_pct": round(train_acc, 2),
            "final_ce": round(final_ce, 5),
            "final_ortho_loss": round(final_ortho, 8),
            "max_frob_overlap": round(max_frob, 8),
            "checksum": checksum[:16],
            "all_frozen_intact": self.verify_all_frozen_banks(),
        }
        self.ortho_logs.append(stat)
        return stat

    def _calibrate_router(self) -> None:
        num_banks = len(self.banks)
        if num_banks < 2:
            self.router_W = None
            return
        xs = [b.keys.detach() for b in self.banks]
        ys = [torch.full((b.keys.shape[0],), k, dtype=torch.long) for k, b in enumerate(self.banks)]
        X = F.normalize(torch.cat(xs, dim=0), dim=-1)
        Y = torch.cat(ys, dim=0)
        self.global_anchor = torch.stack([b.mu_norm.detach() for b in self.banks], dim=0).mean(dim=0)
        xc = F.normalize(X - self.global_anchor.unsqueeze(0), dim=-1)
        bc = torch.bincount(Y, minlength=num_banks).float().clamp(min=1.0)
        sw = (1.0 / bc[Y]); sw = sw / sw.sum()
        sw_s = torch.sqrt(sw * float(xc.shape[0])).unsqueeze(1)
        Xw = xc * sw_s
        Yw = F.one_hot(Y, num_classes=num_banks).float() * sw_s
        G = Xw @ Xw.T + 0.10 * torch.eye(xc.shape[0], dtype=torch.float32)
        self.router_W = (torch.linalg.solve(G, Yw).T @ Xw).detach()

    @torch.no_grad()
    def route_prompt(self, route_emb: torch.Tensor) -> dict[str, Any]:
        if len(self.banks) == 0:
            return {"route_type": "BASE_PASSTHROUGH", "bank_id": -1, "max_ood_margin": -1.0}
        x = F.normalize(route_emb.float().view(1, -1), dim=-1)
        base_cols, ood_cols = [], []
        for bank in self.banks:
            f = bank.routing_features(x)
            neg_maha = f["neg_maha_z"].clamp(min=-4.0, max=4.0) / 10.0
            base_cols.append(
                self.cfg.w_slot_topk * f["cos_slot_topk"]
                + self.cfg.w_cos_proto * f["cos_proto"]
                + self.cfg.w_maha * neg_maha
            )
            ood_cols.append(f["ood_margin"])
        scores = torch.stack(base_cols, dim=-1)
        if self.router_W is not None and self.global_anchor is not None:
            xc = F.normalize(x - self.global_anchor.unsqueeze(0), dim=-1)
            scores = scores + self.cfg.contrastive_weight * (xc @ self.router_W.T)
        max_ood = float(torch.stack(ood_cols, dim=-1).max().item())
        if max_ood < 0.0:
            return {"route_type": "BASE_PASSTHROUGH", "bank_id": -1, "max_ood_margin": round(max_ood, 4)}
        best_bank = int(scores.argmax(dim=-1).item())
        return {"route_type": "BANK_ADAPTER", "bank_id": best_bank, "max_ood_margin": round(max_ood, 4)}

    def generate_zero_token(
        self,
        server: SparkRawActivationServer,
        user_query: str,
        max_new_tokens: int = 12,
        base_max_tokens: int = 160,
        precomputed_h0: torch.Tensor | None = None,
        precomputed_hmean: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Task-free Dual-State decoding on Spark-X2.6-4B with ZERO extra prompt tokens."""
        formatted = format_spark_chat_thinking_off(user_query)
        prompt_ids = server.tokenize(formatted, parse_special=True)
        if precomputed_h0 is not None and precomputed_hmean is not None:
            h0 = precomputed_h0.float()
            h_mean = precomputed_hmean.float()
        else:
            h0_np, hm_np = server.dual_hidden_states_ids(prompt_ids)
            h0 = torch.from_numpy(h0_np).float()
            h_mean = torch.from_numpy(hm_np).float()

        route_vec = h_mean if self.cfg.dual_state else h0
        route = self.route_prompt(route_vec)

        t0 = time.perf_counter()
        if route["route_type"] == "BASE_PASSTHROUGH":
            resp = server.complete_raw(
                prompt_ids,
                max_tokens=base_max_tokens,
                logit_bias=None,
                stop=["<｜end▁of▁sentence｜>", "<|User|>"],
            )
            return {
                "text": resp["content"].strip(),
                "route_type": "BASE_PASSTHROUGH",
                "bank_id": -1,
                "max_ood_margin": route["max_ood_margin"],
                "prompt_tokens_evaluated": int(resp.get("tokens_evaluated", len(prompt_ids))),
                "raw_prompt_tokens": len(prompt_ids),
                "extra_prompt_tokens": 0,
                "latency_s": round(time.perf_counter() - t0, 3),
            }

        bank = self.banks[route["bank_id"]]
        cur_ids = list(prompt_ids)
        gen_ids: list[int] = []
        h_cur = h0
        for step in range(max_new_tokens):
            if step > 0:
                h_cur_np = server.hidden_state_prompt_ids(cur_ids)
                h_cur = torch.from_numpy(h_cur_np).float()
            bias = bank.to_llama_logit_bias(
                h_cur,
                h_mean if self.cfg.dual_state else None,
                is_step0=(step == 0),
                step_idx=step,
                max_tokens=self.cfg.max_active_bias_tokens,
            )
            resp = server.complete_raw(cur_ids, max_tokens=1, logit_bias=bias)
            nxt_tokens = resp.get("tokens", [])
            if not nxt_tokens:
                tok_piece = resp.get("content", "")
                if not tok_piece:
                    break
                nxt_tokens = server.tokenize(tok_piece)
            nxt = int(nxt_tokens[0])
            if nxt == server.eos_token_id or nxt in (0, 1):
                break
            gen_ids.append(nxt)
            cur_ids.append(nxt)

        text = server.detokenize(gen_ids).strip() if gen_ids else ""
        return {
            "text": text,
            "route_type": "BANK_ADAPTER",
            "bank_id": route["bank_id"],
            "max_ood_margin": route["max_ood_margin"],
            "prompt_tokens_evaluated": len(prompt_ids),
            "raw_prompt_tokens": len(prompt_ids),
            "extra_prompt_tokens": 0,
            "latency_s": round(time.perf_counter() - t0, 3),
        }

    def verify_all_frozen_banks(self) -> bool:
        return all(b.verify_integrity() for b in self.banks)


class NaiveSharedLogitAdapter(nn.Module):
    """Unprotected shared sequential Dual-State adapter (fair baseline, proves forgetting)."""

    def __init__(self, vocab_ids: list[int], cfg: WeightOSCMSConfig, seed: int = 42) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_ids = [int(v) for v in vocab_ids]
        self.tok_to_local = {tid: i for i, tid in enumerate(self.vocab_ids)}
        self.logit_scale = cfg.logit_scale
        self.dual_state = cfg.dual_state
        self.use_step_pos = cfg.use_step_pos
        self.use_pos_readout = cfg.use_pos_readout
        self.max_step_pos = cfg.max_step_pos
        self.alpha_mean_step0 = cfg.alpha_mean_step0
        self.alpha_mean_cont = cfg.alpha_mean_cont
        self.cfg = cfg

        in_dim = cfg.hidden_size * (2 if cfg.dual_state else 1)
        self.A = nn.Parameter(F.normalize(torch.randn(cfg.adapter_rank, in_dim), dim=-1))
        if cfg.use_pos_readout:
            self.B_pos = nn.Parameter(
                torch.zeros(cfg.max_step_pos, cfg.adapter_rank, len(self.vocab_ids), dtype=torch.float32)
            )
            self.b_pos = nn.Parameter(torch.zeros(cfg.max_step_pos, len(self.vocab_ids), dtype=torch.float32))
            self.B = None
            self.bias = None
            self.step_emb = None
        else:
            self.B_pos = None
            self.b_pos = None
            self.B = nn.Parameter(torch.zeros(len(self.vocab_ids), cfg.adapter_rank))
            self.bias = nn.Parameter(torch.zeros(len(self.vocab_ids)))
            self.step_emb = nn.Parameter(torch.zeros(cfg.max_step_pos, cfg.adapter_rank, dtype=torch.float32))
        self.register_buffer("h_mu", torch.zeros(cfg.hidden_size, dtype=torch.float32))
        self.register_buffer("m_mu", torch.zeros(cfg.hidden_size, dtype=torch.float32))

    def forward_logits(
        self,
        h_t: torch.Tensor,
        h_mean: torch.Tensor | None = None,
        is_step0: torch.Tensor | bool | None = None,
        step_ids: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        z = _build_dual_feature(
            h_t,
            self.h_mu,
            h_mean,
            self.m_mu,
            self.dual_state,
            self.alpha_mean_step0,
            self.alpha_mean_cont,
            is_step0=is_step0,
        )
        h_adap = z @ self.A.T
        if self.use_pos_readout and self.B_pos is not None and self.b_pos is not None and step_ids is not None:
            if isinstance(step_ids, int):
                pos_idx = torch.full((h_adap.shape[0],), min(step_ids, self.max_step_pos - 1), dtype=torch.long)
            else:
                pos_idx = step_ids.long().clamp(min=0, max=self.max_step_pos - 1)
            return torch.einsum("nr,nrv->nv", h_adap, self.B_pos[pos_idx]) + self.b_pos[pos_idx]
        if self.use_step_pos and self.step_emb is not None and step_ids is not None:
            if isinstance(step_ids, int):
                pos_idx = torch.full((h_adap.shape[0],), min(step_ids, self.max_step_pos - 1), dtype=torch.long)
            else:
                pos_idx = step_ids.long().clamp(min=0, max=self.max_step_pos - 1)
            h_adap = h_adap + self.step_emb[pos_idx]
        return h_adap @ self.B.T + self.bias

    def train_task(
        self,
        H: torch.Tensor,
        target_ids: torch.Tensor,
        M: torch.Tensor | None = None,
        step_is_zero: torch.Tensor | None = None,
        step_pos_ids: torch.Tensor | None = None,
    ) -> None:
        y = torch.tensor([self.tok_to_local[int(t)] for t in target_ids.tolist()], dtype=torch.long)
        H_n = F.normalize(H.float(), dim=-1)
        M_n = F.normalize(M.float(), dim=-1) if M is not None else None
        with torch.no_grad():
            self.h_mu.copy_(H_n.mean(dim=0))
            if M_n is not None:
                self.m_mu.copy_(M_n.mean(dim=0))
        opt = torch.optim.AdamW(self.parameters(), lr=self.cfg.adapter_lr, weight_decay=self.cfg.adapter_weight_decay)
        for _ in range(self.cfg.train_epochs):
            opt.zero_grad(set_to_none=True)
            H_in = H_n
            if self.cfg.ht_swap_p > 0.0 and H_n.shape[0] > 1:
                perm = torch.randperm(H_n.shape[0])
                sw = torch.rand(H_n.shape[0], 1) < self.cfg.ht_swap_p
                if step_is_zero is not None:
                    sw = sw & (~step_is_zero.bool().view(-1, 1))
                H_in = torch.where(sw, H_n[perm], H_n)
            loss = F.cross_entropy(
                self.forward_logits(H_in, M_n, is_step0=step_is_zero, step_ids=step_pos_ids), y
            )
            loss.backward()
            opt.step()

    def generate_zero_token(
        self,
        server: SparkRawActivationServer,
        user_query: str,
        max_new_tokens: int = 12,
        precomputed_h0: torch.Tensor | None = None,
        precomputed_hmean: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        formatted = format_spark_chat_thinking_off(user_query)
        prompt_ids = server.tokenize(formatted, parse_special=True)
        if precomputed_h0 is not None and precomputed_hmean is not None:
            h0, h_mean = precomputed_h0.float(), precomputed_hmean.float()
        else:
            h0_np, hm_np = server.dual_hidden_states_ids(prompt_ids)
            h0, h_mean = torch.from_numpy(h0_np).float(), torch.from_numpy(hm_np).float()

        cur_ids = list(prompt_ids)
        gen_ids: list[int] = []
        h_cur = h0
        t0 = time.perf_counter()
        for step in range(max_new_tokens):
            if step > 0:
                h_cur = torch.from_numpy(server.hidden_state_prompt_ids(cur_ids)).float()
            with torch.no_grad():
                hm = h_mean.view(1, -1) if self.dual_state else None
                logits = self.forward_logits(
                    h_cur.view(1, -1), hm, is_step0=(step == 0), step_ids=step
                ).squeeze(0)
                winner_i = int(logits.argmax().item())
                centered = logits - logits.mean()
                scaled = (centered / centered.abs().max().clamp(min=1e-6)) * self.logit_scale
                scaled[winner_i] = self.logit_scale
                top_idx = torch.topk(scaled.abs(), k=min(31, len(self.vocab_ids))).indices.tolist()
                if winner_i not in top_idx:
                    top_idx = [winner_i] + top_idx[:31]
                bias = [[int(self.vocab_ids[i]), round(float(scaled[i].item()), 3)] for i in top_idx]
            resp = server.complete_raw(cur_ids, max_tokens=1, logit_bias=bias)
            nxt_tokens = resp.get("tokens", [])
            if not nxt_tokens:
                tok_piece = resp.get("content", "")
                if not tok_piece:
                    break
                nxt_tokens = server.tokenize(tok_piece)
            nxt = int(nxt_tokens[0])
            if nxt == server.eos_token_id or nxt in (0, 1):
                break
            gen_ids.append(nxt)
            cur_ids.append(nxt)
        return {
            "text": server.detokenize(gen_ids).strip() if gen_ids else "",
            "extra_prompt_tokens": 0,
            "latency_s": round(time.perf_counter() - t0, 3),
        }
