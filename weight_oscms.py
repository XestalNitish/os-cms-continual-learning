"""Weight-OS-CMS (Phase 3, Route 3B): Zero-Prompt-Token Continual Learning on Spark-X2.6-4B.

Operates strictly on Spark-X2.6-4B-Q4_K_M.gguf via official llama.cpp b13640:
- Frozen Slow Core: Spark-X2.6-4B-Q4_K_M.gguf base weights remain untouched (0% drift).
  Extracts unnormalized real pre-lm_head hidden states (--pooling last --embd-normalize -1).
- Task-Free Contrastive Margin Router + OOD Gate:
  Reuses Phase 2's balanced convex-ridge init (cw=0.15, tau_ood=LOO_p5-0.10, loss_b_reg=10.0)
  directly on Spark-X2.6-4B's prompt hidden state. OOD queries route to BASE_PASSTHROUGH
  with logit_bias={} (raw untouched Spark-X2.6-4B, 0 extra prompt tokens).
- Orthogonal Low-Rank lm_head Residual Banks (Zero Extra Prompt Tokens):
  Each task bank k owns a frozen orthogonal adapter (A_k: r x d, B_k: |V_k| x r) trained
  via teacher-forced autoregressive next-token cross-entropy over Spark-X2.6-4B's real
  token vocabulary with explicit orthogonality regularization:
      L_ortho = lambda_ortho * sum_{j < k} ||A_k A_j^T||_F^2
  At inference, Bank k's residual logits delta_z_s = scale * B_k (A_k h_norm_s) are injected
  directly into llama-server's native POST /completion `logit_bias` step-by-step (n_predict=1,
  cache_prompt=True) -> EXACTLY 0 extra prompt tokens evaluated by Spark-X2.6-4B!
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
    adapter_rank: int = 32
    adapter_lr: float = 0.025
    adapter_weight_decay: float = 1e-2
    ortho_lambda: float = 8.0
    train_epochs: int = 160
    logit_scale: float = 45.0
    max_active_bias_tokens: int = 32
    # Task-free Contrastive Margin Router (reusing Phase 2 winning settings)
    route_top_m_slots: int = 3
    var_shrinkage: float = 0.25
    var_eps: float = 1e-4
    w_slot_topk: float = 1.00
    w_cos_proto: float = 0.10
    w_maha: float = 0.15
    contrastive_weight: float = 0.15
    contrastive_margin: float = 0.12
    router_ortho_lambda: float = 5.0
    sleep_epochs: int = 80
    sleep_lr: float = 0.005
    ood_percentile: float = 5.0
    ood_margin_slack: float = 0.10
    buffer_fraction: float = 0.05


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _orthogonal_init_A(
    rank: int, hidden_size: int, prev_As: list[torch.Tensor], gen: torch.Generator
) -> torch.Tensor:
    raw = torch.randn(rank, hidden_size, generator=gen, dtype=torch.float32)
    if prev_As:
        stacked = torch.cat([F.normalize(a.detach().float(), dim=-1) for a in prev_As], dim=0)
        if stacked.shape[0] > 0:
            q, _ = torch.linalg.qr(stacked.T, mode="reduced")
            raw = raw - (raw @ q) @ q.T
    q_new, _ = torch.linalg.qr(raw.T, mode="reduced")
    A = q_new.T.contiguous()
    if A.shape[0] < rank:
        pad = torch.randn(rank - A.shape[0], hidden_size, generator=gen)
        A = torch.cat([A, F.normalize(pad, dim=-1)], dim=0)
    return F.normalize(A[:rank], dim=-1).contiguous()


class SparkRawActivationServer:
    """Single-process llama-server b13640 exposing unnormalized last hidden states + logit_bias."""

    def __init__(
        self,
        gguf_path: Path | None = None,
        exe_path: Path = LLAMA_SERVER_EXE,
        n_ctx: int = 1024,
        n_threads: int | None = None,
    ) -> None:
        if gguf_path is None:
            matches = [p for p in TRACK_B_DIR.glob("*.gguf") if "Q4_K_M" in p.name]
            if not matches:
                raise FileNotFoundError(f"No Q4_K_M .gguf found in {TRACK_B_DIR}")
            gguf_path = matches[0]
        self.gguf_path = Path(gguf_path)
        self.exe_path = Path(exe_path)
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
            "--pooling", "last",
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

        # Probe hidden dim & EOS id
        probe = self.hidden_state_raw("probe")
        self.hidden_size = int(probe.shape[0])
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

    def hidden_state_raw(self, raw_formatted_prompt: str) -> np.ndarray:
        """Extract unnormalized last-token pre-lm_head hidden state vector (d,)."""
        resp = self.post_json("/embedding", {"content": raw_formatted_prompt})
        arr = np.asarray(resp[0]["embedding"], dtype=np.float32)
        vec = arr[-1] if arr.ndim == 2 else arr
        self._update_peak_rss()
        return vec

    def hidden_state_prompt_ids(self, token_ids: Sequence[int]) -> np.ndarray:
        resp = self.post_json("/embedding", {"content": [int(t) for t in token_ids]})
        arr = np.asarray(resp[0]["embedding"], dtype=np.float32)
        vec = arr[-1] if arr.ndim == 2 else arr
        self._update_peak_rss()
        return vec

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
    """Frozen per-task low-rank orthogonal lm_head residual adapter + routing stats."""

    def __init__(
        self,
        bank_id: int,
        task_name: str,
        vocab_ids: list[int],
        prompt_embs: torch.Tensor,
        cfg: WeightOSCMSConfig,
        prev_As: list[torch.Tensor],
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.bank_id = bank_id
        self.task_name = task_name
        self.vocab_ids = [int(v) for v in vocab_ids]
        self.vocab_size = len(self.vocab_ids)
        self.logit_scale = cfg.logit_scale
        self.route_top_m_slots = cfg.route_top_m_slots
        self.is_frozen = False
        self._checksum: str | None = None

        # Low-rank orthogonal lm_head adapter: delta_z = scale * (B_k @ (A_k @ h_norm))
        gen = torch.Generator(device="cpu").manual_seed(seed + 1301 * (bank_id + 1))
        init_A = _orthogonal_init_A(cfg.adapter_rank, cfg.hidden_size, prev_As, gen)
        self.A = nn.Parameter(init_A)
        self.B = nn.Parameter(torch.zeros(self.vocab_size, cfg.adapter_rank, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(self.vocab_size, dtype=torch.float32))

        # Normalized prompt prototype keys + routing stats (strictly frozen at creation)
        x_norm = F.normalize(prompt_embs.float(), dim=-1)
        self.register_buffer("keys", x_norm)
        mu = x_norm.mean(dim=0)
        self.register_buffer("mu", mu)
        self.register_buffer("mu_norm", F.normalize(mu, dim=0))
        # Bank-local step hidden-state mean (set before training adapter; removes anisotropy).
        self.register_buffer("h_mu", mu.clone())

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
                tau_k = 0.80
            self.register_buffer("tau_ood", torch.tensor(tau_k, dtype=torch.float32))

    def forward_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Compute local residual vocabulary logits using bank-centered hidden states."""
        h_norm = F.normalize(h.float(), dim=-1)
        h_c = F.normalize(h_norm - self.h_mu.unsqueeze(0), dim=-1)
        A_unit = F.normalize(self.A, dim=-1)
        return (h_c @ A_unit.T) @ self.B.T + self.bias

    def to_llama_logit_bias(
        self, h_single: torch.Tensor, max_tokens: int = 32
    ) -> list[list[float]]:
        """Convert Bank k's orthogonal residual logits into llama-server `logit_bias` pairs."""
        with torch.no_grad():
            logits = self.forward_logits(h_single.view(1, -1)).squeeze(0)
            # Push argmax strongly (+logit_scale) and keep competing bank tokens below base prior.
            winner_i = int(logits.argmax().item())
            centered = logits - logits.mean()
            max_abs = centered.abs().max().clamp(min=1e-6)
            scaled = (centered / max_abs) * self.logit_scale
            # Ensure winner token always dominates pretrained prior cleanly (+logit_scale).
            scaled[winner_i] = self.logit_scale
            if self.vocab_size <= max_tokens:
                pairs = [
                    [int(tid), round(float(val), 3)]
                    for tid, val in zip(self.vocab_ids, scaled.tolist())
                ]
            else:
                top_idx = torch.topk(scaled.abs(), k=max_tokens - 1).indices.tolist()
                if winner_i not in top_idx:
                    top_idx = [winner_i] + top_idx[: max_tokens - 1]
                pairs = [[int(self.vocab_ids[i]), round(float(scaled[i].item()), 3)] for i in top_idx]
            return pairs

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
    """Task-free Zero-Prompt-Token Continual Learning Engine on Spark-X2.6-4B."""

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
        prompt_embs: torch.Tensor,
        step_hidden_states: torch.Tensor,
        step_target_token_ids: torch.Tensor,
        eos_token_id: int,
    ) -> dict[str, Any]:
        """Allocate Bank k, train orthogonal lm_head LoRA on frozen Spark-X2.6-4B hidden states."""
        torch.manual_seed(self.seed + len(self.banks) * 19)
        bank_id = len(self.banks)
        # Compact bank output vocabulary = all target tokens in this task + EOS token
        vocab_set = sorted(set([int(t) for t in step_target_token_ids.tolist()] + [int(eos_token_id)]))
        tok_to_local = {tid: idx for idx, tid in enumerate(vocab_set)}
        y_local = torch.tensor([tok_to_local[int(t)] for t in step_target_token_ids.tolist()], dtype=torch.long)

        prev_As = [F.normalize(b.A.detach().float(), dim=-1).clone() for b in self.banks]
        bank = OrthogonalLogitBank(
            bank_id=bank_id,
            task_name=task_name,
            vocab_ids=vocab_set,
            prompt_embs=prompt_embs,
            cfg=self.cfg,
            prev_As=prev_As,
            seed=self.seed,
        )

        # Precompute orthonormal basis Q of span(prev_As) for strict complement orthogonality.
        prev_Q: torch.Tensor | None = None
        if prev_As:
            stacked = torch.cat(prev_As, dim=0)
            prev_Q, _ = torch.linalg.qr(stacked.T, mode="reduced")

        # Fresh AdamW strictly for this bank's orthogonal lm_head adapter.
        opt = torch.optim.AdamW(
            [bank.A, bank.B, bank.bias],
            lr=self.cfg.adapter_lr,
            weight_decay=self.cfg.adapter_weight_decay,
        )
        H = F.normalize(step_hidden_states.float(), dim=-1)
        with torch.no_grad():
            bank.h_mu.copy_(H.mean(dim=0))
        final_ce = 0.0
        final_ortho = 0.0
        for _ in range(self.cfg.train_epochs):
            opt.zero_grad(set_to_none=True)
            logits = bank.forward_logits(H)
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
            train_acc = float((bank.forward_logits(H).argmax(dim=-1) == y_local).float().mean().item() * 100.0)

        checksum = bank.freeze()
        self.banks.append(bank)
        assert self.verify_all_frozen_banks(), "Frozen bank checksum FAILED!"

        # Re-fit balanced convex-ridge contrastive router weights (zero bias drift, 0% bank drift).
        self._calibrate_router()

        stat = {
            "bank_id": bank_id,
            "task_name": task_name,
            "vocab_size": len(vocab_set),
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
    def route_prompt(self, prompt_emb: torch.Tensor) -> dict[str, Any]:
        if len(self.banks) == 0:
            return {"route_type": "BASE_PASSTHROUGH", "bank_id": -1, "max_ood_margin": -1.0}
        x = F.normalize(prompt_emb.float().view(1, -1), dim=-1)
        base_cols = []
        ood_cols = []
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
        ood_margins = torch.stack(ood_cols, dim=-1)
        max_ood = float(ood_margins.max().item())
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
    ) -> dict[str, Any]:
        """Task-free autoregressive generation on Spark-X2.6-4B with ZERO extra prompt tokens."""
        formatted = format_spark_chat_thinking_off(user_query)
        prompt_ids = server.tokenize(formatted, parse_special=True)
        h0 = torch.from_numpy(server.hidden_state_prompt_ids(prompt_ids)).float()
        route = self.route_prompt(h0)

        t0 = time.perf_counter()
        if route["route_type"] == "BASE_PASSTHROUGH":
            # Raw untouched Spark-X2.6-4B (0 extra tokens, no logit_bias, no adapter!)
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
                h_cur = torch.from_numpy(server.hidden_state_prompt_ids(cur_ids)).float()
            bias = bank.to_llama_logit_bias(h_cur, max_tokens=self.cfg.max_active_bias_tokens)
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
    """Unprotected shared sequential low-rank lm_head adapter (proves catastrophic forgetting)."""

    def __init__(self, vocab_ids: list[int], cfg: WeightOSCMSConfig, seed: int = 42) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_ids = [int(v) for v in vocab_ids]
        self.tok_to_local = {tid: i for i, tid in enumerate(self.vocab_ids)}
        self.logit_scale = cfg.logit_scale
        self.A = nn.Parameter(F.normalize(torch.randn(cfg.adapter_rank, cfg.hidden_size), dim=-1))
        self.B = nn.Parameter(torch.zeros(len(self.vocab_ids), cfg.adapter_rank))
        self.bias = nn.Parameter(torch.zeros(len(self.vocab_ids)))
        self.cfg = cfg

    def forward_logits(self, h: torch.Tensor) -> torch.Tensor:
        h_norm = F.normalize(h.float(), dim=-1)
        return (h_norm @ self.A.T) @ self.B.T + self.bias

    def train_task(self, H: torch.Tensor, target_ids: torch.Tensor) -> None:
        y = torch.tensor([self.tok_to_local[int(t)] for t in target_ids.tolist()], dtype=torch.long)
        opt = torch.optim.AdamW(self.parameters(), lr=self.cfg.adapter_lr, weight_decay=self.cfg.adapter_weight_decay)
        H_n = F.normalize(H.float(), dim=-1)
        for _ in range(self.cfg.train_epochs):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.forward_logits(H_n), y)
            loss.backward()
            opt.step()

    def generate_zero_token(
        self, server: SparkRawActivationServer, user_query: str, max_new_tokens: int = 12
    ) -> dict[str, Any]:
        formatted = format_spark_chat_thinking_off(user_query)
        prompt_ids = server.tokenize(formatted, parse_special=True)
        cur_ids = list(prompt_ids)
        gen_ids: list[int] = []
        t0 = time.perf_counter()
        for _ in range(max_new_tokens):
            h_cur = torch.from_numpy(server.hidden_state_prompt_ids(cur_ids)).float()
            with torch.no_grad():
                logits = self.forward_logits(h_cur.view(1, -1)).squeeze(0)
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
