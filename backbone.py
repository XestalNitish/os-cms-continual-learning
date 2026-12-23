"""Unified frozen Spark-X2.6-4B backbone for Track A (BF16) and Track B (GGUF).

Supports:
- Extracting last-layer representations (hidden states / embeddings) under no-grad.
- Thinking-mode-OFF deterministic generation / smoke testing.
- Zero-shot candidate label scoring for Gate 4 evaluation.
- Content-addressed disk caching of frozen embeddings for fast reproducible sweeps.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import psutil


ROOT_DIR = Path(__file__).resolve().parent
TRACK_A_DIR = ROOT_DIR / "models" / "spark-x2.6-4b"
TRACK_B_DIR = ROOT_DIR / "models" / "spark-x2.6-4b-gguf"
LLAMA_SERVER_EXE = ROOT_DIR / "tools" / "llama-cpp" / "llama-server.exe"
CACHE_DIR = ROOT_DIR / "artifacts" / "embedding_cache"


def format_spark_chat_thinking_off(
    user_prompt: str,
    system_prompt: str | None = None,
) -> str:
    """Format a prompt using Spark-X2.6-4B's official chat template with thinking OFF."""
    sys_body = "you are a helpful assistant."
    if system_prompt:
        sys_body = f"{sys_body}\n\n{system_prompt}"
    return (
        "<｜start▁of▁sentence｜><|System|>\n"
        f"{sys_body}<｜end▁of▁sentence｜>"
        "<｜start▁of▁sentence｜><|User|>"
        f"{user_prompt}<｜end▁of▁sentence｜>"
        "<｜start▁of▁sentence｜><|Bot|></think>"
    )


def detect_available_track() -> str:
    """Auto-detect which downloaded Spark-X2.6-4B track is present locally."""
    if (TRACK_A_DIR / "model.safetensors.index.json").exists():
        return "A"
    if any(p for p in TRACK_B_DIR.glob("*.gguf") if "Q4_K_M" in p.name):
        return "B"
    raise FileNotFoundError(
        "No downloaded Spark-X2.6-4B model found. Run `python download_model.py` first."
    )


def current_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**2)


class BaseSparkBackbone:
    track: str
    model_id: str
    hidden_size: int

    def embed_texts(
        self,
        texts: Sequence[str],
        cache_tag: str | None = None,
        show_progress: bool = False,
    ) -> np.ndarray:
        raise NotImplementedError

    def generate_thinking_off(
        self,
        prompt: str,
        max_tokens: int = 48,
        system_prompt: str | None = None,
    ) -> tuple[str, float]:
        raise NotImplementedError

    def score_zero_shot_choices(
        self,
        prompt: str,
        choices: Sequence[str],
        system_prompt: str | None = None,
    ) -> tuple[int, list[float], str]:
        """Return (predicted_idx, scores, raw_output_or_mode) under thinking OFF."""
        raise NotImplementedError

    def close(self) -> None:
        pass


class TransformersSparkBackbone(BaseSparkBackbone):
    """Track A: Official XHToken/Spark-X2.6-4B BF16 safetensors via transformers==4.57.1."""

    def __init__(self, model_dir: Path = TRACK_A_DIR) -> None:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if transformers.__version__ != "4.57.1":
            raise RuntimeError(
                f"Spark-X2.6-4B requires transformers==4.57.1, found {transformers.__version__}."
            )

        self.track = "A"
        self.model_dir = Path(model_dir)
        self.model_id = f"XHToken/Spark-X2.6-4B ({self.model_dir.name})"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir), trust_remote_code=True
        )
        dtype = torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            trust_remote_code=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.hidden_size = int(self.model.config.hidden_size)
        self.model_fingerprint = hashlib.sha256(
            f"A|{self.model_dir}|{self.hidden_size}|mean_v2".encode("utf-8")
        ).hexdigest()[:16]

    def _tokenize_prompt(self, text: str) -> dict[str, Any]:
        import torch

        formatted = format_spark_chat_thinking_off(text)
        enc = self.tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
        return {k: v.to(self.device) for k, v in enc.items()}

    def embed_texts(
        self,
        texts: Sequence[str],
        cache_tag: str | None = None,
        show_progress: bool = False,
    ) -> np.ndarray:
        import torch

        cached = _load_cached_embeddings(self.model_fingerprint, texts, cache_tag)
        if cached is not None:
            return cached

        vecs: list[np.ndarray] = []
        with torch.no_grad():
            for idx, text in enumerate(texts):
                enc = self._tokenize_prompt(text)
                out = self.model.model(**enc, use_cache=False)
                hidden = out.last_hidden_state  # (1, seq_len, hidden_size)
                mean_vec = hidden[0].mean(dim=0).float().cpu().numpy()
                norm = float(np.linalg.norm(mean_vec))
                if norm > 0:
                    mean_vec = mean_vec / norm
                vecs.append(mean_vec)
                if show_progress and (idx + 1) % 25 == 0:
                    print(f"  [Track A] Embedded {idx + 1}/{len(texts)}")
        arr = np.stack(vecs, axis=0).astype(np.float32)
        _save_cached_embeddings(self.model_fingerprint, texts, cache_tag, arr)
        return arr

    def generate_thinking_off(
        self,
        prompt: str,
        max_tokens: int = 48,
        system_prompt: str | None = None,
    ) -> tuple[str, float]:
        import torch

        t0 = time.perf_counter()
        formatted = format_spark_chat_thinking_off(prompt, system_prompt)
        enc = self.tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            gen = self.model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = gen[0, enc["input_ids"].shape[1] :]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text, time.perf_counter() - t0

    def score_zero_shot_choices(
        self,
        prompt: str,
        choices: Sequence[str],
        system_prompt: str | None = None,
    ) -> tuple[int, list[float], str]:
        import torch
        import torch.nn.functional as F

        formatted = format_spark_chat_thinking_off(prompt, system_prompt)
        prefix_ids = self.tokenizer(formatted, add_special_tokens=False)["input_ids"]
        scores: list[float] = []
        with torch.no_grad():
            for choice in choices:
                choice_ids = self.tokenizer(choice, add_special_tokens=False)["input_ids"]
                inp = torch.tensor([prefix_ids + choice_ids], device=self.device)
                logits = self.model(input_ids=inp, use_cache=False).logits[0]
                log_probs = F.log_softmax(logits.float(), dim=-1)
                total = 0.0
                start = len(prefix_ids)
                for offset, tok_id in enumerate(choice_ids):
                    total += float(log_probs[start + offset - 1, tok_id].item())
                scores.append(total / max(1, len(choice_ids)))
        pred = int(np.argmax(scores))
        return pred, scores, "mean_logprob"


class LlamaCppSparkBackbone(BaseSparkBackbone):
    """Track B: bartowski/Spark-X2.6-4B-GGUF Q4_K_M via llama-cpp-python (embedding=True)."""

    def __init__(
        self,
        gguf_path: Path | None = None,
        n_ctx: int = 1024,
        n_threads: int | None = None,
        verbose: bool = False,
    ) -> None:
        from llama_cpp import Llama

        if gguf_path is None:
            matches = [p for p in TRACK_B_DIR.glob("*.gguf") if "Q4_K_M" in p.name]
            if not matches:
                raise FileNotFoundError(f"No Q4_K_M .gguf found in {TRACK_B_DIR}")
            gguf_path = matches[0]

        self.track = "B"
        self.gguf_path = Path(gguf_path)
        self.model_id = f"bartowski/Spark-X2.6-4B-GGUF ({self.gguf_path.name})"
        if n_threads is None:
            n_threads = max(2, psutil.cpu_count(logical=False) or 4)
        self.n_threads = n_threads
        self.n_ctx = n_ctx

        # Use pooling_type=LLAMA_POOLING_TYPE_LAST (3) if supported; fallback cleanly.
        init_kwargs: dict[str, Any] = dict(
            model_path=str(self.gguf_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            n_batch=512,
            embedding=True,
            logits_all=False,
            verbose=verbose,
        )
        try:
            self.llm = Llama(**init_kwargs, pooling_type=3)
            self.pooling_mode = "last"
        except Exception:
            self.llm = Llama(**init_kwargs)
            self.pooling_mode = "default"

        self.hidden_size = int(self.llm.n_embd())
        st = self.gguf_path.stat()
        self.model_fingerprint = hashlib.sha256(
            f"B|{self.gguf_path.name}|{st.st_size}|{self.hidden_size}|{self.pooling_mode}|v1".encode(
                "utf-8"
            )
        ).hexdigest()[:16]

    def _embed_single(self, text: str) -> np.ndarray:
        prompt = format_spark_chat_thinking_off(text)
        res = self.llm.embed(prompt, normalize=False)
        arr = np.asarray(res, dtype=np.float32)
        if arr.ndim == 2:
            # Token-level embeddings returned; extract the final token representation.
            vec = arr[-1]
        else:
            vec = arr
        if vec.shape[0] != self.hidden_size:
            raise RuntimeError(
                f"Unexpected embedding dim {vec.shape[0]} vs n_embd {self.hidden_size}"
            )
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        return vec

    def embed_texts(
        self,
        texts: Sequence[str],
        cache_tag: str | None = None,
        show_progress: bool = False,
    ) -> np.ndarray:
        cached = _load_cached_embeddings(self.model_fingerprint, texts, cache_tag)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        vecs: list[np.ndarray] = []
        for idx, text in enumerate(texts):
            vecs.append(self._embed_single(text))
            if show_progress and ((idx + 1) % 25 == 0 or (idx + 1) == len(texts)):
                elapsed = time.perf_counter() - t0
                rate = (idx + 1) / max(elapsed, 1e-6)
                print(
                    f"  [Track B] Embedded {idx + 1}/{len(texts)} "
                    f"({elapsed:.1f}s elapsed, {rate:.2f} samples/s)"
                )
        arr = np.stack(vecs, axis=0).astype(np.float32)
        _save_cached_embeddings(self.model_fingerprint, texts, cache_tag, arr)
        return arr

    def generate_thinking_off(
        self,
        prompt: str,
        max_tokens: int = 48,
        system_prompt: str | None = None,
    ) -> tuple[str, float]:
        t0 = time.perf_counter()
        formatted = format_spark_chat_thinking_off(prompt, system_prompt)
        out = self.llm.create_completion(
            prompt=formatted,
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            repeat_penalty=1.0,
            stop=["<｜end▁of▁sentence｜>", "<|User|>", "<|System|>"],
        )
        text = out["choices"][0]["text"].strip()
        return text, time.perf_counter() - t0

    def score_zero_shot_choices(
        self,
        prompt: str,
        choices: Sequence[str],
        system_prompt: str | None = None,
    ) -> tuple[int, list[float], str]:
        """Deterministic thinking-OFF zero-shot classification using greedy single-letter output."""
        # Format with explicit letter keys A, B, C, ... so decoding 1-4 tokens is fast & fair.
        letters = [chr(ord("A") + i) for i in range(len(choices))]
        options_block = "\n".join(f"{l}) {c}" for l, c in zip(letters, choices))
        full_prompt = (
            f"{prompt}\n\n"
            f"Options:\n{options_block}\n\n"
            "Respond with ONLY the single option letter (e.g. A)."
        )
        raw, _ = self.generate_thinking_off(
            full_prompt, max_tokens=6, system_prompt=system_prompt
        )
        cleaned = raw.strip().upper()
        pred = -1
        for i, letter in enumerate(letters):
            if cleaned == letter or cleaned.startswith(f"{letter})") or cleaned.startswith(f"{letter}.") or cleaned.startswith(f"{letter} ") or cleaned.startswith(f"{letter}:"):
                pred = i
                break
        if pred == -1:
            # Fallback: check exact label substring match or first valid option letter.
            raw_lower = raw.strip().lower()
            for i, c in enumerate(choices):
                if c.lower() in raw_lower:
                    pred = i
                    break
        if pred == -1:
            for ch in cleaned:
                if ch in letters:
                    pred = letters.index(ch)
                    break
        scores = [1.0 if i == pred else 0.0 for i in range(len(choices))]
        return pred, scores, raw

    def close(self) -> None:
        if hasattr(self, "llm") and self.llm is not None:
            try:
                self.llm.close()
            except Exception:
                pass
            self.llm = None


def _texts_digest(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        b = t.encode("utf-8")
        h.update(len(b).to_bytes(4, "little"))
        h.update(b)
    return h.hexdigest()[:16]


def _cache_path(model_fp: str, texts: Sequence[str], cache_tag: str | None) -> Path | None:
    if not cache_tag:
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = _texts_digest(texts)
    return CACHE_DIR / f"{cache_tag}_{model_fp}_{digest}.npz"


def _load_cached_embeddings(
    model_fp: str, texts: Sequence[str], cache_tag: str | None
) -> np.ndarray | None:
    path = _cache_path(model_fp, texts, cache_tag)
    if path is None or not path.exists():
        return None
    data = np.load(path)
    arr = data["embeddings"].astype(np.float32)
    if arr.shape[0] != len(texts):
        return None
    return arr


def _save_cached_embeddings(
    model_fp: str, texts: Sequence[str], cache_tag: str | None, arr: np.ndarray
) -> None:
    path = _cache_path(model_fp, texts, cache_tag)
    if path is None:
        return
    np.savez_compressed(path, embeddings=arr.astype(np.float32))


class LlamaServerSparkBackbone(BaseSparkBackbone):
    """Track B (preferred on Windows AVX2 CPUs): official llama.cpp b13640 llama-server.

    Avoids the AVX-512 illegal instruction crash (0xc000001d) in prebuilt
    llama-cpp-python Windows wheels while exposing identical frozen embeddings
    (--pooling last) and thinking-OFF deterministic chat completion.
    """

    def __init__(
        self,
        gguf_path: Path | None = None,
        exe_path: Path = LLAMA_SERVER_EXE,
        n_ctx: int = 768,
        n_threads: int | None = None,
        pooling: str = "mean",
    ) -> None:
        if gguf_path is None:
            matches = [p for p in TRACK_B_DIR.glob("*.gguf") if "Q4_K_M" in p.name]
            if not matches:
                raise FileNotFoundError(f"No Q4_K_M .gguf found in {TRACK_B_DIR}")
            gguf_path = matches[0]
        if not Path(exe_path).exists():
            raise FileNotFoundError(f"llama-server binary not found at {exe_path}")

        self.track = "B"
        self.gguf_path = Path(gguf_path)
        self.exe_path = Path(exe_path)
        self.model_id = f"bartowski/Spark-X2.6-4B-GGUF ({self.gguf_path.name})"
        if n_threads is None:
            n_threads = max(2, psutil.cpu_count(logical=False) or 4)
        self.n_threads = n_threads
        self.n_ctx = n_ctx
        self.pooling_mode = pooling
        self.peak_server_rss_mb = 0.0

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = int(s.getsockname()[1])
        self.base_url = f"http://127.0.0.1:{self.port}"

        cmd = [
            str(self.exe_path),
            "-m",
            str(self.gguf_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-c",
            str(n_ctx),
            "-t",
            str(n_threads),
            "-tb",
            str(n_threads),
            "--embeddings",
            "--pooling",
            pooling,
            "--n-gpu-layers",
            "0",
            "--no-warmup",
            "-np",
            "1",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ready = False
        for _ in range(120):
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited prematurely with code {self._proc.returncode}"
                )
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

        self._update_peak_rss()
        # Probe embedding dim once to lock exact hidden size & fingerprint.
        probe = self._embed_batch(["probe"])
        self.hidden_size = int(probe.shape[1])
        st = self.gguf_path.stat()
        self.model_fingerprint = hashlib.sha256(
            f"B-srv|{self.gguf_path.name}|{st.st_size}|{self.hidden_size}|{self.pooling_mode}|v1".encode(
                "utf-8"
            )
        ).hexdigest()[:16]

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

    def _post_json(self, endpoint: str, payload: dict[str, Any], timeout: int = 120) -> Any:
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        # Format with official thinking-OFF chat template? Wait: raw user text inside
        # official chat template matches Track A extraction identically.
        formatted = [format_spark_chat_thinking_off(t) for t in texts]
        resp = self._post_json("/embedding", {"content": formatted})
        vecs: list[np.ndarray] = []
        items = resp if isinstance(resp, list) else [resp]
        for item in items:
            emb = item["embedding"]
            if isinstance(emb[0], list):
                emb = emb[-1]
            v = np.asarray(emb, dtype=np.float32)
            norm = float(np.linalg.norm(v))
            if norm > 0:
                v = v / norm
            vecs.append(v)
        self._update_peak_rss()
        return np.stack(vecs, axis=0)

    def embed_texts(
        self,
        texts: Sequence[str],
        cache_tag: str | None = None,
        show_progress: bool = False,
    ) -> np.ndarray:
        cached = _load_cached_embeddings(self.model_fingerprint, texts, cache_tag)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        chunks: list[np.ndarray] = []
        batch_size = 8
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            chunks.append(self._embed_batch(batch))
            done = min(start + batch_size, len(texts))
            if show_progress and (done % 40 == 0 or done == len(texts)):
                elapsed = time.perf_counter() - t0
                rate = done / max(elapsed, 1e-6)
                print(
                    f"  [Track B llama-server] Embedded {done}/{len(texts)} "
                    f"({elapsed:.1f}s elapsed, {rate:.2f} samples/s, RSS={self.total_rss_mb():.0f} MB)"
                )
        arr = np.concatenate(chunks, axis=0).astype(np.float32)
        _save_cached_embeddings(self.model_fingerprint, texts, cache_tag, arr)
        return arr

    def generate_thinking_off(
        self,
        prompt: str,
        max_tokens: int = 48,
        system_prompt: str | None = None,
    ) -> tuple[str, float]:
        t0 = time.perf_counter()
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": "spark-x2.6-4b",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = self._post_json("/v1/chat/completions", payload)
        self._update_peak_rss()
        text = resp["choices"][0]["message"]["content"].strip()
        return text, time.perf_counter() - t0

    def score_zero_shot_choices(
        self,
        prompt: str,
        choices: Sequence[str],
        system_prompt: str | None = None,
    ) -> tuple[int, list[float], str]:
        """Deterministic thinking-OFF zero-shot classification using single-letter output."""
        letters = [chr(ord("A") + i) for i in range(len(choices))]
        options_block = "\n".join(f"{l}) {c}" for l, c in zip(letters, choices))
        full_prompt = (
            f"{prompt}\n\n"
            f"Options:\n{options_block}\n\n"
            "Respond with ONLY the single option letter (e.g. A)."
        )
        raw, _ = self.generate_thinking_off(
            full_prompt, max_tokens=6, system_prompt=system_prompt
        )
        cleaned = raw.strip().upper()
        pred = -1
        for i, letter in enumerate(letters):
            if (
                cleaned == letter
                or cleaned.startswith(f"{letter})")
                or cleaned.startswith(f"{letter}.")
                or cleaned.startswith(f"{letter} ")
                or cleaned.startswith(f"{letter}:")
            ):
                pred = i
                break
        if pred == -1:
            raw_lower = raw.strip().lower()
            for i, c in enumerate(choices):
                lbl = c.split(" ")[0].lower()
                if lbl in raw_lower:
                    pred = i
                    break
        if pred == -1:
            for ch in cleaned:
                if ch in letters:
                    pred = letters.index(ch)
                    break
        scores = [1.0 if i == pred else 0.0 for i in range(len(choices))]
        return pred, scores, raw

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._proc = None


def load_backbone(track: str = "auto", use_llama_cpp_python: bool = False, **kwargs: Any) -> BaseSparkBackbone:
    chosen = detect_available_track() if track == "auto" else track.upper()
    if chosen == "A":
        return TransformersSparkBackbone(**kwargs)
    if chosen == "B":
        if not use_llama_cpp_python and LLAMA_SERVER_EXE.exists():
            return LlamaServerSparkBackbone(**kwargs)
        return LlamaCppSparkBackbone(**kwargs)
    raise ValueError(f"Unknown track: {track}")
