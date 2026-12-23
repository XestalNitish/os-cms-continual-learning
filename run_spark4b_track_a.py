"""Ready-to-run Track A BF16 GPU scaling launcher for XHToken/Spark-X2.6-4B.

Use on hardware with GPU VRAM >= 6 GB (or system RAM >= 10 GB free):
  1. Verifies exact transformers==4.57.1 pin (avoids >=5.0.0 _init_weights bug).
  2. Downloads official BF16 safetensors XHToken/Spark-X2.6-4B (~8.24 GB).
  3. Runs Phase 1 OS-CMS (5-task, 25-class, 3 seeds) and/or Phase 3 Weight-OS-CMS
     with true BF16 last-layer hidden states and native PyTorch lm_head orthogonal LoRA.

Usage:
  python run_spark4b_track_a.py --check-only
  python run_spark4b_track_a.py --phase 1
  python run_spark4b_track_a.py --phase 3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import psutil
import torch
import transformers


ROOT_DIR = Path(__file__).resolve().parent
TRACK_A_DIR = ROOT_DIR / "models" / "spark-x2.6-4b"
DEFAULT_CONFIG = {
    "model_id": "XHToken/Spark-X2.6-4B",
    "required_transformers_version": "4.57.1",
    "torch_dtype": "bfloat16",
    "low_cpu_mem_usage": True,
    "trust_remote_code": True,
    "pooling": "mean",
    "phase1_oscms": {
        "slots_per_bank": 32,
        "top_k_slots": 8,
        "adapter_rank": 32,
        "ortho_lambda": 10.0,
        "sgd_lr": 2.0,
        "adamw_lr": 0.02,
        "sleep_reg": 3.0,
    },
    "phase2_gen_oscms": {
        "top_k_capsules": 3,
        "max_injected_tokens": 250,
        "contrastive_weight": 0.15,
        "contrastive_margin": 0.12,
        "loss_b_reg": 10.0,
        "ood_margin_slack": 0.10,
        "uncertainty_delta": 0.025,
    },
    "phase3_weight_oscms": {
        "target_module": "lm_head",
        "adapter_rank": 32,
        "ortho_lambda": 8.0,
        "adapter_lr": 0.025,
        "train_epochs": 160,
        "extra_prompt_tokens": 0,
        "base_passthrough_gate": True,
    },
}


def verify_environment() -> dict:
    if transformers.__version__ != "4.57.1":
        raise RuntimeError(
            f"Spark-X2.6-4B requires transformers==4.57.1 (found {transformers.__version__})."
        )
    vm = psutil.virtual_memory()
    cuda_ok = torch.cuda.is_available()
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_ok
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    ready = (vm.available / (1024**3) >= 10.0) or (cuda_ok and vram_gb >= 6.0)
    return {
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "available_ram_gb": round(vm.available / (1024**3), 2),
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "track_a_ready": ready,
        "model_downloaded": (TRACK_A_DIR / "model.safetensors.index.json").exists(),
    }


def run_phase3_bf16() -> None:
    """Run native BF16 orthogonal lm_head LoRA continual learning directly on PyTorch tensors."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmark_weight_cl import _grade_base, _grade_exact, build_phase3_tasks
    from backbone import format_spark_chat_thinking_off
    from weight_oscms import WeightOSCMS, WeightOSCMSConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Track A] Loading {TRACK_A_DIR} (BF16) on {device} ...")
    tok = AutoTokenizer.from_pretrained(str(TRACK_A_DIR), trust_remote_code=True)
    lm = AutoModelForCausalLM.from_pretrained(
        str(TRACK_A_DIR),
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)
    lm.eval()
    for p in lm.parameters():
        p.requires_grad = False

    hidden_size = int(lm.config.hidden_size)
    eos_id = int(tok.eos_token_id)
    t0_tests, new_tasks = build_phase3_tasks()

    @torch.no_grad()
    def get_hidden(token_ids: list[int]) -> torch.Tensor:
        inp = torch.tensor([token_ids], device=device)
        out = lm.model(input_ids=inp, use_cache=False)
        return out.last_hidden_state[0, -1, :].float().cpu()

    cfg = WeightOSCMSConfig(hidden_size=hidden_size)
    engine = WeightOSCMS(cfg, seed=42)
    for tk in new_tasks:
        pe_list, sh_list, sy_list = [], [], []
        for item in tk["train"]:
            p_ids = tok(format_spark_chat_thinking_off(item.query), add_special_tokens=False)["input_ids"]
            t_ids = tok(item.target, add_special_tokens=False)["input_ids"] + [eos_id]
            h0 = get_hidden(p_ids)
            pe_list.append(h0)
            cur = list(p_ids)
            for s, tgt in enumerate(t_ids):
                sh_list.append(h0 if s == 0 else get_hidden(cur))
                sy_list.append(int(tgt))
                cur.append(int(tgt))
        stat = engine.add_and_train_bank(
            tk["name"],
            torch.stack(pe_list),
            torch.stack(sh_list),
            torch.tensor(sy_list, dtype=torch.long),
            eos_id,
        )
        print("  Added Track A bank:", stat)

    # Evaluate T0 (OOD Base Passthrough) and T1-T3 (0 extra prompt tokens via lm_head residual)
    t0_ok = 0
    for it in t0_tests:
        p_ids = tok(format_spark_chat_thinking_off(it["q"]), add_special_tokens=False)["input_ids"]
        r = engine.route_prompt(get_hidden(p_ids))
        with torch.no_grad():
            gen = lm.generate(
                input_ids=torch.tensor([p_ids], device=device),
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=eos_id,
            )
        txt = tok.decode(gen[0, len(p_ids):], skip_special_tokens=True).strip()
        if r["route_type"] == "BASE_PASSTHROUGH" and _grade_base(txt, it["spec"]):
            t0_ok += 1
    print(f"[Track A] T0 Base Passthrough + QA/Py: {t0_ok}/{len(t0_tests)}")

    for bi, tk in enumerate(new_tasks):
        hits = 0
        for it in tk["test"]:
            p_ids = tok(format_spark_chat_thinking_off(it.query), add_special_tokens=False)["input_ids"]
            h0 = get_hidden(p_ids)
            r = engine.route_prompt(h0)
            cur = list(p_ids)
            out_ids = []
            bank = engine.banks[r["bank_id"]] if r["bank_id"] >= 0 else None
            for s in range(12):
                hs = h0 if s == 0 else get_hidden(cur)
                with torch.no_grad():
                    logits = lm(input_ids=torch.tensor([cur], device=device), use_cache=False).logits[0, -1, :].float().cpu()
                if bank is not None:
                    delta = bank.forward_logits(hs.view(1, -1)).squeeze(0)
                    for local_i, vid in enumerate(bank.vocab_ids):
                        logits[vid] = logits[vid] + cfg.logit_scale * (delta[local_i] - delta.mean())
                nxt = int(logits.argmax().item())
                if nxt == eos_id:
                    break
                out_ids.append(nxt)
                cur.append(nxt)
            hits += int(_grade_exact(tok.decode(out_ids, skip_special_tokens=True), it.target))
        print(f"[Track A] {tk['name']}: {hits}/{len(tk['test'])} (0 extra prompt tokens)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A BF16 GPU launcher for XHToken/Spark-X2.6-4B.")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--phase", choices=["1", "3"], default="1")
    args = parser.parse_args()

    status = verify_environment()
    print("=== Track A Environment Check ===")
    print(json.dumps(status, indent=2))
    print("\n=== Recommended BF16 Config ===")
    print(json.dumps(DEFAULT_CONFIG, indent=2))

    if args.check_only:
        return
    if not status["track_a_ready"]:
        print(
            "\n[INFO] Insufficient free RAM (<10 GB) / GPU VRAM (<6 GB) for Track A BF16 on this machine. "
            "Use Track B scripts (train_continual.py, benchmark_generative.py, benchmark_weight_cl.py) instead.",
            file=sys.stderr,
        )
        sys.exit(2)
    if not status["model_downloaded"]:
        subprocess.run([sys.executable, str(ROOT_DIR / "download_model.py"), "--track", "A"], check=True)
    if args.phase == "1":
        subprocess.run([sys.executable, str(ROOT_DIR / "train_continual.py"), "--track", "A"], check=True)
    else:
        run_phase3_bf16()


if __name__ == "__main__":
    main()
