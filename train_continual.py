"""Sequential 5-task continual learning experiment runner for Spark-X2.6-4B.

Evaluates across 3 seeds (42, 123, 999):
  - Zero-Shot Base Spark-X2.6-4B (real thinking-OFF inference on test set)
  - Baseline 1: Naive Sequential Fine-Tuning / SeqLoRA
  - Baseline 2: EWC (Elastic Weight Consolidation, cumulative diagonal Fisher)
  - Proposed: OS-CMS (Orthogonal Sparse Continuum Memory System, 100% task-free)

Also saves artifacts/results.json and artifacts/oscms_checkpoint.pt for demo_cli.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from backbone import BaseSparkBackbone, current_rss_mb, load_backbone
from baselines import (
    BaselineConfig,
    EWCState,
    SharedSeqLoRANet,
    evaluate_zero_shot_base,
    train_ewc_task,
    train_naive_seqlora_task,
)
from benchmark_data import TaskSpec, audit_benchmark, load_benchmark_tasks
from eval_benchmark import compute_cl_metrics, print_report
from oscms_engine import OSCMSConfig, OSCMSModel


ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RESULTS_PATH = ARTIFACTS_DIR / "results.json"
CHECKPOINT_PATH = ARTIFACTS_DIR / "oscms_checkpoint.pt"
ZEROSHOT_CACHE_PATH = ARTIFACTS_DIR / "zeroshot_cache.json"
SEEDS = [42, 123, 999]


def _benchmark_digest(tasks: list[TaskSpec]) -> str:
    h = hashlib.sha256()
    for t in tasks:
        h.update(t.name.encode("utf-8"))
        for ld in t.label_descriptions:
            h.update(ld.encode("utf-8"))
        for ex in t.train + t.test:
            h.update(f"{ex.global_label}:{ex.text}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def _measure_embedding_geometry(train_embs: list[np.ndarray]) -> dict[str, float]:
    """Measure raw cosine anisotropy and intra- vs inter-task separation."""
    all_e = np.concatenate(train_embs, axis=0)
    mean_norm = float(np.linalg.norm(all_e.mean(axis=0)))
    intra: list[float] = []
    inter: list[float] = []
    for i in range(len(train_embs)):
        ei = train_embs[i]
        sim_ii = ei @ ei.T
        mask = ~np.eye(ei.shape[0], dtype=bool)
        intra.append(float(sim_ii[mask].mean()))
        for j in range(i + 1, len(train_embs)):
            inter.append(float((ei @ train_embs[j].T).mean()))
    return {
        "global_mean_norm": round(mean_norm, 4),
        "intra_task_mean_cosine": round(float(np.mean(intra)), 4),
        "inter_task_mean_cosine": round(float(np.mean(inter)), 4),
        "raw_cosine_margin": round(float(np.mean(intra) - np.mean(inter)), 4),
    }


def _extract_all_embeddings(
    backbone: BaseSparkBackbone, tasks: list[TaskSpec]
) -> tuple[list[dict[str, torch.Tensor]], float]:
    print("=== Extracting Frozen Spark-X2.6-4B Embeddings ===")
    t0 = time.perf_counter()
    data: list[dict[str, torch.Tensor]] = []
    for task in tasks:
        tr_texts = [e.text for e in task.train]
        te_texts = [e.text for e in task.test]
        tr_arr = backbone.embed_texts(
            tr_texts, cache_tag=f"mean_task{task.task_id}_train", show_progress=True
        )
        te_arr = backbone.embed_texts(
            te_texts, cache_tag=f"mean_task{task.task_id}_test", show_progress=True
        )
        data.append(
            {
                "x_train": torch.from_numpy(tr_arr).float(),
                "y_train_local": torch.tensor([e.local_label for e in task.train], dtype=torch.long),
                "y_train_global": torch.tensor([e.global_label for e in task.train], dtype=torch.long),
                "x_test": torch.from_numpy(te_arr).float(),
                "y_test_local": torch.tensor([e.local_label for e in task.test], dtype=torch.long),
                "y_test_global": torch.tensor([e.global_label for e in task.test], dtype=torch.long),
            }
        )
    elapsed = time.perf_counter() - t0
    print(f"All 5 tasks embedded/loaded in {elapsed:.2f}s.")
    return data, elapsed


def _get_or_run_zeroshot(
    backbone: BaseSparkBackbone,
    tasks: list[TaskSpec],
    bench_digest: str,
    force: bool = False,
) -> dict[str, Any]:
    cache_key = f"{backbone.model_fingerprint}_{bench_digest}"
    if not force and ZEROSHOT_CACHE_PATH.exists():
        cached = json.loads(ZEROSHOT_CACHE_PATH.read_text(encoding="utf-8"))
        if cached.get("cache_key") == cache_key:
            print(
                f"Loaded cached Zero-Shot Base result: avg={cached['result']['avg_acc_pct']:.2f}% "
                f"per_task={cached['result']['per_task_acc_pct']}"
            )
            return cached["result"]

    print("=== Evaluating Zero-Shot Base Spark-X2.6-4B (Thinking OFF) ===")
    t0 = time.perf_counter()
    res = evaluate_zero_shot_base(backbone, tasks, show_progress=True)
    elapsed = time.perf_counter() - t0
    total_test = sum(len(t.test) for t in tasks)
    res["infer_ms_per_sample"] = round(1000.0 * elapsed / max(1, total_test), 2)
    res["peak_ram_mb"] = round(
        backbone.total_rss_mb() if hasattr(backbone, "total_rss_mb") else current_rss_mb(), 1
    )
    res["elapsed_s"] = round(elapsed, 2)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ZEROSHOT_CACHE_PATH.write_text(
        json.dumps({"cache_key": cache_key, "result": res}, indent=2),
        encoding="utf-8",
    )
    return res


def _run_naive_seed(
    task_data: list[dict[str, torch.Tensor]],
    cfg: BaselineConfig,
    seed: int,
    backbone_rss_mb: float,
) -> dict[str, Any]:
    model = SharedSeqLoRANet(cfg, seed=seed)
    R = np.zeros((5, 5), dtype=np.float64)
    train_logs = []
    infer_times = []
    peak_rss = current_rss_mb()

    for t in range(5):
        log = train_naive_seqlora_task(
            model, task_data[t]["x_train"], task_data[t]["y_train_global"], cfg, seed, t
        )
        train_logs.append(log)
        seen_classes = (t + 1) * 5
        for i in range(t + 1):
            xt = task_data[i]["x_test"]
            yt = task_data[i]["y_test_global"]
            t0 = time.perf_counter()
            preds = model.predict(xt, seen_classes=seen_classes)
            infer_times.append((time.perf_counter() - t0, xt.shape[0]))
            R[t, i] = float((preds == yt).float().mean().item() * 100.0)
        peak_rss = max(peak_rss, current_rss_mb())

    total_t = sum(dt for dt, _ in infer_times)
    total_n = sum(n for _, n in infer_times)
    return {
        "seed": seed,
        "matrix": R.round(2).tolist(),
        "metrics": compute_cl_metrics(R),
        "train_logs": train_logs,
        "peak_ram_mb": round(max(peak_rss, backbone_rss_mb), 1),
        "infer_ms_per_sample": round(1000.0 * total_t / max(1, total_n), 4),
    }


def _run_ewc_seed(
    task_data: list[dict[str, torch.Tensor]],
    cfg: BaselineConfig,
    seed: int,
    backbone_rss_mb: float,
) -> dict[str, Any]:
    model = SharedSeqLoRANet(cfg, seed=seed)
    ewc = EWCState()
    R = np.zeros((5, 5), dtype=np.float64)
    train_logs = []
    infer_times = []
    peak_rss = current_rss_mb()

    for t in range(5):
        log = train_ewc_task(
            model, ewc, task_data[t]["x_train"], task_data[t]["y_train_global"], cfg, seed, t
        )
        train_logs.append(log)
        seen_classes = (t + 1) * 5
        for i in range(t + 1):
            xt = task_data[i]["x_test"]
            yt = task_data[i]["y_test_global"]
            t0 = time.perf_counter()
            preds = model.predict(xt, seen_classes=seen_classes)
            infer_times.append((time.perf_counter() - t0, xt.shape[0]))
            R[t, i] = float((preds == yt).float().mean().item() * 100.0)
        peak_rss = max(peak_rss, current_rss_mb())

    total_t = sum(dt for dt, _ in infer_times)
    total_n = sum(n for _, n in infer_times)
    return {
        "seed": seed,
        "matrix": R.round(2).tolist(),
        "metrics": compute_cl_metrics(R),
        "train_logs": train_logs,
        "peak_ram_mb": round(max(peak_rss, backbone_rss_mb), 1),
        "infer_ms_per_sample": round(1000.0 * total_t / max(1, total_n), 4),
    }


def _run_oscms_seed(
    tasks: list[TaskSpec],
    task_data: list[dict[str, torch.Tensor]],
    cfg: OSCMSConfig,
    seed: int,
    backbone_rss_mb: float,
    save_ckpt: bool = False,
) -> dict[str, Any]:
    model = OSCMSModel(cfg, seed=seed)
    R = np.zeros((5, 5), dtype=np.float64)
    RR = np.zeros((5, 5), dtype=np.float64)  # Task-free routing accuracy matrix
    task_logs = []
    infer_times = []
    peak_rss = current_rss_mb()

    for t in range(5):
        spec = tasks[t]
        class_ids = [spec.global_offset + c for c in range(len(spec.label_names))]
        log = model.add_and_train_task(
            x_train=task_data[t]["x_train"],
            y_local=task_data[t]["y_train_local"],
            y_global=task_data[t]["y_train_global"],
            class_ids=class_ids,
            label_names=list(spec.label_names),
            run_sleep_cycle=True,
        )
        task_logs.append(log)

        # Strictly task-free evaluation across ALL seen tasks (no task ID passed!).
        for i in range(t + 1):
            xt = task_data[i]["x_test"]
            yt = task_data[i]["y_test_global"]
            t0 = time.perf_counter()
            out = model.predict(xt)
            infer_times.append((time.perf_counter() - t0, xt.shape[0]))
            preds = out["pred_global"]
            pred_banks = out["pred_bank"]
            R[t, i] = float((preds == yt).float().mean().item() * 100.0)
            RR[t, i] = float((pred_banks == i).float().mean().item() * 100.0)
        peak_rss = max(peak_rss, current_rss_mb())

    assert model.verify_all_frozen_banks(), "Final frozen bank integrity verification failed!"
    if save_ckpt:
        model.save_checkpoint(CHECKPOINT_PATH)

    total_t = sum(dt for dt, _ in infer_times)
    total_n = sum(n for _, n in infer_times)
    return {
        "seed": seed,
        "matrix": R.round(2).tolist(),
        "routing_matrix": RR.round(2).tolist(),
        "metrics": compute_cl_metrics(R),
        "task_logs": task_logs,
        "ortho_logs": model.ortho_logs,
        "sleep_logs": model.sleep_logs,
        "buffer_total_samples": model.buffer.total_samples(),
        "all_frozen_intact": model.verify_all_frozen_banks(),
        "peak_ram_mb": round(max(peak_rss, backbone_rss_mb), 1),
        "infer_ms_per_sample": round(1000.0 * total_t / max(1, total_n), 4),
    }


def _aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    mats = np.stack([np.asarray(r["matrix"], dtype=np.float64) for r in runs], axis=0)
    avg_acc = [r["metrics"]["avg_final_acc_pct"] for r in runs]
    forg = [r["metrics"]["avg_forgetting_pct"] for r in runs]
    bwt = [r["metrics"]["avg_bwt_pct"] for r in runs]
    t0r = [r["metrics"]["t0_retention_pct"] for r in runs]
    agg: dict[str, Any] = {
        "mean_matrix": mats.mean(axis=0).round(2).tolist(),
        "aggregate": {
            "avg_final_acc_mean": round(float(np.mean(avg_acc)), 2),
            "avg_final_acc_std": round(float(np.std(avg_acc)), 2),
            "avg_forgetting_mean": round(float(np.mean(forg)), 2),
            "avg_forgetting_std": round(float(np.std(forg)), 2),
            "avg_bwt_mean": round(float(np.mean(bwt)), 2),
            "avg_bwt_std": round(float(np.std(bwt)), 2),
            "t0_retention_mean": round(float(np.mean(t0r)), 2),
            "t0_retention_std": round(float(np.std(t0r)), 2),
            "peak_ram_mb": round(float(max(r["peak_ram_mb"] for r in runs)), 1),
            "infer_ms_per_sample": round(
                float(np.mean([r["infer_ms_per_sample"] for r in runs])), 4
            ),
        },
        "per_seed": runs,
    }
    if "routing_matrix" in runs[0]:
        rmats = np.stack(
            [np.asarray(r["routing_matrix"], dtype=np.float64) for r in runs], axis=0
        )
        agg["mean_routing_matrix"] = rmats.mean(axis=0).round(2).tolist()
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-task continual learning benchmark.")
    parser.add_argument("--track", choices=["auto", "A", "B"], default="auto")
    parser.add_argument("--force-zeroshot", action="store_true")
    parser.add_argument("--ewc-lambda", type=float, default=5000.0)
    parser.add_argument("--ortho-lambda", type=float, default=10.0)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--route-temp", type=float, default=0.04)
    parser.add_argument("--var-shrinkage", type=float, default=0.25)
    parser.add_argument("--w-cos-proto", type=float, default=0.10)
    parser.add_argument("--w-cos-centroid", type=float, default=0.10)
    parser.add_argument("--w-maha", type=float, default=0.15)
    parser.add_argument("--w-slot-topk", type=float, default=1.00)
    parser.add_argument("--sleep-reg", type=float, default=3.0)
    parser.add_argument("--skip-backbone-if-cached", action="store_true")
    args = parser.parse_args()

    tasks = load_benchmark_tasks()
    audit = audit_benchmark(tasks)
    bench_digest = _benchmark_digest(tasks)
    print("Benchmark audit:", audit)

    backbone = load_backbone(args.track)
    try:
        model_id = backbone.model_id
        track = backbone.track
        hidden_size = backbone.hidden_size
        task_data, emb_time_s = _extract_all_embeddings(backbone, tasks)
        zero_shot = _get_or_run_zeroshot(
            backbone, tasks, bench_digest, force=args.force_zeroshot
        )
        backbone_rss = (
            backbone.total_rss_mb() if hasattr(backbone, "total_rss_mb") else current_rss_mb()
        )
    finally:
        backbone.close()

    geom = _measure_embedding_geometry([d["x_train"].numpy() for d in task_data])
    print("Frozen embedding geometry:", geom)

    base_cfg = BaselineConfig(
        hidden_size=hidden_size,
        total_classes=audit["total_classes"],
        ewc_lambda=args.ewc_lambda,
    )
    oscms_cfg = OSCMSConfig(
        hidden_size=hidden_size,
        slots_per_bank=args.slots,
        top_k_slots=args.top_k,
        adapter_rank=args.rank,
        ortho_lambda=args.ortho_lambda,
        route_temperature=args.route_temp,
        var_shrinkage=args.var_shrinkage,
        w_cos_proto=args.w_cos_proto,
        w_cos_centroid=args.w_cos_centroid,
        w_maha=args.w_maha,
        w_slot_topk=args.w_slot_topk,
        sleep_reg=args.sleep_reg,
    )

    print(f"\n=== Running 3-Seed Continual Experiments ({SEEDS}) ===")
    naive_runs = [_run_naive_seed(task_data, base_cfg, s, backbone_rss) for s in SEEDS]
    ewc_runs = [_run_ewc_seed(task_data, base_cfg, s, backbone_rss) for s in SEEDS]
    oscms_runs = [
        _run_oscms_seed(tasks, task_data, oscms_cfg, s, backbone_rss, save_ckpt=(s == SEEDS[0]))
        for s in SEEDS
    ]

    results = {
        "model_id": model_id,
        "track": track,
        "hidden_size": hidden_size,
        "seeds": SEEDS,
        "benchmark_audit": audit,
        "embedding_geometry": geom,
        "embedding_extract_elapsed_s": round(emb_time_s, 2),
        "baseline_config": base_cfg.__dict__,
        "oscms_config": oscms_cfg.__dict__,
        "zero_shot": zero_shot,
        "methods": {
            "naive_seqlora": _aggregate(naive_runs),
            "ewc": _aggregate(ewc_runs),
            "oscms": _aggregate(oscms_runs),
        },
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {RESULTS_PATH}")
    print(f"Saved OS-CMS checkpoint (seed={SEEDS[0]}) to {CHECKPOINT_PATH}\n")

    passed = print_report(results)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
