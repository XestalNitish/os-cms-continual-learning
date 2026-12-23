"""Evaluation harness and strict quantitative Pass/Fail gates for OS-CMS.

Loads artifacts/results.json produced by train_continual.py, prints:
- Side-by-side comparison table (Zero-Shot Base vs Naive SeqLoRA vs EWC vs OS-CMS)
- Full 5x5 Retention Matrix R_{t,i} (mean across 3 seeds and per-seed)
- Strict per-seed AND 3-seed mean checks for all 4 quantitative gates:
    Gate 1 (Base Retention): Task 0 retention after all 5 tasks >= 98.0% of initial
    Gate 2 (Near-Zero Forgetting): Avg Forgetting across Tasks 0..3 <= 2.0% (target < 1.0%)
    Gate 3 (Backward Transfer): Avg BWT >= -1.5%
    Gate 4 (New-Task Plasticity): Avg final accuracy beats Naive & EWC by >= +10 pp
                                  and beats zero-shot base Spark-X2.6-4B by >= +15 pp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = ROOT_DIR / "artifacts" / "results.json"


def compute_cl_metrics(R: np.ndarray) -> dict[str, float]:
    """Compute continual learning metrics from a 5x5 retention matrix R_{t, i} (in %)."""
    assert R.shape == (5, 5), f"Expected 5x5 retention matrix, got {R.shape}"
    t0_init = float(R[0, 0])
    t0_final = float(R[4, 0])
    t0_retention_pct = 100.0 * t0_final / t0_init if t0_init > 0 else 0.0

    forgetting_per_task = [
        float(np.max(R[i:4, i]) - R[4, i]) for i in range(4)
    ]
    # Also compute full-horizon forgetting max_{t=i..4} R_{t,i} - R_{4,i} (guaranteed >= 0).
    forgetting_nonneg = [
        float(np.max(R[i:5, i]) - R[4, i]) for i in range(4)
    ]
    bwt_per_task = [float(R[4, i] - R[i, i]) for i in range(4)]

    return {
        "avg_final_acc_pct": round(float(np.mean(R[4, :])), 2),
        "t0_init_pct": round(t0_init, 2),
        "t0_final_pct": round(t0_final, 2),
        "t0_retention_pct": round(t0_retention_pct, 2),
        "avg_forgetting_pct": round(float(np.mean(forgetting_nonneg)), 2),
        "avg_forgetting_signed_pct": round(float(np.mean(forgetting_per_task)), 2),
        "avg_bwt_pct": round(float(np.mean(bwt_per_task)), 2),
        "per_task_final_pct": [round(float(v), 2) for v in R[4, :]],
    }


def format_matrix(R: np.ndarray, title: str) -> str:
    lines = [f"### {title}", "", "| After \\ Eval | T0 | T1 | T2 | T3 | T4 | Row Mean |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for t in range(5):
        vals = [f"{R[t, i]:6.2f}%" if i <= t else "   --  " for i in range(5)]
        rm = float(np.mean(R[t, : t + 1]))
        lines.append(f"| After T{t} | " + " | ".join(vals) + f" | {rm:6.2f}% |")
    return "\n".join(lines)


def evaluate_gates(data: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    zs_avg = float(data["zero_shot"]["avg_acc_pct"])
    methods = data["methods"]
    seeds = data["seeds"]

    per_seed_checks: list[dict[str, Any]] = []
    all_pass = True
    for idx, seed in enumerate(seeds):
        os_m = methods["oscms"]["per_seed"][idx]["metrics"]
        nv_m = methods["naive_seqlora"]["per_seed"][idx]["metrics"]
        ew_m = methods["ewc"]["per_seed"][idx]["metrics"]

        g1 = os_m["t0_retention_pct"] >= 98.0
        g2 = os_m["avg_forgetting_pct"] <= 2.0
        g3 = os_m["avg_bwt_pct"] >= -1.5
        gap_naive = os_m["avg_final_acc_pct"] - nv_m["avg_final_acc_pct"]
        gap_ewc = os_m["avg_final_acc_pct"] - ew_m["avg_final_acc_pct"]
        gap_zs = os_m["avg_final_acc_pct"] - zs_avg
        g4 = (gap_naive >= 10.0) and (gap_ewc >= 10.0) and (gap_zs >= 15.0)
        seed_pass = g1 and g2 and g3 and g4
        all_pass = all_pass and seed_pass
        per_seed_checks.append(
            {
                "seed": seed,
                "gate1_t0_ret": {"value": os_m["t0_retention_pct"], "threshold": ">= 98.0%", "pass": g1},
                "gate2_forgetting": {"value": os_m["avg_forgetting_pct"], "threshold": "<= 2.0%", "pass": g2},
                "gate3_bwt": {"value": os_m["avg_bwt_pct"], "threshold": ">= -1.5%", "pass": g3},
                "gate4_plasticity": {
                    "oscms_avg": os_m["avg_final_acc_pct"],
                    "gap_vs_naive": round(gap_naive, 2),
                    "gap_vs_ewc": round(gap_ewc, 2),
                    "gap_vs_zeroshot": round(gap_zs, 2),
                    "pass": g4,
                },
                "all_pass": seed_pass,
            }
        )

    # Mean check
    os_agg = methods["oscms"]["aggregate"]
    nv_agg = methods["naive_seqlora"]["aggregate"]
    ew_agg = methods["ewc"]["aggregate"]
    mg1 = os_agg["t0_retention_mean"] >= 98.0
    mg2 = os_agg["avg_forgetting_mean"] <= 2.0
    mg3 = os_agg["avg_bwt_mean"] >= -1.5
    mg_naive = os_agg["avg_final_acc_mean"] - nv_agg["avg_final_acc_mean"]
    mg_ewc = os_agg["avg_final_acc_mean"] - ew_agg["avg_final_acc_mean"]
    mg_zs = os_agg["avg_final_acc_mean"] - zs_avg
    mg4 = (mg_naive >= 10.0) and (mg_ewc >= 10.0) and (mg_zs >= 15.0)
    mean_pass = mg1 and mg2 and mg3 and mg4
    all_pass = all_pass and mean_pass

    return all_pass, {
        "mean": {
            "gate1_t0_ret": {"value": os_agg["t0_retention_mean"], "threshold": ">= 98.0%", "pass": mg1},
            "gate2_forgetting": {"value": os_agg["avg_forgetting_mean"], "threshold": "<= 2.0%", "pass": mg2},
            "gate3_bwt": {"value": os_agg["avg_bwt_mean"], "threshold": ">= -1.5%", "pass": mg3},
            "gate4_plasticity": {
                "oscms_avg": os_agg["avg_final_acc_mean"],
                "gap_vs_naive": round(mg_naive, 2),
                "gap_vs_ewc": round(mg_ewc, 2),
                "gap_vs_zeroshot": round(mg_zs, 2),
                "pass": mg4,
            },
            "all_pass": mean_pass,
        },
        "per_seed": per_seed_checks,
        "overall_pass": all_pass,
    }


def print_report(data: dict[str, Any]) -> bool:
    zs = data["zero_shot"]
    methods = data["methods"]
    print(f"Model: {data['model_id']} (Track {data['track']})")
    print(f"Seeds: {data['seeds']}")
    print()
    print("### Zero-Shot Base Spark-X2.6-4B (Thinking OFF)")
    print(
        f"Per-task (%): {zs['per_task_acc_pct']} | Mean: {zs['avg_acc_pct']:.2f}%"
    )
    print()

    print("### Side-by-Side Comparison (Mean +/- Std across 3 Seeds)")
    print(
        "| Method | Avg Final Acc | Forgetting (T0-T3) | BWT (T0-T3) | Task 0 Retention | Peak RAM (MB) | Infer (ms/sample) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    print(
        f"| Zero-Shot Base | {zs['avg_acc_pct']:6.2f}% |   --   |   --   |   --   | {zs.get('peak_ram_mb', 0):.0f} | {zs.get('infer_ms_per_sample', 0):.1f} |"
    )
    for key, label in [
        ("naive_seqlora", "Naive SeqLoRA"),
        ("ewc", "EWC (Fisher)"),
        ("oscms", "**OS-CMS (Task-Free)**"),
    ]:
        agg = methods[key]["aggregate"]
        print(
            f"| {label} | {agg['avg_final_acc_mean']:5.2f}% +/- {agg['avg_final_acc_std']:4.2f}% "
            f"| {agg['avg_forgetting_mean']:5.2f}% +/- {agg['avg_forgetting_std']:4.2f}% "
            f"| {agg['avg_bwt_mean']:+6.2f}% +/- {agg['avg_bwt_std']:4.2f}% "
            f"| {agg['t0_retention_mean']:6.2f}% +/- {agg['t0_retention_std']:4.2f}% "
            f"| {agg['peak_ram_mb']:.0f} | {agg['infer_ms_per_sample']:.3f} |"
        )
    print()

    for key, label in [
        ("naive_seqlora", "Naive SeqLoRA — Mean 5x5 Retention Matrix"),
        ("ewc", "EWC — Mean 5x5 Retention Matrix"),
        ("oscms", "OS-CMS (Task-Free) — Mean 5x5 Retention Matrix"),
    ]:
        R = np.asarray(methods[key]["mean_matrix"], dtype=np.float64)
        print(format_matrix(R, label))
        print()

    if "mean_routing_matrix" in methods["oscms"]:
        RR = np.asarray(methods["oscms"]["mean_routing_matrix"], dtype=np.float64)
        print(format_matrix(RR, "OS-CMS — Mean 5x5 Task-Free Bank Routing Accuracy"))
        print()

    all_pass, report = evaluate_gates(data)
    print("### Strict Quantitative Pass/Fail Gates")
    m = report["mean"]
    print(
        f"  [Mean] Gate 1 (Task 0 Ret >= 98.0%): {m['gate1_t0_ret']['value']:.2f}% -> {'PASS' if m['gate1_t0_ret']['pass'] else 'FAIL'}"
    )
    print(
        f"  [Mean] Gate 2 (Forgetting <= 2.0%):  {m['gate2_forgetting']['value']:.2f}% -> {'PASS' if m['gate2_forgetting']['pass'] else 'FAIL'}"
    )
    print(
        f"  [Mean] Gate 3 (BWT >= -1.5%):        {m['gate3_bwt']['value']:+.2f}% -> {'PASS' if m['gate3_bwt']['pass'] else 'FAIL'}"
    )
    gp = m["gate4_plasticity"]
    print(
        f"  [Mean] Gate 4 (Plasticity):          avg={gp['oscms_avg']:.2f}% | "
        f"+{gp['gap_vs_naive']:.2f} pp vs Naive | +{gp['gap_vs_ewc']:.2f} pp vs EWC | "
        f"+{gp['gap_vs_zeroshot']:.2f} pp vs Zero-Shot -> {'PASS' if gp['pass'] else 'FAIL'}"
    )
    print()
    for sc in report["per_seed"]:
        status = "PASS" if sc["all_pass"] else "FAIL"
        g4 = sc["gate4_plasticity"]
        print(
            f"  [Seed {sc['seed']}] {status} | "
            f"G1={sc['gate1_t0_ret']['value']:.2f}% | "
            f"G2={sc['gate2_forgetting']['value']:.2f}% | "
            f"G3={sc['gate3_bwt']['value']:+.2f}% | "
            f"G4 avg={g4['oscms_avg']:.2f}% (+{g4['gap_vs_naive']:.2f} vs Naive, "
            f"+{g4['gap_vs_ewc']:.2f} vs EWC, +{g4['gap_vs_zeroshot']:.2f} vs ZS)"
        )
    print()
    print(f"OVERALL VERDICT: {'ALL GATES PASSED' if all_pass else 'GATES FAILED'}")
    return all_pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OS-CMS benchmark results.")
    parser.add_argument("--results", type=str, default=str(RESULTS_PATH))
    args = parser.parse_args()
    path = Path(args.results)
    if not path.exists():
        print(f"Results file not found: {path}. Run train_continual.py first.", file=sys.stderr)
        sys.exit(2)
    data = json.loads(path.read_text(encoding="utf-8"))
    ok = print_report(data)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
