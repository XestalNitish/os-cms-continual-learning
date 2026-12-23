"""Generate publication-grade 300-DPI charts for OS-CMS (Phases 1, 2, and 3).

Reads:
  - artifacts/results.json             -> assets/phase1_forgetting_comparison.png
  - results_phase2_gen.json            -> assets/phase2_generative_efficiency.png
  - results_phase2_overlap.json        -> assets/phase2_overlap_stress_test.png
  - results_phase3_weight_cl.json (opt)-> assets/phase3_weight_cl.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "assets"

# Cohesive publication-grade palette (colorblind-friendly)
C_ZERO = "#64748B"     # Slate gray
C_NAIVE = "#DC2626"    # Crimson red
C_EWC = "#D97706"      # Amber orange
C_FLAT = "#7C3AED"     # Deep violet
C_P1 = "#2563EB"       # Royal blue
C_OSCMS = "#059669"    # Emerald green
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.grid(axis=grid_axis, color=C_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=C_TEXT, labelsize=9.5)


def make_phase1_chart() -> None:
    path = ROOT_DIR / "artifacts" / "results.json"
    if not path.exists():
        print(f"Skipping Phase 1 chart (missing {path})")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    zs_avg = float(data["zero_shot"]["avg_acc_pct"])
    m = data["methods"]

    labels = ["Zero-Shot Base\n(Thinking OFF)", "Naive SeqLoRA", "EWC\n(Fisher λ=5000)", "OS-CMS\n(Task-Free)"]
    avg_acc = [
        zs_avg,
        m["naive_seqlora"]["aggregate"]["avg_final_acc_mean"],
        m["ewc"]["aggregate"]["avg_final_acc_mean"],
        m["oscms"]["aggregate"]["avg_final_acc_mean"],
    ]
    acc_std = [
        0.0,
        m["naive_seqlora"]["aggregate"]["avg_final_acc_std"],
        m["ewc"]["aggregate"]["avg_final_acc_std"],
        m["oscms"]["aggregate"]["avg_final_acc_std"],
    ]
    forgetting = [
        0.0,
        m["naive_seqlora"]["aggregate"]["avg_forgetting_mean"],
        m["ewc"]["aggregate"]["avg_forgetting_mean"],
        m["oscms"]["aggregate"]["avg_forgetting_mean"],
    ]
    forg_std = [
        0.0,
        m["naive_seqlora"]["aggregate"]["avg_forgetting_std"],
        m["ewc"]["aggregate"]["avg_forgetting_std"],
        m["oscms"]["aggregate"]["avg_forgetting_std"],
    ]
    colors = [C_ZERO, C_NAIVE, C_EWC, C_OSCMS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")
    x = np.arange(len(labels))

    bars1 = ax1.bar(x, avg_acc, width=0.58, color=colors, yerr=acc_std, capsize=4, edgecolor="#1E293B", linewidth=0.6, zorder=3)
    ax1.set_title("Final Average Accuracy (5 Tasks, 25 Classes)", fontsize=11.5, fontweight="bold", color=C_TEXT, pad=12)
    ax1.set_ylabel("Accuracy (%)", fontsize=10.5, color=C_TEXT)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 114)
    _style_ax(ax1, "y")
    for b, val in zip(bars1, avg_acc):
        ax1.text(b.get_x() + b.get_width() / 2, val + 3.0, f"{val:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_TEXT)

    # Forgetting only applies to sequential learners (mark Zero-Shot N/A)
    x_f = np.arange(1, 4)
    bars2 = ax2.bar(
        x_f, forgetting[1:], width=0.55, color=colors[1:], yerr=forg_std[1:], capsize=4,
        edgecolor="#1E293B", linewidth=0.6, zorder=3
    )
    ax2.axhline(2.0, color=C_OSCMS, linestyle=":", linewidth=1.4, label="Gate 2 Threshold (≤ 2.0%)")
    ax2.set_title("Average Forgetting Across T0–T3 (Lower Is Better)", fontsize=11.5, fontweight="bold", color=C_TEXT, pad=12)
    ax2.set_ylabel("Forgetting (%)", fontsize=10.5, color=C_TEXT)
    ax2.set_xticks(x_f)
    ax2.set_xticklabels(labels[1:], fontsize=9)
    ax2.set_ylim(0, 114)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=8.5)
    _style_ax(ax2, "y")
    for b, val in zip(bars2, forgetting[1:]):
        offset = 3.0 if val > 5 else 3.5
        ax2.text(b.get_x() + b.get_width() / 2, val + offset, f"{val:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_TEXT)

    fig.suptitle("Phase 1: OS-CMS vs. Standard Continual Learning Baselines (Spark-X2.6-4B-Q4_K_M, 3 Seeds)", fontsize=12.5, fontweight="bold", color=C_TEXT, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS_DIR / "phase1_forgetting_comparison.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_phase2_gen_chart() -> None:
    path = ROOT_DIR / "results_phase2_gen.json"
    if not path.exists():
        print(f"Skipping Phase 2 gen chart (missing {path})")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    zs = data["zero_shot"]
    fl = data["flat_prompt_stuffing"]
    go = data["gen_oscms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Per-task generative accuracy across T0..T4
    tasks = ["T0\nBase QA/Py", "T1\nRunbooks", "T2\nCustom SDK", "T3\nJSON Schema", "T4\nPolicies"]
    x = np.arange(len(tasks))
    w = 0.25
    b1 = ax1.bar(x - w, zs["per_task_pct"], width=w, label="Zero-Shot Base", color=C_ZERO, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    b2 = ax1.bar(x, fl["per_task_pct"], width=w, label="Flat-Prompt Stuffing", color=C_FLAT, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    b3 = ax1.bar(x + w, go["metrics"]["per_task_final_pct"], width=w, label="Gen-OS-CMS (Task-Free)", color=C_OSCMS, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    ax1.set_title("Per-Task Generative Accuracy After Learning T0–T4", fontsize=11.3, fontweight="bold", color=C_TEXT, pad=12)
    ax1.set_ylabel("Strict Pass Rate (%)", fontsize=10.5, color=C_TEXT)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=8.8)
    ax1.set_ylim(0, 126)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.6)
    _style_ax(ax1, "y")
    for bars in (b2, b3):
        for b in bars:
            v = b.get_height()
            if v < 99.9 and v > 0:
                ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEXT)

    # Panel B: Efficiency frontier — Injected prompt tokens vs All-5 generative accuracy
    pts = [
        ("Zero-Shot Base\n(0 extra tok)", 0.0, zs["avg_all_5_pct"], C_ZERO, (18, 8)),
        (f"Gen-OS-CMS\n(+{go['avg_injected_tokens_all_actual']:.0f} tok, {go['token_pct_of_flat']:.1f}% of Flat)", go["avg_injected_tokens_all_actual"], go["metrics"]["avg_all_5_pct"], C_OSCMS, (18, -18)),
        (f"Flat-Prompt Stuffing\n(+{fl['injected_tokens_actual']} tok)", fl["injected_tokens_actual"], fl["avg_all_5_pct"], C_FLAT, (-125, -24)),
    ]
    for label, tok, acc, col, offset in pts:
        ax2.scatter(tok, acc, s=210, color=col, edgecolor="#0F172A", linewidth=1.1, zorder=4)
        ax2.annotate(label, (tok, acc), xytext=offset, textcoords="offset points", fontsize=8.5, fontweight="bold", color=C_TEXT,
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8))
    ax2.set_title("Accuracy vs. Injected Prompt Token Overhead", fontsize=11.3, fontweight="bold", color=C_TEXT, pad=12)
    ax2.set_xlabel("Actual Extra Prompt Tokens / Query (Measured via llama-server)", fontsize=10, color=C_TEXT)
    ax2.set_ylabel("All-5 Mean Generative Accuracy (%)", fontsize=10.5, color=C_TEXT)
    ax2.set_xlim(-250, fl["injected_tokens_actual"] + 450)
    ax2.set_ylim(10, 112)
    _style_ax(ax2, "both")

    fig.suptitle("Phase 2 (Benchmark A): Gen-OS-CMS Generative Continual Learning & Token Efficiency (Spark-X2.6-4B)", fontsize=12.2, fontweight="bold", color=C_TEXT, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS_DIR / "phase2_generative_efficiency.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_phase2_overlap_chart() -> None:
    path = ROOT_DIR / "results_phase2_overlap.json"
    if not path.exists():
        print(f"Skipping Phase 2 overlap chart (missing {path})")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    pairs = data["mean_pair_breakdown"]
    cosines = [c["mean_cosine"] for c in data["pair_cross_cosines"]]
    short_names = [
        f"Industrial vs.\nOrbital Valves\n(cos={cosines[0]:.3f})",
        f"Payment API\nv1 vs. v2\n(cos={cosines[1]:.3f})",
        f"Linux vs. Cloud\nVPC Firewall\n(cos={cosines[2]:.3f})",
        f"SQL vs. NoSQL\nIndexing\n(cos={cosines[3]:.3f})",
        f"Medical ED vs.\nField Triage\n(cos={cosines[4]:.3f})",
    ]
    p1 = [p["phase1_pct"] for p in pairs] + [data["aggregate"]["phase1_all15_mean"]]
    p2 = [p["phase2_top1_pct"] for p in pairs] + [data["aggregate"]["phase2_top1_all15_mean"]]
    labels = short_names + ["ALL-15 TASKS\n(Mean, 3 Seeds)\n"]

    fig, ax = plt.subplots(figsize=(11.0, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, p1, width=w, label="Phase 1 Cosine/Mahalanobis Routing", color=C_P1, edgecolor="#1E293B", linewidth=0.6, zorder=3)
    b2 = ax.bar(x + w / 2, p2, width=w, label="Phase 2 Contrastive Margin Routing (Top-1 Strict)", color=C_OSCMS, edgecolor="#1E293B", linewidth=0.6, zorder=3)

    ax.axhline(95.0, color=C_EWC, linestyle=":", linewidth=1.4, label="Gate 5 Threshold (≥ 95.0%)")
    ax.axvline(4.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax.set_title("Phase 2 (Benchmark B): 15-Task Hard Lexical-Overlap Stress Test (3 Seeds)", fontsize=12, fontweight="bold", color=C_TEXT, pad=30)
    ax.set_ylabel("Task-Free Routing Accuracy (%)", fontsize=10.5, color=C_TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(88, 102.6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=8.5)
    _style_ax(ax, "y")

    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEXT)

    fig.tight_layout()
    out = ASSETS_DIR / "phase2_overlap_stress_test.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_phase3_chart() -> None:
    path = ROOT_DIR / "results_phase3_weight_cl.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    zs = data["zero_shot"]
    nv = data["naive_sequential"]
    wos = data["weight_oscms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    tasks = ["T0\nBase Anchor", "T1\nDomain 1", "T2\nDomain 2", "T3\nDomain 3"]
    x = np.arange(len(tasks))
    w = 0.24
    b1 = ax1.bar(x - 0.26, zs["per_task_pct"], width=w, label="Zero-Shot Base (0 tok)", color=C_ZERO, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    b2 = ax1.bar(x, nv["per_task_final_pct"], width=w, label="Naive Sequential (0 tok)", color=C_NAIVE, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    b3 = ax1.bar(x + 0.26, wos["per_task_final_pct"], width=w, label="Weight-OS-CMS (0 tok)", color=C_OSCMS, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    ax1.set_title("Per-Task Accuracy (0 Extra Prompt Tokens)", fontsize=11.3, fontweight="bold", color=C_TEXT, pad=12)
    ax1.set_ylabel("Accuracy (%)", fontsize=10.5, color=C_TEXT)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=9)
    ax1.set_ylim(0, 128)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=6.9)
    _style_ax(ax1, "y")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_TEXT)

    methods = ["Zero-Shot Base", "Naive Sequential", "Weight-OS-CMS"]
    xm = np.arange(len(methods))
    all_acc = [zs["avg_all_4_pct"], nv["avg_all_4_pct"], wos["avg_all_4_pct"]]
    forg = [0.0, nv["avg_forgetting_t0_t2_pct"], wos["avg_forgetting_t0_t2_pct"]]
    wm = 0.34
    ba = ax2.bar(xm - wm / 2, all_acc, width=wm, label="Avg Final Acc (T0–T3)", color=C_OSCMS, edgecolor="#1E293B", linewidth=0.6, zorder=3)
    bf = ax2.bar(xm[1:] + wm / 2, forg[1:], width=wm, label="Avg Forgetting (T0–T2)", color=C_NAIVE, edgecolor="#1E293B", linewidth=0.6, zorder=3)
    ax2.set_title("Summary: Accuracy vs. Forgetting (0 Extra Tokens)", fontsize=11.3, fontweight="bold", color=C_TEXT, pad=12)
    ax2.set_ylabel("Percentage (%)", fontsize=10.5, color=C_TEXT)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(methods, fontsize=9.2)
    ax2.set_ylim(0, 128)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=8.1)
    _style_ax(ax2, "y")
    for b in ba:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_TEXT)
    for b in bf:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_TEXT)

    fig.suptitle("Phase 3.5: Dual-State Weight-OS-CMS Zero-Prompt-Token Continual Learning on Spark-X2.6-4B-Q4_K_M", fontsize=11.8, fontweight="bold", color=C_TEXT, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS_DIR / "phase3_weight_cl.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    make_phase1_chart()
    make_phase2_gen_chart()
    make_phase2_overlap_chart()
    make_phase3_chart()


if __name__ == "__main__":
    main()
