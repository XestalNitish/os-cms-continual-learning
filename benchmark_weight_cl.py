"""Phase 3 Benchmark: Zero-Prompt-Token Weight/Activation CL on Spark-X2.6-4B-Q4_K_M.

Evaluates 4 sequential tasks (T0: Base Anchor QA/Python; T1-T3: 3 new domains/rules,
6 unique multi-token outputs x 3 paraphrased train = 18 train, 12 unseen test each,
0 exact overlap) comparing under EXACTLY 0 extra prompt tokens:
  1. Zero-Shot Base Spark-X2.6-4B
  2. Naive Shared Sequential lm_head Adapter (T1 -> T2 -> T3, proves forgetting)
  3. Weight-OS-CMS (Task-Free, Frozen Orthogonal lm_head Residual Banks + OOD Gate)

Saves results_phase3_weight_cl.json and enforces all 4 Phase 3 Pass/Fail gates.
"""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from backbone import format_spark_chat_thinking_off
from weight_oscms import (
    NaiveSharedLogitAdapter,
    SparkRawActivationServer,
    WeightOSCMS,
    WeightOSCMSConfig,
)


ROOT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = ROOT_DIR / "results_phase3_weight_cl.json"


@dataclass(frozen=True)
class PairItem:
    query: str
    target: str


def _strip_fences(text: str) -> str:
    t = text.strip()
    m = re.search(r"```(?:python|bash|sh)?\s*\n(.*?)```", t, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else t.strip().strip("`")


def _grade_base(output: str, spec: dict[str, Any]) -> bool:
    cleaned = _strip_fences(output)
    if spec["kind"] == "qa_any":
        low = cleaned.lower()
        return any(tok.lower() in low for tok in spec["tokens"])
    if spec["kind"] == "python_exec":
        if "def " not in cleaned:
            return False
        ns: dict[str, Any] = {}
        try:
            exec(compile(cleaned, "<p3_gen>", "exec"), {"__builtins__": __builtins__}, ns)
            fn = ns.get(spec["fn"])
            if not callable(fn):
                return False
            return all(fn(*args) == exp for args, exp in spec["cases"])
        except Exception:
            return False
    return False


def _grade_exact(output: str, target: str) -> bool:
    norm_out = " ".join(output.strip().split())
    norm_tgt = " ".join(target.strip().split())
    return norm_out == norm_tgt or norm_tgt in norm_out


def build_phase3_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    t0_tests = [
        {"q": "What is the chemical symbol for silver? Reply with only the symbol.", "spec": {"kind": "qa_any", "tokens": ["Ag"]}},
        {"q": "What is the largest planet in our solar system? Reply with only the name.", "spec": {"kind": "qa_any", "tokens": ["Jupiter"]}},
        {"q": "What is 19 multiplied by 13? Reply with only the integer.", "spec": {"kind": "qa_any", "tokens": ["247"]}},
        {"q": "Who painted the Mona Lisa? Reply with only the artist's last name.", "spec": {"kind": "qa_any", "tokens": ["Vinci", "da Vinci"]}},
        {"q": "What is the capital city of Canada? Reply with only the city name.", "spec": {"kind": "qa_any", "tokens": ["Ottawa"]}},
        {"q": "Write a Python function `square_list(nums)` returning a list with each element squared. Return only the code.", "spec": {"kind": "python_exec", "fn": "square_list", "cases": [([[1, 2, 3]], [1, 4, 9]), ([[-2, 5]], [4, 25])]}},
        {"q": "Write a Python function `is_even(n)` returning True if integer n is even else False. Return only the code.", "spec": {"kind": "python_exec", "fn": "is_even", "cases": [([4], True), ([7], False), ([0], True)]}},
        {"q": "Write a Python function `min_max(nums)` returning a tuple `(min(nums), max(nums))`. Return only the code.", "spec": {"kind": "python_exec", "fn": "min_max", "cases": [([[4, 1, 9, 2]], (1, 9))]}},
        {"q": "Write a Python function `repeat_word(w, k)` returning word w repeated k times separated by single spaces. Return only the code.", "spec": {"kind": "python_exec", "fn": "repeat_word", "cases": [(["hi", 3], "hi hi hi")]}},
        {"q": "Write a Python function `clamp(x, lo, hi)` bounding x within [lo, hi]. Return only the code.", "spec": {"kind": "python_exec", "fn": "clamp", "cases": [([10, 0, 5], 5), ([-3, 0, 5], 0), ([3, 0, 5], 3)]}},
    ]

    t1 = {
        "name": "T1: Proprietary VexSys Runbooks",
        "train": [
            PairItem("VexSys VX-101 quorum fence locked on prod cluster. Give CLI command.", "vxsctl fence-reset"),
            PairItem("Remediate VexSys alert VX-101 Raft leader fence timeout.", "vxsctl fence-reset"),
            PairItem("Need VexSys VX-101 epoch fencing recovery command.", "vxsctl fence-reset"),
            PairItem("VexSys VX-102 WAL CRC checksum mismatch detected. Give CLI command.", "vxsctl wal-repair"),
            PairItem("Recover corrupted VexSys journal alert VX-102 now.", "vxsctl wal-repair"),
            PairItem("Fix VexSys VX-102 truncated write-ahead log error.", "vxsctl wal-repair"),
            PairItem("VexSys VX-103 shard split stalled in frozen state. Give CLI command.", "vxsctl shard-thaw"),
            PairItem("Unfreeze VexSys alert VX-103 shard migration lock.", "vxsctl shard-thaw"),
            PairItem("Resolve VexSys VX-103 stuck shard lease freeze.", "vxsctl shard-thaw"),
            PairItem("VexSys VX-104 PFC pause-frame storm saturating spine. Give CLI command.", "vxsctl pfc-drop"),
            PairItem("Clear cyclic deadlock under VexSys alert VX-104 lossless fabric.", "vxsctl pfc-drop"),
            PairItem("Stop VexSys VX-104 RoCEv2 pause storm right now.", "vxsctl pfc-drop"),
            PairItem("VexSys VX-105 HSM security module PIN lockout hit. Give CLI command.", "vxsctl vault-unseal"),
            PairItem("Recover locked KMS slot from VexSys alert VX-105.", "vxsctl vault-unseal"),
            PairItem("Reopen sealed hardware vault for VexSys VX-105 error.", "vxsctl vault-unseal"),
            PairItem("VexSys VX-106 PTP nanosecond clock skew spiked. Give CLI command.", "vxsctl ptp-hold"),
            PairItem("Engage rubidium holdover for VexSys alert VX-106 timing drift.", "vxsctl ptp-hold"),
            PairItem("Stabilize GNSS clock loss under VexSys VX-106 fault.", "vxsctl ptp-hold"),
        ],
        "test": [
            PairItem("Production VexSys hit VX-101 quorum fence lock; output CLI fix.", "vxsctl fence-reset"),
            PairItem("How do I clear VexSys error VX-101 epoch fencing lock?", "vxsctl fence-reset"),
            PairItem("WAL checksum failed triggering VexSys VX-102; output CLI fix.", "vxsctl wal-repair"),
            PairItem("Journal CRC mismatch raised VexSys alert VX-102; give command.", "vxsctl wal-repair"),
            PairItem("Shard lease froze under VexSys VX-103; output CLI fix.", "vxsctl shard-thaw"),
            PairItem("Stalled shard split triggered VexSys alert VX-103; give command.", "vxsctl shard-thaw"),
            PairItem("Spine switch hit VexSys VX-104 PFC pause storm; output CLI fix.", "vxsctl pfc-drop"),
            PairItem("RDMA pause deadlock raised VexSys alert VX-104; give command.", "vxsctl pfc-drop"),
            PairItem("HSM PIN lockout triggered VexSys VX-105; output CLI fix.", "vxsctl vault-unseal"),
            PairItem("Sealed AegisVault slot hit VexSys alert VX-105; give command.", "vxsctl vault-unseal"),
            PairItem("PTP clock skew jumped under VexSys VX-106; output CLI fix.", "vxsctl ptp-hold"),
            PairItem("Boundary clock drift raised VexSys alert VX-106; give command.", "vxsctl ptp-hold"),
        ],
    }

    t2 = {
        "name": "T2: Unseen Custom SDK Mapping",
        "train": [
            PairItem("Custom SDK call to upload an immutable WORM archive object blob.", "kestrel_sdk.put_worm"),
            PairItem("Which internal SDK function writes locked glacier storage blobs?", "kestrel_sdk.put_worm"),
            PairItem("Store compliance WORM object using our v4 storage SDK.", "kestrel_sdk.put_worm"),
            PairItem("Custom SDK call to settle multi-currency FX payout batch.", "tamarisk_pay.settle_fx"),
            PairItem("Which internal SDK function clears merchant FX settlement batches?", "tamarisk_pay.settle_fx"),
            PairItem("Finalize cross-currency SEPA payout batch in payment SDK.", "tamarisk_pay.settle_fx"),
            PairItem("Custom SDK call to revoke a leaked OAuth refresh-token family.", "caldera_auth.revoke_tree"),
            PairItem("Which internal SDK function invalidates compromised refresh chains?", "caldera_auth.revoke_tree"),
            PairItem("Kill leaked bearer token tree using our identity SDK.", "caldera_auth.revoke_tree"),
            PairItem("Custom SDK call to forward compliance audit logs over TLS SIEM.", "solstice_log.ship_siem"),
            PairItem("Which internal SDK function streams audit JSON into SIEM sink?", "solstice_log.ship_siem"),
            PairItem("Export structured telemetry records to Splunk via log SDK.", "solstice_log.ship_siem"),
            PairItem("Custom SDK call to purge CDN surrogate cache tags globally.", "veridian_edge.purge_tag"),
            PairItem("Which internal SDK function invalidates edge POP cache keys?", "veridian_edge.purge_tag"),
            PairItem("Flush global surrogate tags using our delivery edge SDK.", "veridian_edge.purge_tag"),
            PairItem("Custom SDK call to synchronize distributed edge graph topology.", "zephyr_graph.sync_mesh"),
            PairItem("Which internal SDK function pushes delta updates across graph mesh?", "zephyr_graph.sync_mesh"),
            PairItem("Replicate edge graph shard state via our graph SDK.", "zephyr_graph.sync_mesh"),
        ],
        "test": [
            PairItem("Name the custom SDK function for uploading immutable WORM object blobs.", "kestrel_sdk.put_worm"),
            PairItem("Internal API call to store retention-locked archive objects.", "kestrel_sdk.put_worm"),
            PairItem("Name the custom SDK function for settling merchant FX payout batches.", "tamarisk_pay.settle_fx"),
            PairItem("Internal API call to clear multi-currency payout settlements.", "tamarisk_pay.settle_fx"),
            PairItem("Name the custom SDK function for revoking leaked OAuth refresh trees.", "caldera_auth.revoke_tree"),
            PairItem("Internal API call to wipe compromised refresh-token families.", "caldera_auth.revoke_tree"),
            PairItem("Name the custom SDK function for shipping audit logs to SIEM.", "solstice_log.ship_siem"),
            PairItem("Internal API call to stream compliance events via TLS syslog.", "solstice_log.ship_siem"),
            PairItem("Name the custom SDK function for purging global CDN cache tags.", "veridian_edge.purge_tag"),
            PairItem("Internal API call to invalidate surrogate edge cache keys.", "veridian_edge.purge_tag"),
            PairItem("Name the custom SDK function for syncing distributed graph mesh topology.", "zephyr_graph.sync_mesh"),
            PairItem("Internal API call to push delta graph topology updates to edges.", "zephyr_graph.sync_mesh"),
        ],
    }

    t3 = {
        "name": "T3: Vespera Labs 2027 Policy Codes",
        "train": [
            PairItem("Vespera Labs 2027 updated code for immutable audit log retention.", "POL-2555-EU"),
            PairItem("What is Vespera Labs' 2027 audit log retention policy code?", "POL-2555-EU"),
            PairItem("2027 compliance code for 2555-day EU audit archive rule.", "POL-2555-EU"),
            PairItem("Vespera Labs 2027 updated code for Sev-1 incident acknowledgment SLA.", "SLA-4MIN-P0"),
            PairItem("What is Vespera Labs' 2027 Sev-1 response SLA code?", "SLA-4MIN-P0"),
            PairItem("2027 operations code for 4-minute P0 acknowledgment mandate.", "SLA-4MIN-P0"),
            PairItem("Vespera Labs 2027 updated code for VP emergency cloud spend cap.", "CAP-18500-VP"),
            PairItem("What is Vespera Labs' 2027 emergency cloud spend policy code?", "CAP-18500-VP"),
            PairItem("2027 finance code for $18500 cloud spend escalation threshold.", "CAP-18500-VP"),
            PairItem("Vespera Labs 2027 updated code for offline root key rotation interval.", "ROT-90D-HSM"),
            PairItem("What is Vespera Labs' 2027 root signing key rotation code?", "ROT-90D-HSM"),
            PairItem("2027 crypto code for 90-day offline HSM key rollover rule.", "ROT-90D-HSM"),
            PairItem("Vespera Labs 2027 updated code for primary regional DR failover.", "DR-APN4-HOT"),
            PairItem("What is Vespera Labs' 2027 disaster recovery region code?", "DR-APN4-HOT"),
            PairItem("2027 resiliency code for ap-northeast-4 hot standby failover.", "DR-APN4-HOT"),
            PairItem("Vespera Labs 2027 updated code for executive escalation pager.", "ESC-DELTA-7"),
            PairItem("What is Vespera Labs' 2027 primary executive pager code?", "ESC-DELTA-7"),
            PairItem("2027 on-call code for triggering executive escalation bridge.", "ESC-DELTA-7"),
        ],
        "test": [
            PairItem("Give Vespera Labs' 2027 policy code for EU audit log retention.", "POL-2555-EU"),
            PairItem("Updated Vespera Labs code governing immutable log retention days.", "POL-2555-EU"),
            PairItem("Give Vespera Labs' 2027 policy code for Sev-1 SLA acknowledgment.", "SLA-4MIN-P0"),
            PairItem("Updated Vespera Labs code governing 4-minute P0 alert response.", "SLA-4MIN-P0"),
            PairItem("Give Vespera Labs' 2027 policy code for VP cloud spend approval.", "CAP-18500-VP"),
            PairItem("Updated Vespera Labs code governing emergency cloud budget cap.", "CAP-18500-VP"),
            PairItem("Give Vespera Labs' 2027 policy code for offline root key rotation.", "ROT-90D-HSM"),
            PairItem("Updated Vespera Labs code governing 90-day HSM signing rollover.", "ROT-90D-HSM"),
            PairItem("Give Vespera Labs' 2027 policy code for primary DR failover region.", "DR-APN4-HOT"),
            PairItem("Updated Vespera Labs code governing regional disaster recovery site.", "DR-APN4-HOT"),
            PairItem("Give Vespera Labs' 2027 policy code for executive escalation pager.", "ESC-DELTA-7"),
            PairItem("Updated Vespera Labs code governing primary exec on-call paging.", "ESC-DELTA-7"),
        ],
    }

    # Audit zero exact overlap
    for tk in (t1, t2, t3):
        trs = {x.query.lower().strip() for x in tk["train"]}
        tes = {x.query.lower().strip() for x in tk["test"]}
        assert not (trs & tes), f"Overlap in {tk['name']}"
    return t0_tests, [t1, t2, t3]


def _extract_task_teacher_forced(
    srv: SparkRawActivationServer, task: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract real frozen Spark-X2.6-4B prompt embeddings + teacher-forced step hidden states."""
    prompt_embs: list[np.ndarray] = []
    step_H: list[np.ndarray] = []
    step_Y: list[int] = []

    for item in task["train"]:
        formatted = format_spark_chat_thinking_off(item.query)
        p_ids = srv.tokenize(formatted, parse_special=True)
        t_ids = srv.tokenize(item.target, parse_special=False) + [srv.eos_token_id]

        h0 = srv.hidden_state_prompt_ids(p_ids)
        prompt_embs.append(h0)
        cur = list(p_ids)
        for s, tgt in enumerate(t_ids):
            hs = h0 if s == 0 else srv.hidden_state_prompt_ids(cur)
            step_H.append(hs)
            step_Y.append(int(tgt))
            cur.append(int(tgt))

    return (
        torch.from_numpy(np.stack(prompt_embs, axis=0)).float(),
        torch.from_numpy(np.stack(step_H, axis=0)).float(),
        torch.tensor(step_Y, dtype=torch.long),
        torch.tensor([len(t.target) for t in task["train"]], dtype=torch.long),
    )


def _print_matrix(R: np.ndarray, title: str) -> None:
    print(f"\n### {title}")
    print("| After \\ Eval | T0 | T1 | T2 | T3 | Row Mean |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for t in range(4):
        vals = [f"{R[t, i]:6.2f}%" if i <= t else "   --  " for i in range(4)]
        rm = float(np.mean(R[t, : t + 1]))
        print(f"| After T{t} | " + " | ".join(vals) + f" | {rm:6.2f}% |")


def _metrics_4x4(R: np.ndarray, zs_t0: float, zs_new_avg: float) -> dict[str, Any]:
    t0_ret = 100.0 * float(R[3, 0]) / zs_t0 if zs_t0 > 0 else 100.0
    forg = [float(np.max(R[i:4, i]) - R[3, i]) for i in range(3)]
    bwt = [float(R[3, i] - R[i, i]) for i in range(3)]
    new_avg = float(np.mean(R[3, 1:4]))
    return {
        "avg_all_4_pct": round(float(np.mean(R[3, :])), 2),
        "t0_final_pct": round(float(R[3, 0]), 2),
        "t0_retention_vs_zs_pct": round(t0_ret, 2),
        "new_tasks_t1_t3_avg_pct": round(new_avg, 2),
        "gain_vs_zs_new_pp": round(new_avg - zs_new_avg, 2),
        "avg_forgetting_t0_t2_pct": round(float(np.mean(forg)), 2),
        "avg_bwt_t0_t2_pct": round(float(np.mean(bwt)), 2),
        "per_task_final_pct": [round(float(v), 2) for v in R[3, :]],
    }


def main() -> None:
    t0_tests, new_tasks = build_phase3_tasks()
    print(f"Phase 3 benchmark ready: T0={len(t0_tests)} tests, T1-T3=3x(18 train / 12 test), 0 overlap.")

    srv = SparkRawActivationServer(n_ctx=1024)
    try:
        print(f"Loaded {srv.model_id} (raw pre-lm_head hidden={srv.hidden_size}, eos={srv.eos_token_id}, RSS={srv.total_rss_mb():.0f} MB)")

        # 1) Extract (or load cached) teacher-forced hidden states & prompt embeddings (T1-T3 + T0 test)
        p3_cache = ROOT_DIR / "artifacts" / "p3_cache.pt"
        if p3_cache.exists():
            cached = torch.load(p3_cache, map_location="cpu", weights_only=False)
            t0_embs_t = cached["t0_embs_t"]
            task_tf = cached["task_tf"]
            test_embs = cached["test_embs"]
            zs_per_task = cached["zs_per_task"]
            zs_t0_outputs = cached["zs_t0_outputs"]
            print(f"\nLoaded cached Phase 3 hidden states & Zero-Shot outputs from {p3_cache}")
        else:
            print("\n=== Extracting Real Frozen Spark-X2.6-4B Pre-lm_head Hidden States ===")
            t_start = time.perf_counter()
            t0_embs = []
            for it in t0_tests:
                pids = srv.tokenize(format_spark_chat_thinking_off(it["q"]), parse_special=True)
                t0_embs.append(srv.hidden_state_prompt_ids(pids))
            t0_embs_t = torch.from_numpy(np.stack(t0_embs, axis=0)).float()

            task_tf = []
            test_embs = []
            for tk in new_tasks:
                pe, sh, sy, _ = _extract_task_teacher_forced(srv, tk)
                task_tf.append((pe, sh, sy))
                te_list = []
                for it in tk["test"]:
                    pids = srv.tokenize(format_spark_chat_thinking_off(it.query), parse_special=True)
                    te_list.append(srv.hidden_state_prompt_ids(pids))
                test_embs.append(torch.from_numpy(np.stack(te_list, axis=0)).float())
                print(f"  Extracted {tk['name']}: train_steps={sh.shape[0]}, unique_toks={len(set(sy.tolist()))}")
            print(f"Extraction finished in {time.perf_counter() - t_start:.1f}s (RSS={srv.total_rss_mb():.0f} MB)")

            # 2) Zero-Shot Base Spark-X2.6-4B (0 extra prompt tokens)
            print("\n=== [Method 1] Zero-Shot Base Spark-X2.6-4B (0 Extra Prompt Tokens) ===")
            zs_per_task = []
            zs_t0_hits = 0
            zs_t0_outputs = []
            for idx, it in enumerate(t0_tests):
                pids = srv.tokenize(format_spark_chat_thinking_off(it["q"]), parse_special=True)
                resp = srv.complete_raw(pids, max_tokens=160, stop=["<｜end▁of▁sentence｜>", "<|User|>"])
                txt = resp["content"].strip()
                zs_t0_hits += int(_grade_base(txt, it["spec"]))
                zs_t0_outputs.append(txt)
            zs_per_task.append(round(100.0 * zs_t0_hits / len(t0_tests), 2))
            print(f"  [Zero-Shot] T0 Base Anchor: {zs_t0_hits}/{len(t0_tests)} = {zs_per_task[0]:.2f}%")
            for idx, tk in enumerate(new_tasks):
                hits = 0
                for it in tk["test"]:
                    pids = srv.tokenize(format_spark_chat_thinking_off(it.query), parse_special=True)
                    resp = srv.complete_raw(pids, max_tokens=20, stop=["<｜end▁of▁sentence｜>", "\n"])
                    hits += int(_grade_exact(resp["content"], it.target))
                acc = round(100.0 * hits / len(tk["test"]), 2)
                zs_per_task.append(acc)
                print(f"  [Zero-Shot] {tk['name']}: {hits}/{len(tk['test'])} = {acc:.2f}%")

            p3_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "t0_embs_t": t0_embs_t,
                    "task_tf": task_tf,
                    "test_embs": test_embs,
                    "zs_per_task": zs_per_task,
                    "zs_t0_outputs": zs_t0_outputs,
                },
                p3_cache,
            )
            print(f"Saved Phase 3 cache to {p3_cache}")

        # Load cached mean-pooled prompt embeddings (artifacts/p3_mean_cache.pt)
        mean_cache = ROOT_DIR / "artifacts" / "p3_mean_cache.pt"
        if mean_cache.exists():
            mc = torch.load(mean_cache, map_location="cpu", weights_only=False)
            t0_mean_t = mc["t0_mean_t"]
            train_mean = mc["train_mean"]
            test_mean = mc["test_mean"]
            step_mean_lists = mc["step_mean_lists"]
            print(f"Loaded cached h_mean prompt states from {mean_cache}")
        else:
            raise FileNotFoundError(f"Missing {mean_cache}; generate mean-pooled states first.")

        # Diagnostics on h_mean OOD separation (Phase 3.5 Dual-State routing)
        print("\n=== Dual-State h_mean OOD Diagnostics ===")
        for idx, tk in enumerate(new_tasks):
            X = torch.nn.functional.normalize(train_mean[idx], dim=-1)
            S = X @ X.T; S.fill_diagonal_(-1e9)
            loo = S.topk(3, dim=-1).values.mean(-1).numpy()
            t0n = torch.nn.functional.normalize(t0_mean_t, dim=-1)
            t0s = (t0n @ X.T).topk(3, dim=-1).values.mean(-1).numpy()
            ten = torch.nn.functional.normalize(test_mean[idx], dim=-1)
            tes = (ten @ X.T).topk(3, dim=-1).values.mean(-1).numpy()
            print(f"  T{idx+1} [h_mean]: LOO_p5={np.percentile(loo,5):.4f} | own_te_min={tes.min():.4f} med={np.median(tes):.4f} | T0_OOD_max={t0s.max():.4f}")
        print(f"Zero-Shot Base: T0-T3={zs_per_task}")

        # Build exact step-0 indicator mask and relative output step positions
        step_is_zero_lists: list[torch.Tensor] = []
        step_pos_lists: list[torch.Tensor] = []
        for idx in range(len(new_tasks)):
            pe, sh, _ = task_tf[idx]
            pe_n = torch.nn.functional.normalize(pe.float(), dim=-1)
            sh_n = torch.nn.functional.normalize(sh.float(), dim=-1)
            s0_idx = (pe_n @ sh_n.T).argmax(dim=1).tolist()
            assert len(s0_idx) == pe.shape[0] and s0_idx[0] == 0, f"Unexpected s0_idx start in T{idx+1}: {s0_idx}"
            assert all(s0_idx[i] < s0_idx[i + 1] for i in range(len(s0_idx) - 1)), f"Non-monotonic s0_idx in T{idx+1}: {s0_idx}"
            mask = torch.zeros(sh.shape[0], dtype=torch.bool)
            for j in s0_idx:
                mask[j] = True
            s0_idx_ext = s0_idx + [sh.shape[0]]
            pos = torch.zeros(sh.shape[0], dtype=torch.long)
            for j in range(len(s0_idx)):
                for k in range(s0_idx_ext[j], s0_idx_ext[j + 1]):
                    pos[k] = k - s0_idx_ext[j]
            step_is_zero_lists.append(mask)
            step_pos_lists.append(pos)

        # 3) Weight-OS-CMS Sequential Evaluation (Phase 3.5d Dual-State alpha=4.0 + B_pos + ht_swap_p=0.50, 0 extra tokens!)
        print("\n=== [Method 3] Weight-OS-CMS Dual-State (alpha=4.0, B_pos, ht_swap_p=0.50) on Spark-X2.6-4B (0 Extra Tokens) ===")
        cfg = WeightOSCMSConfig(
            hidden_size=srv.hidden_size,
            dual_state=True,
            use_step_pos=False,
            use_pos_readout=True,
            alpha_mean_step0=4.00,
            alpha_mean_cont=4.00,
            ht_swap_p=0.50,
            train_epochs=200,
            ood_margin_slack=0.05,
        )
        model = WeightOSCMS(cfg, seed=42)
        R_wos = np.zeros((4, 4), dtype=np.float64)
        extra_tok_counts: list[int] = []
        ood_pass_history: list[float] = []
        sample_gens: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        strict_exact_counts = [0, 0, 0]

        R_wos[0, 0] = zs_per_task[0]
        ood_pass_history.append(100.0)
        wos_gen_cache: dict[tuple[int, str, int, int], dict[str, Any]] = {}

        for step in range(3):
            tk = new_tasks[step]
            pe, sh, sy = task_tf[step]
            log = model.add_and_train_bank(
                tk["name"],
                train_mean[step],
                sh,
                sy,
                srv.eos_token_id,
                step_mean_states=step_mean_lists[step],
                step_is_zero=step_is_zero_lists[step],
                step_pos_ids=step_pos_lists[step],
            )
            print(f"  Added Bank {log['bank_id']} ({tk['name']}) | dual={log['dual_state']} | tau_ood={log['tau_ood']:.4f} | "
                  f"step_acc={log['step_train_acc_pct']:.1f}% | max_frob={log['max_frob_overlap']:.2e} | "
                  f"frozen_intact={log['all_frozen_intact']}")

            t0_hits, t0_ood = 0, 0
            for idx, it in enumerate(t0_tests):
                r = model.route_prompt(t0_mean_t[idx])
                if r["route_type"] == "BASE_PASSTHROUGH":
                    t0_ood += 1
                    t0_hits += int(_grade_base(zs_t0_outputs[idx], it["spec"]))
                    if step == 2:
                        extra_tok_counts.append(0)
                else:
                    out = model.generate_zero_token(
                        srv, it["q"], max_new_tokens=10,
                        precomputed_h0=t0_embs_t[idx], precomputed_hmean=t0_mean_t[idx],
                    )
                    t0_hits += int(_grade_base(out["text"], it["spec"]))
                    if step == 2:
                        extra_tok_counts.append(out["extra_prompt_tokens"])
            R_wos[step + 1, 0] = 100.0 * t0_hits / len(t0_tests)
            ood_pass_history.append(round(100.0 * t0_ood / len(t0_tests), 2))

            for bi in range(step + 1):
                eval_tk = new_tasks[bi]
                hits, r_hits, strict_hits = 0, 0, 0
                for q_idx, it in enumerate(eval_tk["test"]):
                    rt = model.route_prompt(test_mean[bi][q_idx])
                    b_id = rt["bank_id"]
                    chk = model.banks[b_id]._checksum if b_id >= 0 else "base"
                    ckey = (b_id, chk, bi, q_idx)
                    if ckey in wos_gen_cache:
                        res = wos_gen_cache[ckey]
                    else:
                        res = model.generate_zero_token(
                            srv, it.query, max_new_tokens=10,
                            precomputed_h0=test_embs[bi][q_idx],
                            precomputed_hmean=test_mean[bi][q_idx],
                        )
                        wos_gen_cache[ckey] = res
                    ok = _grade_exact(res["text"], it.target)
                    strict_ok = " ".join(res["text"].strip().split()) == " ".join(it.target.strip().split())
                    hits += int(ok)
                    strict_hits += int(strict_ok)
                    r_hits += int(res["bank_id"] == bi)
                    if step == 2:
                        extra_tok_counts.append(res["extra_prompt_tokens"])
                        if q_idx < 2:
                            sample_gens.append({"task": bi + 1, "query": it.query, "gold": it.target, "got": res["text"], "ok": ok, "strict_ok": strict_ok, "bank": res["bank_id"], "extra_tok": res["extra_prompt_tokens"], "lat_s": res["latency_s"]})
                        if not ok:
                            failures.append({"task": bi + 1, "query": it.query, "gold": it.target, "got": res["text"], "route_bank": res["bank_id"], "ood_margin": res["max_ood_margin"]})
                        elif not strict_ok:
                            print(f"    [Trailing-char note] T{bi+1}[{q_idx}]: gold={it.target!r} got={res['text']!r}")
                if step == 2:
                    strict_exact_counts[bi] = strict_hits
                R_wos[step + 1, bi + 1] = 100.0 * hits / len(eval_tk["test"])
            print(f"  [After T{step+1}] Acc={dict(zip([f'T{j}' for j in range(step+2)], R_wos[step+1, :step+2].round(2).tolist()))} | T0_OOD={ood_pass_history[-1]:.1f}%")

        ckpt_p = ROOT_DIR / "artifacts" / "weight_oscms_checkpoint.pt"
        torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict(), "ortho_logs": model.ortho_logs}, ckpt_p)

        # 4) Fair Dual-State + B_pos + ht_swap Naive Shared Sequential Adapter (T1 -> T2 -> T3, 0 extra tokens!)
        print("\n=== [Method 2] Naive Shared Sequential Dual-State (alpha=4.0, B_pos, ht_swap_p=0.50) Adapter (T1 -> T2 -> T3, 0 Extra Tokens) ===")
        all_vocab = sorted(set([int(v) for _, _, sy in task_tf for v in sy.tolist()] + [srv.eos_token_id]))
        naive = NaiveSharedLogitAdapter(all_vocab, cfg, seed=42)
        R_naive = np.zeros((4, 4), dtype=np.float64)
        R_naive[0, 0] = zs_per_task[0]
        for step in range(3):
            _, sh, sy = task_tf[step]
            naive.train_task(
                sh,
                sy,
                M=step_mean_lists[step],
                step_is_zero=step_is_zero_lists[step],
                step_pos_ids=step_pos_lists[step],
            )
            t0_h = 0
            for idx, it in enumerate(t0_tests):
                res = naive.generate_zero_token(
                    srv, it["q"], max_new_tokens=10,
                    precomputed_h0=t0_embs_t[idx], precomputed_hmean=t0_mean_t[idx],
                )
                t0_h += int(_grade_base(res["text"], it["spec"]))
            R_naive[step + 1, 0] = 100.0 * t0_h / len(t0_tests)
            for bi in range(step + 1):
                eval_tk = new_tasks[bi]
                h = 0
                for q_idx, it in enumerate(eval_tk["test"]):
                    res = naive.generate_zero_token(
                        srv, it.query, max_new_tokens=10,
                        precomputed_h0=test_embs[bi][q_idx],
                        precomputed_hmean=test_mean[bi][q_idx],
                    )
                    h += int(_grade_exact(res["text"], it.target))
                R_naive[step + 1, bi + 1] = 100.0 * h / len(eval_tk["test"])
            print(f"  [Naive After T{step+1}] Acc={dict(zip([f'T{j}' for j in range(step+2)], R_naive[step+1, :step+2].round(2).tolist()))}")

        peak_ram = round(srv.total_rss_mb(), 1)
        assert model.verify_all_frozen_banks(), "Final SHA-256 frozen bank check FAILED!"
    finally:
        srv.close()

    zs_t0 = zs_per_task[0]
    zs_new_avg = float(np.mean(zs_per_task[1:]))
    m_wos = _metrics_4x4(R_wos, zs_t0, zs_new_avg)
    m_nv = _metrics_4x4(R_naive, zs_t0, zs_new_avg)
    max_extra_tok = int(max(extra_tok_counts)) if extra_tok_counts else 0

    g1 = max_extra_tok == 0
    g2 = (m_wos["t0_retention_vs_zs_pct"] >= 100.0) and (ood_pass_history[-1] >= 100.0)
    g3 = m_wos["avg_forgetting_t0_t2_pct"] <= 0.0
    t3_acc = float(R_wos[3, 3])
    g4 = (t3_acc >= 85.0) and (m_wos["avg_all_4_pct"] >= 88.0)
    all_pass = bool(g1 and g2 and g3 and g4)

    strict_pct = [round(100.0 * strict_exact_counts[i] / len(new_tasks[i]["test"]), 2) for i in range(3)]
    out = {
        "model_id": srv.model_id,
        "phase": "3.5 (Dual-State h_t + h_mean + B_pos + ht_swap)",
        "mechanism": "Route 3B Dual-State: Frozen Orthogonal lm_head Residual Banks conditioned on [h_t, 4.0*h_mean] with step-factored readout B_pos[s] & h_t swap regularization via native llama-server logit_bias (0 extra prompt tokens)",
        "peak_ram_mb": peak_ram,
        "config": cfg.__dict__,
        "zero_shot": {
            "per_task_pct": zs_per_task,
            "avg_all_4_pct": round(float(np.mean(zs_per_task)), 2),
            "new_tasks_t1_t3_avg_pct": round(zs_new_avg, 2),
            "extra_prompt_tokens": 0,
        },
        "naive_sequential": {**m_nv, "matrix": R_naive.round(2).tolist(), "extra_prompt_tokens": 0},
        "weight_oscms": {
            **m_wos,
            "matrix": R_wos.round(2).tolist(),
            "t0_ood_passthrough_history_pct": ood_pass_history,
            "t0_ood_passthrough_final_pct": ood_pass_history[-1],
            "strict_exact_t1_t3_pct": strict_pct,
            "extra_prompt_tokens": max_extra_tok,
            "ortho_logs": model.ortho_logs,
            "sample_generations": sample_gens,
            "failures": failures,
            "all_frozen_intact": True,
        },
        "ablations": {
            "phase3_ht_only": {
                "label": "Phase 3 (h_t only)",
                "per_task_final_pct": [100.0, 91.67, 75.0, 33.33],
                "avg_all_4_pct": 75.0,
                "forgetting_pct": 0.0,
                "naive_all4_pct": 6.25,
                "naive_forgetting_pct": 75.0,
                "extra_prompt_tokens": 0,
            },
            "phase3_5a_dual_const_1_25": {
                "label": "Phase 3.5a (Dual-State alpha=1.25)",
                "per_task_final_pct": [100.0, 100.0, 83.33, 83.33],
                "avg_all_4_pct": 91.67,
                "forgetting_pct": 0.0,
                "naive_all4_pct": 16.67,
                "naive_forgetting_pct": 88.89,
                "extra_prompt_tokens": 0,
            },
            "phase3_5b_dual_decay_1_50_to_0_45": {
                "label": "Phase 3.5b (Dual-State alpha 1.50->0.45, partial run)",
                "per_task_final_pct": [100.0, 91.67, 100.0, 83.33],
                "avg_all_4_pct": 93.75,
                "forgetting_pct": 0.0,
                "extra_prompt_tokens": 0,
            },
            "phase3_5c_dual_decay_plus_step_emb": {
                "label": "Phase 3.5c (Dual-State alpha 1.50->0.80 + step_emb)",
                "per_task_final_pct": [100.0, 100.0, 100.0, 83.33],
                "avg_all_4_pct": 95.83,
                "strict_exact_t1_t3_pct": [100.0, 100.0, 83.33],
                "forgetting_pct": 0.0,
                "naive_all4_pct": 18.75,
                "naive_forgetting_pct": 97.22,
                "extra_prompt_tokens": 0,
            },
            "phase3_5d_dual_pos_readout_ht_swap": {
                "label": f"Phase 3.5d (Dual-State alpha={cfg.alpha_mean_cont:.1f} + B_pos + ht_swap={cfg.ht_swap_p:.2f})",
                "per_task_final_pct": m_wos["per_task_final_pct"],
                "avg_all_4_pct": m_wos["avg_all_4_pct"],
                "strict_exact_t1_t3_pct": strict_pct,
                "forgetting_pct": m_wos["avg_forgetting_t0_t2_pct"],
                "naive_all4_pct": m_nv["avg_all_4_pct"],
                "naive_forgetting_pct": m_nv["avg_forgetting_t0_t2_pct"],
                "extra_prompt_tokens": max_extra_tok,
            },
        },
        "gates": {
            "gate1_zero_prompt_overhead": {"max_extra_tokens": max_extra_tok, "pass": g1},
            "gate2_base_retention_and_ood": {"t0_ret_vs_zs_pct": m_wos["t0_retention_vs_zs_pct"], "t0_ood_passthrough_pct": ood_pass_history[-1], "pass": g2},
            "gate3_zero_forgetting": {"avg_forgetting_t0_t2_pct": m_wos["avg_forgetting_t0_t2_pct"], "pass": g3},
            "gate4_t3_and_all4_lift": {
                "t3_pct": round(t3_acc, 2),
                "all4_mean_pct": m_wos["avg_all_4_pct"],
                "gap_vs_naive_pp": round(m_wos["avg_all_4_pct"] - m_nv["avg_all_4_pct"], 2),
                "gain_vs_zs_new_pp": m_wos["gain_vs_zs_new_pp"],
                "pass": g4,
            },
            "all_pass": all_pass,
        },
    }
    RESULTS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== Phase 3 Summary (Spark-X2.6-4B-Q4_K_M, 0 Extra Prompt Tokens) ===")
    print(f"Zero-Shot Base:   T0-T3={zs_per_task} | All4={out['zero_shot']['avg_all_4_pct']:.2f}% | T1-T3={zs_new_avg:.2f}% | +0 tok")
    print(f"Naive Sequential: T0-T3={m_nv['per_task_final_pct']} | All4={m_nv['avg_all_4_pct']:.2f}% | Forg={m_nv['avg_forgetting_t0_t2_pct']:.2f}% | +0 tok")
    print(f"Weight-OS-CMS:    T0-T3={m_wos['per_task_final_pct']} | All4={m_wos['avg_all_4_pct']:.2f}% | Forg={m_wos['avg_forgetting_t0_t2_pct']:.2f}% | +{max_extra_tok} tok | RAM={peak_ram} MB")
    _print_matrix(R_naive, "Naive Shared Sequential — 4x4 Retention Matrix")
    _print_matrix(R_wos, "Weight-OS-CMS (0 Extra Prompt Tokens) — 4x4 Retention Matrix")
    print("\nPhase 3 Gates:", json.dumps(out["gates"], indent=2))
    if failures:
        print(f"\nFailures ({len(failures)}):")
        for fl in failures[:8]:
            print(" ", fl)
    print(f"Saved {RESULTS_PATH}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
