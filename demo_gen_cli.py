"""Interactive live generative CLI demo for Gen-OS-CMS on Spark-X2.6-4B.

Commands:
  ask <query>   - Route task-free (OOD passthrough / top-1 / top-2 blend) and generate answer/code/JSON.
  teach         - Add a brand-new custom API/rule bank live (SHA-256 frozen after creation).
  verify        - Verify SHA-256 frozen bank integrity & T0-T4 generative accuracy (cached + live).
  status        - Show active banks, capsule counts, OOD thresholds, and checksums.
  save          - Persist updated Gen-OS-CMS checkpoint.
  quit          - Exit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from backbone import LlamaServerSparkBackbone
from benchmark_generative import (
    CKPT_PATH,
    CachedGenerator,
    build_generative_benchmark,
    grade_response,
)
from gen_oscms import GenOSCMS, MemoryCapsule


def _generate_live(
    bb: LlamaServerSparkBackbone, model: GenOSCMS, query: str, max_tokens: int = 160
) -> tuple[str, dict]:
    t0 = time.perf_counter()
    emb = bb.embed_texts([query])
    emb_ms = (time.perf_counter() - t0) * 1000.0
    plan = model.prepare_generation(query, torch.from_numpy(emb[0]).float())

    messages: list[dict[str, str]] = []
    if plan["system_prompt"]:
        messages.append({"role": "system", "content": plan["system_prompt"]})
    messages.append({"role": "user", "content": plan["user_prompt"]})
    payload = {
        "model": "spark-x2.6-4b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t1 = time.perf_counter()
    resp = bb._post_json("/v1/chat/completions", payload, timeout=180)
    gen_ms = (time.perf_counter() - t1) * 1000.0
    text = resp["choices"][0]["message"]["content"].strip()
    plan["embed_ms"] = round(emb_ms, 1)
    plan["gen_ms"] = round(gen_ms, 1)
    plan["prompt_tokens"] = int(resp.get("usage", {}).get("prompt_tokens", 0))
    return text, plan


def _print_turn(query: str, text: str, plan: dict) -> None:
    caps = [f"B{c['bank']}:{c['id']}({c['score']:.3f})" for c in plan["capsules"]]
    print(f"Query:  {query}")
    print(
        f"Route:  {plan['route_type']} | banks={plan['selected_banks']} | "
        f"margin={plan['margin']:.4f} | ood_margin={plan['max_ood_margin']:.4f} | "
        f"inj_tok={plan['injected_tokens']}"
    )
    if caps:
        print(f"Caps:   {caps}")
    print(f"Time:   embed={plan['embed_ms']} ms | gen={plan['gen_ms']} ms | prompt_tok={plan['prompt_tokens']}")
    print(f"Answer: {text}\n")


def _verify_all_tasks(
    bb: LlamaServerSparkBackbone, gen: CachedGenerator, model: GenOSCMS
) -> dict[str, float]:
    tasks = build_generative_benchmark()
    intact = model.verify_all_frozen_banks()
    print(f"Frozen-bank SHA-256 integrity: {'INTACT (0% drift)' if intact else 'CORRUPTED!'}")
    scores: dict[str, float] = {}
    for t in tasks:
        embs = bb.embed_texts(
            [it.query for it in t.test_items], cache_tag=f"p2_gen_t{t.task_id}_tests"
        )
        hits, r_hits = 0, 0
        max_tok = 192 if t.task_id == 0 else 96
        for idx, it in enumerate(t.test_items):
            plan = model.prepare_generation(it.query, torch.from_numpy(embs[idx]).float())
            out, _, _ = gen.generate(plan["user_prompt"], plan["system_prompt"], max_tokens=max_tok)
            hits += int(grade_response(out, it.checker_spec))
            if t.task_id == 0:
                r_hits += int(plan["route_type"] == "BASE_PASSTHROUGH")
            else:
                r_hits += int((t.task_id - 1) in plan["selected_banks"])
        acc = 100.0 * hits / len(t.test_items)
        r_acc = 100.0 * r_hits / len(t.test_items)
        scores[f"T{t.task_id}"] = round(acc, 2)
        tag = "OOD_Passthrough" if t.task_id == 0 else "Bank_Route"
        print(f"  {t.name}: Acc={acc:.2f}% | {tag}={r_acc:.2f}%")
    print(f"  Mean T0..T4: {np.mean(list(scores.values())):.2f}%")
    gen.flush()
    return scores


def run_smoke_test(bb: LlamaServerSparkBackbone, model: GenOSCMS) -> int:
    gen = CachedGenerator(bb)
    print("=== Gen-OS-CMS Live Generative CLI Smoke Test ===")
    print("\n[Step 1] Baseline T0..T4 verification BEFORE live teaching:")
    before = _verify_all_tasks(bb, gen, model)

    print("\n[Step 2] Teaching brand-new custom SDK bank live (Bank 4: ZephyrGraph v5 SDK):")
    caps = [
        MemoryCapsule(
            "ZPH-501",
            "zephyr_graph.sync_edge_mesh",
            'zephyr_graph.sync_edge_mesh(graph_id=..., mode_flag="DELTA_PUSH", ttl_sec=180)',
            "zephyr_graph function to synchronize distributed edge graph topology.",
        ),
        MemoryCapsule(
            "ZPH-502",
            "zephyr_graph.prune_orphan_nodes",
            'zephyr_graph.prune_orphan_nodes(cluster_key=..., min_idle_hrs=48, hard_del=False)',
            "zephyr_graph function to prune stale orphan graph nodes.",
        ),
        MemoryCapsule(
            "ZPH-503",
            "zephyr_graph.export_adj_parquet",
            'zephyr_graph.export_adj_parquet(graph_id=..., dest_uri=..., zstd_lvl=6)',
            "zephyr_graph function to export adjacency matrix snapshot to Parquet.",
        ),
        MemoryCapsule(
            "ZPH-504",
            "zephyr_graph.lock_shard_epoch",
            'zephyr_graph.lock_shard_epoch(shard_slug=..., epoch_num=..., quorum_sig=True)',
            "zephyr_graph function to freeze a graph shard epoch during migration.",
        ),
    ]
    cap_texts = [f"{c.title} {c.example_query}" for c in caps]
    t0 = time.perf_counter()
    c_embs = torch.from_numpy(bb.embed_texts(cap_texts)).float()
    emb_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    info = model.add_bank("T5: ZephyrGraph v5 SDK (Live)", c_embs, caps, c_embs, run_sleep_cycle=True)
    tr_s = time.perf_counter() - t1
    print(
        f"Learned NEW Bank {info['bank_id']} ({info['num_capsules']} capsules) in "
        f"embed={emb_s:.2f}s + sleep={tr_s:.2f}s | tau_ood={info['tau_ood']:.4f} | "
        f"checksum={info['checksum']}... | frozen_intact={info['all_frozen_intact']}"
    )

    print("\n[Step 3] Live generation on unseen paraphrased query for NEW SDK:")
    test_q = 'Write a single Python call using zephyr_graph to synchronize edge graph topology for graph "gx-7" using DELTA_PUSH mode and 180 second TTL. Return only the call.'
    ans, plan = _generate_live(bb, model, test_q, max_tokens=96)
    _print_turn(test_q, ans, plan)
    ast_ok = grade_response(
        ans,
        {
            "kind": "python_ast_call",
            "func": "zephyr_graph.sync_edge_mesh",
            "kwargs": {"graph_id": "gx-7", "mode_flag": "DELTA_PUSH", "ttl_sec": 180},
        },
    )
    print(f"New unseen API AST check: {'PASS' if ast_ok else 'FAIL'} (routed_banks={plan['selected_banks']})")

    print("\n[Step 4] Verifying ZERO forgetting across earlier T0..T4 (and intact SHA-256):")
    after = _verify_all_tasks(bb, gen, model)
    deltas = {k: round(after[k] - before[k], 2) for k in before}
    print(f"Retention deltas (after - before): {deltas}")
    ok = ast_ok and (info["bank_id"] in plan["selected_banks"]) and model.verify_all_frozen_banks() and all(d >= -0.01 for d in deltas.values())
    print(f"GEN DEMO SMOKE VERDICT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def interactive_loop(bb: LlamaServerSparkBackbone, model: GenOSCMS, ckpt_path: Path) -> None:
    gen = CachedGenerator(bb)
    print("\n=== Gen-OS-CMS Interactive Generative CLI ===")
    print(f"Model: {bb.model_id} | Frozen Banks: {len(model.banks)} | Capsules: {len(model.all_capsules())}")
    print("Commands: ask <q> | teach | verify | status | save | quit\n")
    while True:
        try:
            line = input("gen-oscms> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not line:
            continue
        if line.lower() in ("quit", "exit"):
            break
        if line.lower() == "status":
            print(f"Banks: {len(model.banks)} | Capsules: {len(model.all_capsules())} | Frozen intact: {model.verify_all_frozen_banks()}")
            for b in model.banks:
                print(f"  Bank {b.bank_id}: {b.task_name} | caps={len(b.capsules)} | tau_ood={b.tau_ood.item():.4f} | sha256={b._checksum[:16]}...")
        elif line.lower() == "verify":
            _verify_all_tasks(bb, gen, model)
        elif line.lower() == "save":
            model.save_checkpoint(ckpt_path)
            print(f"Saved {ckpt_path}")
        elif line.lower() == "teach":
            name = input("  New bank/domain name: ").strip()
            count = int(input("  Number of capsules to add (min 2): ").strip() or "2")
            caps = []
            for idx in range(max(2, count)):
                cid = input(f"    [{idx+1}] Capsule ID (e.g. MY-01): ").strip() or f"C{idx+1}"
                title = input(f"    [{idx+1}] Short title: ").strip()
                content = input(f"    [{idx+1}] Exact fact/API/rule: ").strip()
                ex_q = input(f"    [{idx+1}] Example query: ").strip()
                caps.append(MemoryCapsule(cid, title, content, ex_q))
            embs = torch.from_numpy(bb.embed_texts([f"{c.title} {c.example_query}" for c in caps])).float()
            info = model.add_bank(name, embs, caps, embs, run_sleep_cycle=True)
            print(f"  Learned Bank {info['bank_id']} | tau_ood={info['tau_ood']:.4f} | frozen_intact={info['all_frozen_intact']}")
        else:
            q = line[4:].strip() if line.lower().startswith("ask ") else line
            ans, plan = _generate_live(bb, model, q)
            _print_turn(q, ans, plan)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen-OS-CMS live generative CLI demo.")
    parser.add_argument("--checkpoint", type=str, default=str(CKPT_PATH))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--n-ctx", type=int, default=2048)
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        print(f"Checkpoint not found: {ckpt}. Run benchmark_generative.py first.", file=sys.stderr)
        sys.exit(2)

    model = GenOSCMS.load_checkpoint(ckpt)
    bb = LlamaServerSparkBackbone(pooling="mean", n_ctx=args.n_ctx)
    try:
        if args.smoke_test:
            sys.exit(run_smoke_test(bb, model))
        interactive_loop(bb, model, ckpt)
    finally:
        bb.close()


if __name__ == "__main__":
    main()
