"""Interactive CLI demo for OS-CMS on live frozen Spark-X2.6-4B.

Lets you:
  1. Query the system task-free on any prompt (`query <text>`).
  2. Teach Spark-X2.6-4B a brand-new fact/rule bank live (`teach`), adding a new
     orthogonal sparse memory bank without modifying any frozen bank weights.
  3. Verify zero forgetting across earlier tasks and byte-identical SHA-256
     checksums on all previously frozen banks (`verify`).
  4. Directly inspect frozen base Spark-X2.6-4B output (`llm <text>`).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from backbone import BaseSparkBackbone, load_backbone
from benchmark_data import load_benchmark_tasks
from oscms_engine import OSCMSModel


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_CKPT = ROOT_DIR / "artifacts" / "oscms_checkpoint.pt"


def _print_prediction(model: OSCMSModel, emb: np.ndarray, text: str, embed_ms: float) -> dict:
    x = torch.from_numpy(emb).float()
    t0 = time.perf_counter()
    out = model.predict(x)
    route_ms = (time.perf_counter() - t0) * 1000.0

    pred_g = int(out["pred_global"][0].item())
    pred_b = int(out["pred_bank"][0].item())
    b_conf = float(out["bank_conf"][0].item()) * 100.0
    c_conf = float(out["cls_conf"][0].item()) * 100.0
    r_probs = out["route_probs"][0].cpu().numpy() * 100.0
    top_banks = np.argsort(-r_probs)[: min(3, len(r_probs))]
    top_str = ", ".join(f"Bank {int(b)}={r_probs[b]:.1f}%" for b in top_banks)
    label = model.get_label_name(pred_g)

    print(f"Query: {text}")
    print(f"  -> Predicted Label: {label} (global class {pred_g}, conf={c_conf:.1f}%)")
    print(f"  -> Routed Bank:     Bank {pred_b} (conf={b_conf:.1f}%) | top: [{top_str}]")
    print(f"  -> Latency:         backbone={embed_ms:.1f} ms | OS-CMS={route_ms:.2f} ms")
    return {"pred_global": pred_g, "pred_bank": pred_b, "label": label, "bank_conf": b_conf}


def _verify_earlier_tasks(
    backbone: BaseSparkBackbone, model: OSCMSModel, max_bank: int = 5
) -> dict[str, float]:
    tasks = load_benchmark_tasks()
    intact = model.verify_all_frozen_banks()
    print(f"Frozen-bank SHA-256 integrity: {'INTACT (0% drift)' if intact else 'CORRUPTED!'}")

    scores: dict[str, float] = {}
    num_eval = min(max_bank, len(tasks), len(model.banks))
    for t_id in range(num_eval):
        task = tasks[t_id]
        embs = backbone.embed_texts(
            [e.text for e in task.test], cache_tag=f"mean_task{task.task_id}_test"
        )
        xt = torch.from_numpy(embs).float()
        yt = torch.tensor([e.global_label for e in task.test], dtype=torch.long)
        out = model.predict(xt)
        acc = float((out["pred_global"] == yt).float().mean().item() * 100.0)
        r_acc = float((out["pred_bank"] == t_id).float().mean().item() * 100.0)
        scores[f"T{t_id}"] = acc
        print(f"  Task {t_id} ({task.name}): Acc={acc:.2f}% | Routing={r_acc:.2f}%")
    if scores:
        mean_acc = float(np.mean(list(scores.values())))
        print(f"  Mean across Tasks 0..{num_eval - 1}: {mean_acc:.2f}%")
    return scores


def _teach_new_bank(
    backbone: BaseSparkBackbone,
    model: OSCMSModel,
    label_a: str,
    examples_a: list[str],
    label_b: str,
    examples_b: list[str],
) -> dict:
    """Teach a brand-new binary rule/fact bank live using frozen Spark-X2.6-4B embeddings."""
    all_texts = examples_a + examples_b
    all_local = [0] * len(examples_a) + [1] * len(examples_b)
    base_cls = model.total_classes
    class_ids = [base_cls, base_cls + 1]
    all_global = [base_cls + c for c in all_local]

    t0 = time.perf_counter()
    embs = backbone.embed_texts(all_texts)
    emb_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    info = model.add_and_train_task(
        x_train=torch.from_numpy(embs).float(),
        y_local=torch.tensor(all_local, dtype=torch.long),
        y_global=torch.tensor(all_global, dtype=torch.long),
        class_ids=class_ids,
        label_names=[label_a, label_b],
        run_sleep_cycle=True,
    )
    train_s = time.perf_counter() - t1
    print(
        f"Learned NEW Bank {info['bank_id']} [{label_a}, {label_b}] in "
        f"embed={emb_s:.2f}s + OS-CMS={train_s:.3f}s | "
        f"checksum={info['checksum']}... | frozen_intact={info['all_frozen_intact']} | "
        f"max_ortho_frob={info['ortho']['max_frob_overlap']:.6f}"
    )
    return info


def run_smoke_test(backbone: BaseSparkBackbone, model: OSCMSModel) -> int:
    print("=== OS-CMS Live CLI Demo Smoke Test ===")
    print("\n[Step 1] Baseline verification BEFORE teaching new bank:")
    before = _verify_earlier_tasks(backbone, model)

    print("\n[Step 2] Teaching live NEW unseen rule bank (Bank 5: Culinary & Maritime Protocols):")
    label_a = "rule_maritime_buoyage"
    ex_a = [
        "Port-hand red lateral buoy marks the left side of the harbor channel when returning from sea.",
        "Flashing green starboard spar signals safe deep water clearance on the vessel's right bow.",
        "Cardinal east beacon displays two black cones pointing base-to-base warning of shallow shoals west.",
        "Safe-water spherical red-and-white striped mark denotes the midpoint of the fairway approach.",
    ]
    label_b = "rule_artisan_fermentation"
    ex_b = [
        "Cold-retard sourdough dough at 4 C for sixteen hours to deepen lactic acidity and blister the crust.",
        "Autolyse flour and water forty minutes before folding salt and levain to build extensible gluten.",
        "Score chilled boule with a razor lame at a thirty-degree angle so oven spring opens a clean ear.",
        "Feed stiff rye starter at a 1:2:2 ratio when ambient bakery humidity rises above seventy percent.",
    ]
    _teach_new_bank(backbone, model, label_a, ex_a, label_b, ex_b)

    print("\n[Step 3] Testing unseen paraphrased queries on the newly taught bank:")
    tests = [
        ("When steering inward from open ocean, keep the red lateral channel marker to port.", label_a),
        ("Chill the shaped sourdough loaf overnight before slashing the crust for oven spring.", label_b),
    ]
    new_hits = 0
    for txt, gold in tests:
        t0 = time.perf_counter()
        emb = backbone.embed_texts([txt])
        ms = (time.perf_counter() - t0) * 1000.0
        res = _print_prediction(model, emb, txt, ms)
        if res["label"] == gold:
            new_hits += 1
        else:
            print(f"    [MISS] expected {gold}, got {res['label']}")
    print(f"New unseen queries learned: {new_hits}/{len(tests)}")

    print("\n[Step 4] Verifying ZERO forgetting across earlier Tasks 0..4:")
    after = _verify_earlier_tasks(backbone, model)
    deltas = {k: round(after[k] - before[k], 2) for k in before}
    print(f"Retention deltas (after - before): {deltas}")
    ok = (new_hits == len(tests)) and model.verify_all_frozen_banks() and all(d >= -0.01 for d in deltas.values())
    print(f"DEMO SMOKE VERDICT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def interactive_loop(backbone: BaseSparkBackbone, model: OSCMSModel, ckpt_path: Path) -> None:
    print("\n=== OS-CMS Interactive Continual Learning CLI ===")
    print(f"Model: {backbone.model_id} | Active Banks: {len(model.banks)} | Classes: {model.total_classes}")
    print("Commands:")
    print("  query <text>       - Task-free prediction via Spark-X2.6-4B + OS-CMS")
    print("  teach              - Teach a new 2-class fact/rule bank live")
    print("  verify             - Verify SHA-256 frozen bank integrity & Tasks 0..4 accuracy")
    print("  llm <text>         - Direct zero-shot thinking-OFF Spark-X2.6-4B output")
    print("  status             - Show banks, buffer size, and checksums")
    print("  save               - Persist updated OS-CMS checkpoint")
    print("  quit               - Exit\n")

    while True:
        try:
            line = input("oscms> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not line:
            continue
        if line.lower() in ("quit", "exit"):
            break
        if line.lower() == "status":
            print(f"Active banks: {len(model.banks)} | Total classes: {model.total_classes} | Buffer: {model.buffer.total_samples()} samples")
            print(f"Frozen integrity intact: {model.verify_all_frozen_banks()}")
            for b in model.banks:
                print(f"  Bank {b.bank_id}: classes={b.label_names} | sha256={b._checksum[:16]}...")
        elif line.lower() == "verify":
            _verify_earlier_tasks(backbone, model)
        elif line.lower() == "save":
            model.save_checkpoint(ckpt_path)
            print(f"Saved checkpoint to {ckpt_path}")
        elif line.lower().startswith("query "):
            text = line[6:].strip()
            t0 = time.perf_counter()
            emb = backbone.embed_texts([text])
            ms = (time.perf_counter() - t0) * 1000.0
            _print_prediction(model, emb, text, ms)
        elif line.lower().startswith("llm "):
            text = line[4:].strip()
            out, s = backbone.generate_thinking_off(text, max_tokens=64)
            print(f"[Base Spark-X2.6-4B, thinking OFF, {s:.2f}s]: {out}")
        elif line.lower() == "teach":
            label_a = input("  Class A label name: ").strip()
            raw_a = input("  Class A examples (separated by ';;'): ").strip()
            label_b = input("  Class B label name: ").strip()
            raw_b = input("  Class B examples (separated by ';;'): ").strip()
            ex_a = [s.strip() for s in raw_a.split(";;") if s.strip()]
            ex_b = [s.strip() for s in raw_b.split(";;") if s.strip()]
            if not label_a or not label_b or len(ex_a) < 2 or len(ex_b) < 2:
                print("  Provide both label names and at least 2 examples per class.")
                continue
            _teach_new_bank(backbone, model, label_a, ex_a, label_b, ex_b)
        else:
            # Default: treat raw line as a task-free query
            t0 = time.perf_counter()
            emb = backbone.embed_texts([line])
            ms = (time.perf_counter() - t0) * 1000.0
            _print_prediction(model, emb, line, ms)


def main() -> None:
    parser = argparse.ArgumentParser(description="OS-CMS interactive CLI demo.")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--track", choices=["auto", "A", "B"], default="auto")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}. Run train_continual.py first.", file=sys.stderr)
        sys.exit(2)

    model = OSCMSModel.load_checkpoint(ckpt_path)
    backbone = load_backbone(args.track)
    try:
        if args.smoke_test:
            code = run_smoke_test(backbone, model)
            sys.exit(code)
        interactive_loop(backbone, model, ckpt_path)
    finally:
        backbone.close()


if __name__ == "__main__":
    main()
