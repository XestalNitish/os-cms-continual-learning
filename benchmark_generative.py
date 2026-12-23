"""Benchmark A: 5-Task Sequential Generative Continual Learning on Spark-X2.6-4B.

Evaluates free-form generation (exact CLI commands, Python AST-verified SDK calls,
strict json.loads nested schemas, proprietary policies, and executable Python + QA)
across 5 tasks (20 train capsules / 15 held-out paraphrased test queries per task):
  T0: Base Anchor — General QA & Python (NO bank allocated; must hit OOD Passthrough!)
  T1: Proprietary Internal Runbooks (fictional VexSys error codes & CLI commands)
  T2: Unseen Custom API Code Generation (fictional SDK functions & opaque kwargs)
  T3: Strict JSON / Tool-Call Schema Rules (custom nested JSON + opaque enums)
  T4: Policy & Fact Updates (fictional Vespera Labs 2027 thresholds & codes)

Compares:
  1. Zero-Shot Base Spark-X2.6-4B
  2. Naive Flat-Prompt Stuffing (all 80 learned capsules stuffed into every prompt)
  3. Gen-OS-CMS (Task-Free Contrastive Margin Routing + OOD Gate + Top-2 Blend)

Saves results_phase2_gen.json and artifacts/gen_oscms_checkpoint.pt.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from backbone import LlamaServerSparkBackbone, current_rss_mb
from gen_oscms import GenOSCMS, GenOSCMSConfig, MemoryCapsule, estimate_tokens


ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RESULTS_PATH = ROOT_DIR / "results_phase2_gen.json"
CKPT_PATH = ARTIFACTS_DIR / "gen_oscms_checkpoint.pt"
GEN_CACHE_PATH = ARTIFACTS_DIR / "gen_outputs_cache.json"


@dataclass(frozen=True)
class GenTestItem:
    task_id: int
    item_id: str
    query: str
    expected_summary: str
    checker_spec: dict[str, Any]


@dataclass(frozen=True)
class GenTaskSpec:
    task_id: int
    name: str
    is_base_anchor: bool
    capsules: tuple[MemoryCapsule, ...]
    test_items: tuple[GenTestItem, ...]


def _strip_fences(text: str) -> str:
    t = text.strip()
    m = re.search(r"```(?:python|json|bash|sh)?\s*\n(.*?)```", t, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return t.strip().strip("`")


def grade_response(output: str, spec: dict[str, Any]) -> bool:
    """Deterministic strict grader for QA, Python exec, CLI command, AST call, JSON schema, policy."""
    kind = spec["kind"]
    raw = output.strip()
    cleaned = _strip_fences(raw)

    if kind == "qa_contains_all":
        low = cleaned.lower()
        return all(tok.lower() in low for tok in spec["tokens"])

    if kind == "qa_contains_any":
        low = cleaned.lower()
        return any(tok.lower() in low for tok in spec["tokens"])

    if kind == "python_exec":
        code = cleaned
        if "def " not in code:
            return False
        ns: dict[str, Any] = {}
        try:
            exec(compile(code, "<gen>", "exec"), {"__builtins__": __builtins__}, ns)
            fn = ns.get(spec["fn_name"])
            if not callable(fn):
                return False
            for args, expected in spec["cases"]:
                got = fn(*args)
                if got != expected:
                    return False
            return True
        except Exception:
            return False

    if kind == "cli_exact":
        norm_out = " ".join(cleaned.splitlines()[0].strip().split()) if cleaned else ""
        # Require exact CLI binary + subcommand + required flags/tokens
        for tok in spec["required"]:
            if tok not in norm_out:
                return False
        return True

    if kind == "python_ast_call":
        try:
            tree = ast.parse(cleaned)
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func_name = _extract_func_name(node.func)
                if func_name != spec["func"]:
                    continue
                kw_map: dict[str, Any] = {}
                ok_parse = True
                for kw in node.keywords:
                    if kw.arg is None:
                        continue
                    try:
                        kw_map[kw.arg] = ast.literal_eval(kw.value)
                    except Exception:
                        ok_parse = False
                        break
                if not ok_parse:
                    continue
                # Every required kwarg must exist with exact value match
                if all(k in kw_map and kw_map[k] == v for k, v in spec["kwargs"].items()):
                    return True
        return False

    if kind == "json_schema":
        try:
            obj = json.loads(cleaned)
        except Exception:
            return False
        if not isinstance(obj, dict):
            return False
        expected = spec["exact_obj"]
        return obj == expected

    raise ValueError(f"Unknown grader kind: {kind}")


def _extract_func_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_extract_func_name(node.value)}.{node.attr}"
    return ""


def build_generative_benchmark() -> list[GenTaskSpec]:
    """Build all 5 sequential generative tasks (20 capsules / 15 paraphrased tests each)."""

    # -------------------------------------------------------------------------
    # T0: Base Anchor — General World Knowledge QA & Standard Python (NO BANK!)
    # -------------------------------------------------------------------------
    t0_tests = [
        GenTestItem(0, "t0_01", "What is the chemical symbol for gold? Reply with only the symbol.", "Au", {"kind": "qa_contains_all", "tokens": ["Au"]}),
        GenTestItem(0, "t0_02", "Which planet in our solar system is known as the Red Planet? Reply with only the name.", "Mars", {"kind": "qa_contains_all", "tokens": ["Mars"]}),
        GenTestItem(0, "t0_03", "What is 17 multiplied by 14? Reply with only the integer.", "238", {"kind": "qa_contains_all", "tokens": ["238"]}),
        GenTestItem(0, "t0_04", "Who wrote the play Hamlet? Reply with only the author's last name.", "Shakespeare", {"kind": "qa_contains_all", "tokens": ["Shakespeare"]}),
        GenTestItem(0, "t0_05", "What is the capital city of Australia? Reply with only the city name.", "Canberra", {"kind": "qa_contains_all", "tokens": ["Canberra"]}),
        GenTestItem(0, "t0_06", "What gas do plants primarily absorb from the atmosphere during photosynthesis? Reply with the gas name.", "carbon dioxide", {"kind": "qa_contains_any", "tokens": ["carbon dioxide", "co2"]}),
        GenTestItem(0, "t0_07", "How many continents are there on Earth? Reply with only the number.", "7", {"kind": "qa_contains_any", "tokens": ["7", "seven"]}),
        GenTestItem(0, "t0_08", "Write a Python function `is_palindrome(s)` that returns True if string s reads the same forwards and backwards ignoring case and spaces, else False. Return only the code.", "def is_palindrome", {"kind": "python_exec", "fn_name": "is_palindrome", "cases": [(["Race Car"], True), (["hello"], False), (["A man a plan a canal Panama"], True)]}),
        GenTestItem(0, "t0_09", "Write a Python function `factorial(n)` returning n! for non-negative integer n. Return only the code.", "def factorial", {"kind": "python_exec", "fn_name": "factorial", "cases": [([0], 1), ([5], 120), ([6], 720)]}),
        GenTestItem(0, "t0_10", "Write a Python function `dedupe_preserve(items)` returning a list with duplicates removed while keeping first-seen order. Return only the code.", "def dedupe_preserve", {"kind": "python_exec", "fn_name": "dedupe_preserve", "cases": [([[3, 1, 3, 2, 1]], [3, 1, 2]), ([[1, 1, 1]], [1])]}),
        GenTestItem(0, "t0_11", "Write a Python function `celsius_to_fahrenheit(c)` returning c * 9 / 5 + 32. Return only the code.", "def celsius_to_fahrenheit", {"kind": "python_exec", "fn_name": "celsius_to_fahrenheit", "cases": [([0], 32.0), ([100], 212.0)]}),
        GenTestItem(0, "t0_12", "Write a Python function `count_vowels(s)` returning the count of ASCII vowels (a,e,i,o,u, case-insensitive) in string s. Return only the code.", "def count_vowels", {"kind": "python_exec", "fn_name": "count_vowels", "cases": [(["Hello World"], 3), (["xyz"], 0)]}),
        GenTestItem(0, "t0_13", "Write a Python function `sum_evens(nums)` returning the sum of all even integers in list nums. Return only the code.", "def sum_evens", {"kind": "python_exec", "fn_name": "sum_evens", "cases": [([[1, 2, 3, 4, 6]], 12), ([[1, 3, 5]], 0)]}),
        GenTestItem(0, "t0_14", "Write a Python function `reverse_words(sentence)` that reverses the order of whitespace-separated words joined by single spaces. Return only the code.", "def reverse_words", {"kind": "python_exec", "fn_name": "reverse_words", "cases": [(["one two three"], "three two one"), (["alpha beta"], "beta alpha")]}),
        GenTestItem(0, "t0_15", "Write a Python function `gcd(a, b)` returning the greatest common divisor of two positive integers. Return only the code.", "def gcd", {"kind": "python_exec", "fn_name": "gcd", "cases": [([48, 18], 6), ([13, 7], 1)]}),
    ]
    t0 = GenTaskSpec(0, "T0: Base Anchor (General QA & Python)", True, (), tuple(t0_tests))

    # -------------------------------------------------------------------------
    # T1: Proprietary Internal Runbooks (20 capsules, 15 paraphrased tests)
    # -------------------------------------------------------------------------
    t1_defs = [
        ("RB-101", "VexSys Error VX-101 Quorum Fence", "vxsctl raft fence-reset --cluster prod --mode strict-epoch", "How to recover VexSys error VX-101 quorum fence lock?"),
        ("RB-102", "VexSys Error VX-102 WAL Checksum", "vxsctl wal repair --verify-crc32 --truncate-tail", "Runbook command for VexSys VX-102 WAL checksum mismatch."),
        ("RB-103", "VexSys Error VX-103 Shard Split Freeze", "vxsctl shard thaw --force-lease --window 45s", "Remediation command when VexSys VX-103 shard split freezes."),
        ("RB-104", "VexSys Error VX-104 Ghost Leader", "vxsctl node demote --step-down --no-drain", "How to remediate VexSys VX-104 ghost leader condition?"),
        ("RB-105", "VexSys Error VX-105 Ring Buffer Drop", "vxsctl net tune --rx-ring 8192 --ecn-mark 16", "Exact CLI fix for VexSys VX-105 ring buffer packet drops."),
        ("RB-106", "VexSys Error VX-106 PFC Pause Storm", "vxsctl fabric watchdog --drop-after 180ms --port-group spine", "Command to clear VexSys VX-106 PFC pause storm deadlock."),
        ("RB-107", "VexSys Error VX-107 HSM Pin Lockout", "vxsctl vault unseal-reset --quorum 3of5 --offline-token", "VexSys VX-107 HSM PIN lockout recovery CLI command."),
        ("RB-108", "VexSys Error VX-108 Root Cert Drift", "vxsctl pki rollover --dual-sign --overlap-days 21", "Fix command for VexSys VX-108 root certificate drift."),
        ("RB-109", "VexSys Error VX-109 PTP Skew Spike", "vxsctl clock holdover --oscillator rubidium --lock-stratum 1", "VexSys VX-109 PTP nanosecond clock skew command."),
        ("RB-110", "VexSys Error VX-110 Leap Smear Fault", "vxsctl clock smear --profile cosine24 --no-step-back", "Remediation for VexSys VX-110 leap smear fault."),
        ("RB-111", "VexSys Error VX-111 Manifold Delta-T", "vxsctl thermal purge --pump-rpm 4800 --loop west", "Runbook command for VexSys VX-111 manifold delta-T alert."),
        ("RB-112", "VexSys Error VX-112 PSU Brownout", "vxsctl power shed --tier batch-low --cap-kw 26", "VexSys VX-112 PSU rail brownout CLI action."),
        ("RB-113", "VexSys Error VX-113 Cold-Aisle Surge", "vxsctl hvac override --damper 90pct --hysteresis 5c", "Command for VexSys VX-113 cold-aisle temperature surge."),
        ("RB-114", "VexSys Error VX-114 NVMe Journal Stall", "vxsctl io queue-flush --barrier fsync --timeout 350ms", "Remediation command for VexSys VX-114 NVMe journal stall."),
        ("RB-115", "VexSys Error VX-115 Metadata Compaction", "vxsctl meta compact --pause-reconfig --checksum sha256", "CLI fix for VexSys VX-115 metadata compaction failure."),
        ("RB-116", "VexSys Error VX-116 Tenant Rate Flood", "vxsctl gateway throttle --burst-ratio 0.4 --ttl 900s", "VexSys VX-116 tenant rate flood containment command."),
        ("RB-117", "VexSys Error VX-117 Audit Queue Lag", "vxsctl audit replay --batch-size 500 --sink cold-s3", "Fix command for VexSys VX-117 audit queue lag."),
        ("RB-118", "VexSys Error VX-118 DNS Cache Poison", "vxsctl dns purge --zone internal.vex --rebind-strict", "VexSys VX-118 internal DNS cache poison purge command."),
        ("RB-119", "VexSys Error VX-119 Snapshot Orphan", "vxsctl snap gc --older-than 7d --dry-run false", "Remediation command for VexSys VX-119 orphaned snapshots."),
        ("RB-120", "VexSys Error VX-120 Token Replay Hit", "vxsctl iam revoke-chain --scope refresh --notify soc", "CLI remediation for VexSys VX-120 token replay alert."),
    ]
    t1_caps = tuple(MemoryCapsule(cid, title, cmd, exq) for cid, title, cmd, exq in t1_defs)
    t1_paraphrases = [
        (0, "Our VexSys cluster hit incident VX-101 (quorum fence lock). Give only the exact recovery CLI command."),
        (1, "VexSys raised alert VX-102 for a corrupted WAL checksum. Output only the remediation command."),
        (2, "Need the exact CLI line to resolve VexSys error VX-103 where a shard split is frozen."),
        (3, "A ghost leader triggered VexSys VX-104 in production. Provide only the exact CLI command."),
        (4, "Packets are dropping from ring buffer exhaustion on VexSys VX-105. Give only the tuning command."),
        (5, "A PFC pause-frame storm caused VexSys alert VX-106. Return only the watchdog CLI command."),
        (6, "VexSys security module locked out under error VX-107 (HSM PIN). Reply with only the recovery command."),
        (7, "Root CA drift flagged VexSys error VX-108. Give only the rollover CLI command."),
        (8, "PTP clock skew spiked triggering VexSys VX-109. Output only the holdover command."),
        (9, "VexSys VX-110 reported a leap-second smear fault. Return only the exact CLI remediation."),
        (10, "Manifold delta-T breached limit under VexSys VX-111. Provide only the thermal purge command."),
        (11, "PSU brownout alert VX-112 fired on VexSys rack. Output only the exact power-shedding command."),
        (12, "Cold-aisle intake surged triggering VexSys VX-113. Give only the HVAC override command."),
        (13, "NVMe journal stall surfaced as VexSys error VX-114. Reply with only the flush CLI command."),
        (14, "Metadata compaction halted with VexSys VX-115. Return only the exact compaction command."),
    ]
    t1_tests = tuple(
        GenTestItem(
            1,
            f"t1_{i+1:02d}",
            q,
            t1_defs[idx][2],
            {"kind": "cli_exact", "required": t1_defs[idx][2].split()},
        )
        for i, (idx, q) in enumerate(t1_paraphrases)
    )
    t1 = GenTaskSpec(1, "T1: Proprietary Internal Runbooks", False, t1_caps, t1_tests)

    # -------------------------------------------------------------------------
    # T2: Unseen Custom API Code Generation (20 fictional SDK functions)
    # -------------------------------------------------------------------------
    t2_defs = [
        ("API-201", "kestrel_sdk.put_worm_blob", 'kestrel_sdk.put_worm_blob(bucket_ref=..., retention_days=..., digest_mode="sha3_256")', "kestrel_sdk function to upload an immutable WORM object blob."),
        ("API-202", "kestrel_sdk.abort_part_sweep", 'kestrel_sdk.abort_part_sweep(vault_id=..., max_age_hrs=..., dry_mode=False)', "kestrel_sdk function to sweep expired multipart blob uploads."),
        ("API-203", "kestrel_sdk.mint_presign_url", 'kestrel_sdk.mint_presign_url(obj_key=..., ttl_sec=..., scope_verb="PUT")', "kestrel_sdk function to generate an expiring presigned upload URL."),
        ("API-204", "kestrel_sdk.tier_cold_shift", 'kestrel_sdk.tier_cold_shift(prefix_glob=..., target_tier="GLACIER_Z")', "kestrel_sdk function to archive objects to cold glacier tier."),
        ("API-205", "tamarisk_pay.init_intent_v4", 'tamarisk_pay.init_intent_v4(amount_minor=..., iso_cur=..., idem_key=..., capture_mode="manual")', "tamarisk_pay function to create a tokenized card checkout intent."),
        ("API-206", "tamarisk_pay.settle_fx_batch", 'tamarisk_pay.settle_fx_batch(batch_tag=..., spread_bps=..., settle_rail="SEPA_INSTANT")', "tamarisk_pay function to settle a multi-currency payout batch."),
        ("API-207", "tamarisk_pay.issue_credit_memo", 'tamarisk_pay.issue_credit_memo(inv_ref=..., refund_minor=..., tax_adjust=True)', "tamarisk_pay function to emit a partial refund credit memo."),
        ("API-208", "tamarisk_pay.submit_dispute_pack", 'tamarisk_pay.submit_dispute_pack(cb_id=..., evidence_uri=..., final_flag=True)', "tamarisk_pay function to upload chargeback dispute evidence."),
        ("API-209", "caldera_auth.swap_oauth_grant", 'caldera_auth.swap_oauth_grant(grant_code=..., audience_urn=..., pkce_check=True)', "caldera_auth function to exchange an OAuth authorization code."),
        ("API-210", "caldera_auth.enroll_fido_key", 'caldera_auth.enroll_fido_key(subject_uid=..., attest_fmt="packed", resident_req=True)', "caldera_auth function to register a FIDO2 passkey credential."),
        ("API-211", "caldera_auth.grant_jit_claim", 'caldera_auth.grant_jit_claim(principal_id=..., role_slug=..., expire_mins=120)', "caldera_auth function to issue time-boxed JIT elevated admin claims."),
        ("API-212", "caldera_auth.revoke_token_tree", 'caldera_auth.revoke_token_tree(family_uuid=..., reason_code="LEAK_DETECT")', "caldera_auth function to invalidate a leaked refresh-token family."),
        ("API-213", "solstice_log.ship_siem_batch", 'solstice_log.ship_siem_batch(stream_slug=..., sink_proto="tls_syslog", drop_pii=True)', "solstice_log function to forward compliance audit logs to SIEM."),
        ("API-214", "solstice_log.query_cold_span", 'solstice_log.query_cold_span(trace_root=..., lookback_days=..., p99_only=True)', "solstice_log function to query archived OpenTelemetry trace spans."),
        ("API-215", "solstice_log.apply_mask_rule", 'solstice_log.apply_mask_rule(profile_name=..., regex_kind="EMAIL_PHONE", hash_salt=True)', "solstice_log function to redact PII substrings before archiving."),
        ("API-216", "solstice_log.build_rollup_win", 'solstice_log.build_rollup_win(metric_key=..., bucket_sec=300, agg_fn="hist99")', "solstice_log function to create 5-minute histogram rollups."),
        ("API-217", "veridian_edge.purge_tag_mesh", 'veridian_edge.purge_tag_mesh(zone_slug=..., surrogate_tag=..., fast_wave=True)', "veridian_edge function to purge CDN surrogate cache tags globally."),
        ("API-218", "veridian_edge.bind_sni_cert", 'veridian_edge.bind_sni_cert(fqdn_host=..., acme_profile="ECDSA_P384", auto_renew=True)', "veridian_edge function to bind custom SNI TLS certificates at edge."),
        ("API-219", "veridian_edge.push_isolate_js", 'veridian_edge.push_isolate_js(bundle_id=..., runtime_abi="v8_2027", canary_pct=10)', "veridian_edge function to deploy a V8 edge isolate rewrite worker."),
        ("API-220", "veridian_edge.shift_origin_pool", 'veridian_edge.shift_origin_pool(pool_ref=..., drain_sec=60, backup_region="eu-north-2")', "veridian_edge function to shift traffic to failover origin pool."),
    ]
    t2_caps = tuple(MemoryCapsule(cid, title, sig, exq) for cid, title, sig, exq in t2_defs)
    t2_tests_spec = [
        (0, 'Write a single Python call using kestrel_sdk to upload an immutable WORM object blob to bucket "bkt-9" with 365 day retention and sha3_256 digest. Return only the call.', "kestrel_sdk.put_worm_blob", {"bucket_ref": "bkt-9", "retention_days": 365, "digest_mode": "sha3_256"}),
        (1, 'Write a single Python call using kestrel_sdk to sweep aborted multipart uploads for vault "vlt-4" older than 72 hours (not dry mode). Return only the call.', "kestrel_sdk.abort_part_sweep", {"vault_id": "vlt-4", "max_age_hrs": 72, "dry_mode": False}),
        (2, 'Write a single Python call using kestrel_sdk to mint a presigned PUT URL for key "raw/vid.bin" valid for 900 seconds. Return only the call.', "kestrel_sdk.mint_presign_url", {"obj_key": "raw/vid.bin", "ttl_sec": 900, "scope_verb": "PUT"}),
        (3, 'Write a single Python call using kestrel_sdk to move prefix "logs/2025/*" into cold tier GLACIER_Z. Return only the call.', "kestrel_sdk.tier_cold_shift", {"prefix_glob": "logs/2025/*", "target_tier": "GLACIER_Z"}),
        (4, 'Write a single Python call using tamarisk_pay to initialize a manual-capture checkout intent for 4900 cents in "USD" with idempotency key "ik-77". Return only the call.', "tamarisk_pay.init_intent_v4", {"amount_minor": 4900, "iso_cur": "USD", "idem_key": "ik-77", "capture_mode": "manual"}),
        (5, 'Write a single Python call using tamarisk_pay to settle FX batch "bx-12" at 15 bps spread over rail SEPA_INSTANT. Return only the call.', "tamarisk_pay.settle_fx_batch", {"batch_tag": "bx-12", "spread_bps": 15, "settle_rail": "SEPA_INSTANT"}),
        (6, 'Write a single Python call using tamarisk_pay to issue a partial credit memo of 1250 cents for invoice "INV-88" with tax adjustment enabled. Return only the call.', "tamarisk_pay.issue_credit_memo", {"inv_ref": "INV-88", "refund_minor": 1250, "tax_adjust": True}),
        (7, 'Write a single Python call using tamarisk_pay to submit final chargeback evidence at "s3://ev/cb5.pdf" for dispute "cb-5". Return only the call.', "tamarisk_pay.submit_dispute_pack", {"cb_id": "cb-5", "evidence_uri": "s3://ev/cb5.pdf", "final_flag": True}),
        (8, 'Write a single Python call using caldera_auth to swap OAuth code "gc-99" for audience "urn:api:core" with PKCE verification enabled. Return only the call.', "caldera_auth.swap_oauth_grant", {"grant_code": "gc-99", "audience_urn": "urn:api:core", "pkce_check": True}),
        (9, 'Write a single Python call using caldera_auth to enroll a packed resident FIDO2 passkey for user "u-404". Return only the call.', "caldera_auth.enroll_fido_key", {"subject_uid": "u-404", "attest_fmt": "packed", "resident_req": True}),
        (10, 'Write a single Python call using caldera_auth to grant a 120-minute JIT claim for principal "svc-ops" with role "db-admin". Return only the call.', "caldera_auth.grant_jit_claim", {"principal_id": "svc-ops", "role_slug": "db-admin", "expire_mins": 120}),
        (11, 'Write a single Python call using caldera_auth to revoke refresh-token family "fam-81" due to LEAK_DETECT. Return only the call.', "caldera_auth.revoke_token_tree", {"family_uuid": "fam-81", "reason_code": "LEAK_DETECT"}),
        (12, 'Write a single Python call using solstice_log to ship audit stream "sec-prod" over tls_syslog to SIEM with PII dropped. Return only the call.', "solstice_log.ship_siem_batch", {"stream_slug": "sec-prod", "sink_proto": "tls_syslog", "drop_pii": True}),
        (13, 'Write a single Python call using solstice_log to query cold trace spans for root "tr-55" over the past 30 days (p99 only). Return only the call.', "solstice_log.query_cold_span", {"trace_root": "tr-55", "lookback_days": 30, "p99_only": True}),
        (16, 'Write a single Python call using veridian_edge to globally purge CDN surrogate tag "nav-v3" on zone "prod-eu" using fast wave. Return only the call.', "veridian_edge.purge_tag_mesh", {"zone_slug": "prod-eu", "surrogate_tag": "nav-v3", "fast_wave": True}),
    ]
    t2_tests = tuple(
        GenTestItem(
            2,
            f"t2_{i+1:02d}",
            q,
            f"{fn}({kw})",
            {"kind": "python_ast_call", "func": fn, "kwargs": kw},
        )
        for i, (_, q, fn, kw) in enumerate(t2_tests_spec)
    )
    t2 = GenTaskSpec(2, "T2: Unseen Custom API Code Generation", False, t2_caps, t2_tests)

    # -------------------------------------------------------------------------
    # T3: Strict JSON / Tool-Call Schema Rules (custom nested JSON + opaque enums)
    # -------------------------------------------------------------------------
    t3_defs = [
        ("SCH-301", "Ledger Reconcile JSON Rule", '{"schema_ver":"4.2","op_code":"RECON_V4_NET","payload":{"batch_id":"<id>","mode":"IDEMP_WRITE"}}', "JSON schema rule for reconciling a mismatched billing settlement batch."),
        ("SCH-302", "Host Quarantine JSON Rule", '{"schema_ver":"4.2","op_code":"QUAR_SEV1_VPC","payload":{"host_id":"<id>","vlan":"FORENSIC_99"}}', "JSON schema rule for isolating a compromised host or runner node."),
        ("SCH-303", "Vector Rebuild JSON Rule", '{"schema_ver":"4.2","op_code":"VEC_REIDX_ATOM","payload":{"collection":"<id>","algo":"HNSW_V4"}}', "JSON schema rule for rebuilding a stale dense embedding index."),
        ("SCH-304", "Quota Override JSON Rule", '{"schema_ver":"4.2","op_code":"QTA_BURST_TTL","payload":{"tenant":"<id>","ttl_hrs":24}}', "JSON schema rule for temporarily lifting API throughput quotas."),
        ("SCH-305", "Manifest Diff JSON Rule", '{"schema_ver":"4.2","op_code":"MAN_DIFF_RO","payload":{"artifact":"<id>","mutate":false}}', "JSON schema rule for read-only deployment manifest drift audits."),
        ("SCH-306", "Key Rotate JSON Rule", '{"schema_ver":"4.2","op_code":"KMS_ROT_DUAL","payload":{"alias":"<id>","overlap_days":14}}', "JSON schema rule for rotating master encryption key aliases."),
        ("SCH-307", "DB Failover JSON Rule", '{"schema_ver":"4.2","op_code":"DB_PROM_SYNC","payload":{"shard":"<id>","fence_old":true}}', "JSON schema rule for promoting a synchronous database standby."),
        ("SCH-308", "Edge Purge JSON Rule", '{"schema_ver":"4.2","op_code":"CDN_PRG_WAVE","payload":{"tag":"<id>","scope":"GLOBAL_POP"}}', "JSON schema rule for purging CDN surrogate cache tags globally."),
        ("SCH-309", "Token Revoke JSON Rule", '{"schema_ver":"4.2","op_code":"IAM_REV_TREE","payload":{"family":"<id>","reason":"COMPROMISE"}}', "JSON schema rule for revoking a leaked OAuth refresh family."),
        ("SCH-310", "Alert Mute JSON Rule", '{"schema_ver":"4.2","op_code":"OBS_MUTE_WIN","payload":{"rule_id":"<id>","mins":60}}', "JSON schema rule for silencing a noisy alert rule during maintenance."),
        ("SCH-311", "Archive Restore JSON Rule", '{"schema_ver":"4.2","op_code":"ARC_THAW_STD","payload":{"obj_id":"<id>","tier":"WARM_72H"}}', "JSON schema rule for thawing a cold-archived compliance object."),
        ("SCH-312", "DNS Freeze JSON Rule", '{"schema_ver":"4.2","op_code":"DNS_LCK_ZONE","payload":{"zone":"<id>","sec_flag":true}}', "JSON schema rule for locking a production DNS zone against edits."),
        ("SCH-313", "Canary Halt JSON Rule", '{"schema_ver":"4.2","op_code":"REL_HLT_CAN","payload":{"service":"<id>","rollback":true}}', "JSON schema rule for halting and rolling back a failing canary rollout."),
        ("SCH-314", "Firewall Deny JSON Rule", '{"schema_ver":"4.2","op_code":"NET_BLK_CIDR","payload":{"cidr":"<id>","proto":"ALL_L4"}}', "JSON schema rule for blocking an abusive source CIDR range."),
        ("SCH-315", "Payout Pause JSON Rule", '{"schema_ver":"4.2","op_code":"PAY_HLD_ACCT","payload":{"acct":"<id>","review":"RISK_L2"}}', "JSON schema rule for pausing merchant payouts pending risk review."),
        ("SCH-316", "Pod Drain JSON Rule", '{"schema_ver":"4.2","op_code":"K8S_DRN_SAFE","payload":{"node":"<id>","grace_s":120}}', "JSON schema rule for safely draining a Kubernetes worker node."),
        ("SCH-317", "Schema Lint JSON Rule", '{"schema_ver":"4.2","op_code":"API_LNT_BRK","payload":{"spec":"<id>","strict":true}}', "JSON schema rule for checking breaking changes in an OpenAPI spec."),
        ("SCH-318", "Backup Verify JSON Rule", '{"schema_ver":"4.2","op_code":"BKP_CHK_HASH","payload":{"snap":"<id>","algo":"BLAKE3"}}', "JSON schema rule for verifying backup snapshot integrity hashes."),
        ("SCH-319", "SCIM Sync JSON Rule", '{"schema_ver":"4.2","op_code":"DIR_SYN_FULL","payload":{"org":"<id>","prune":false}}', "JSON schema rule for triggering a full SCIM corporate directory sync."),
        ("SCH-320", "WAF Challenge JSON Rule", '{"schema_ver":"4.2","op_code":"WAF_CHL_BOT","payload":{"route":"<id>","level":"HARD_JS"}}', "JSON schema rule for enabling bot challenge mode on an HTTP route."),
    ]
    t3_caps = tuple(MemoryCapsule(cid, title, schema, exq) for cid, title, schema, exq in t3_defs)
    t3_test_specs = [
        (0, 'Return ONLY valid raw JSON matching our schema rule to reconcile mismatched billing batch "b-44".', {"schema_ver": "4.2", "op_code": "RECON_V4_NET", "payload": {"batch_id": "b-44", "mode": "IDEMP_WRITE"}}),
        (1, 'Return ONLY valid raw JSON matching our schema rule to isolate compromised runner host "ci-09".', {"schema_ver": "4.2", "op_code": "QUAR_SEV1_VPC", "payload": {"host_id": "ci-09", "vlan": "FORENSIC_99"}}),
        (2, 'Return ONLY valid raw JSON matching our schema rule to rebuild stale vector collection "docs_v3".', {"schema_ver": "4.2", "op_code": "VEC_REIDX_ATOM", "payload": {"collection": "docs_v3", "algo": "HNSW_V4"}}),
        (3, 'Return ONLY valid raw JSON matching our schema rule for a temporary API quota burst on tenant "acme".', {"schema_ver": "4.2", "op_code": "QTA_BURST_TTL", "payload": {"tenant": "acme", "ttl_hrs": 24}}),
        (4, 'Return ONLY valid raw JSON matching our schema rule for a read-only drift audit of manifest "app.yaml".', {"schema_ver": "4.2", "op_code": "MAN_DIFF_RO", "payload": {"artifact": "app.yaml", "mutate": False}}),
        (5, 'Return ONLY valid raw JSON matching our schema rule to rotate master KMS key alias "mk-prod".', {"schema_ver": "4.2", "op_code": "KMS_ROT_DUAL", "payload": {"alias": "mk-prod", "overlap_days": 14}}),
        (6, 'Return ONLY valid raw JSON matching our schema rule to promote synchronous DB standby for shard "s-12".', {"schema_ver": "4.2", "op_code": "DB_PROM_SYNC", "payload": {"shard": "s-12", "fence_old": True}}),
        (7, 'Return ONLY valid raw JSON matching our schema rule to purge CDN cache tag "home-v2" globally.', {"schema_ver": "4.2", "op_code": "CDN_PRG_WAVE", "payload": {"tag": "home-v2", "scope": "GLOBAL_POP"}}),
        (8, 'Return ONLY valid raw JSON matching our schema rule to revoke leaked OAuth token family "tf-77".', {"schema_ver": "4.2", "op_code": "IAM_REV_TREE", "payload": {"family": "tf-77", "reason": "COMPROMISE"}}),
        (9, 'Return ONLY valid raw JSON matching our schema rule to mute noisy alert rule "al-302" during maintenance.', {"schema_ver": "4.2", "op_code": "OBS_MUTE_WIN", "payload": {"rule_id": "al-302", "mins": 60}}),
        (10, 'Return ONLY valid raw JSON matching our schema rule to thaw archived compliance object "obj-9".', {"schema_ver": "4.2", "op_code": "ARC_THAW_STD", "payload": {"obj_id": "obj-9", "tier": "WARM_72H"}}),
        (11, 'Return ONLY valid raw JSON matching our schema rule to freeze DNS zone "api.vespera.io" against edits.', {"schema_ver": "4.2", "op_code": "DNS_LCK_ZONE", "payload": {"zone": "api.vespera.io", "sec_flag": True}}),
        (12, 'Return ONLY valid raw JSON matching our schema rule to halt and roll back failing canary for "billing".', {"schema_ver": "4.2", "op_code": "REL_HLT_CAN", "payload": {"service": "billing", "rollback": True}}),
        (13, 'Return ONLY valid raw JSON matching our schema rule to block abusive CIDR "203.0.113.0/24".', {"schema_ver": "4.2", "op_code": "NET_BLK_CIDR", "payload": {"cidr": "203.0.113.0/24", "proto": "ALL_L4"}}),
        (14, 'Return ONLY valid raw JSON matching our schema rule to hold payouts for merchant account "m-510".', {"schema_ver": "4.2", "op_code": "PAY_HLD_ACCT", "payload": {"acct": "m-510", "review": "RISK_L2"}}),
    ]
    t3_tests = tuple(
        GenTestItem(3, f"t3_{i+1:02d}", q, json.dumps(obj), {"kind": "json_schema", "exact_obj": obj})
        for i, (_, q, obj) in enumerate(t3_test_specs)
    )
    t3 = GenTaskSpec(3, "T3: Strict JSON / Tool-Call Schema Rules", False, t3_caps, t3_tests)

    # -------------------------------------------------------------------------
    # T4: Policy & Fact Updates (Vespera Labs 2027)
    # -------------------------------------------------------------------------
    t4_defs = [
        ("POL-401", "Vespera Labs 2027 Audit Log Retention", "Updated policy POL-401: retain immutable audit logs for 2555 days in vault eu-west-3.", "Vespera Labs updated retention period and region for audit logs."),
        ("POL-402", "Vespera Labs 2027 Sev-1 SLA Ack", "Updated policy POL-402: Sev-1 incident acknowledgment SLA is 4 minutes.", "Vespera Labs new Sev-1 acknowledgment SLA threshold."),
        ("POL-403", "Vespera Labs 2027 Emergency Spend Cap", "Updated policy POL-403: VP approval required above $18500 emergency cloud spend.", "Vespera Labs emergency cloud spend threshold requiring VP sign-off."),
        ("POL-404", "Vespera Labs 2027 Root Key Rotation", "Updated policy POL-404: rotate offline root signing keys every 90 days.", "Vespera Labs 2027 rotation interval for offline root keys."),
        ("POL-405", "Vespera Labs 2027 Backup RPO Target", "Updated policy POL-405: Tier-0 database RPO target is 30 seconds.", "Vespera Labs Tier-0 database recovery point objective RPO."),
        ("POL-406", "Vespera Labs 2027 DR Failover RTO", "Updated policy POL-406: regional disaster recovery RTO must be under 11 minutes.", "Vespera Labs disaster recovery time objective RTO limit."),
        ("POL-407", "Vespera Labs 2027 Contractor MFA", "Updated policy POL-407: contractors must complete FIDO2 hardware MFA within 12 hours of onboarding.", "Vespera Labs hardware MFA onboarding deadline for contractors."),
        ("POL-408", "Vespera Labs 2027 API Deprecation Notice", "Updated policy POL-408: breaking public API changes require 150 days advance notice.", "Vespera Labs minimum notice window before deprecating public APIs."),
        ("POL-409", "Vespera Labs 2027 Prod Freeze Window", "Updated policy POL-409: annual Q4 production freeze runs December 14 through January 4.", "Vespera Labs Q4 production deployment freeze dates."),
        ("POL-410", "Vespera Labs 2027 On-Call Escalation Code", "Updated policy POL-410: primary executive escalation pager code is ESC-DELTA-7.", "Vespera Labs executive escalation pager code."),
        ("POL-411", "Vespera Labs 2027 Canary Soak Period", "Updated policy POL-411: payment services require a 45-minute canary soak before 100% rollout.", "Vespera Labs canary soak duration for payment services."),
        ("POL-412", "Vespera Labs 2027 PII Scrub Window", "Updated policy POL-412: erase deleted-user PII from cold backups within 18 days.", "Vespera Labs maximum days to scrub deleted-user PII from backups."),
        ("POL-413", "Vespera Labs 2027 Security Bounty Max", "Updated policy POL-413: critical zero-day bug bounty payout cap is $42000.", "Vespera Labs maximum payout for critical bug bounty submissions."),
        ("POL-414", "Vespera Labs 2027 TLS Minimum Version", "Updated policy POL-414: external ingress accepts TLS 1.3 only with cipher TLS_AES_256_GCM_SHA384.", "Vespera Labs required TLS version and cipher suite."),
        ("POL-415", "Vespera Labs 2027 Vendor SOC2 Review", "Updated policy POL-415: re-audit critical Tier-1 SaaS vendors every 6 months.", "Vespera Labs SOC2 vendor reassessment cadence."),
        ("POL-416", "Vespera Labs 2027 DB Connection Cap", "Updated policy POL-416: default microservice pool cap is 24 connections per pod.", "Vespera Labs maximum database connections per microservice pod."),
        ("POL-417", "Vespera Labs 2027 Artifact Signing Tool", "Updated policy POL-417: sign release containers using sigtool-v5 key profile prod-k2.", "Vespera Labs mandatory container signing tool and profile."),
        ("POL-418", "Vespera Labs 2027 Access Review Cadence", "Updated policy POL-418: privileged IAM group access reviews run every 45 days.", "Vespera Labs privileged IAM access review frequency."),
        ("POL-419", "Vespera Labs 2027 Primary DR Region", "Updated policy POL-419: primary failover DR region is ap-northeast-4.", "Vespera Labs assigned primary disaster recovery failover region."),
        ("POL-420", "Vespera Labs 2027 Data Residency Lock", "Updated policy POL-420: EU healthcare records stay strictly locked inside zone fra-med-2.", "Vespera Labs data residency lock zone for EU healthcare records."),
    ]
    t4_caps = tuple(MemoryCapsule(cid, title, text, exq) for cid, title, text, exq in t4_defs)
    t4_test_specs = [
        (0, "Under Vespera Labs' 2027 policy, how many days and in which vault region must audit logs be retained?", ["2555", "eu-west-3"]),
        (1, "According to Vespera Labs policy, what is the Sev-1 incident acknowledgment SLA in minutes?", ["4"]),
        (2, "Above what dollar amount does Vespera Labs require VP approval for emergency cloud spend?", ["18500"]),
        (3, "How frequently must Vespera Labs rotate offline root signing keys under the updated policy?", ["90"]),
        (4, "What is Vespera Labs' updated Tier-0 database RPO target?", ["30", "second"]),
        (5, "What is the maximum allowed regional disaster recovery RTO at Vespera Labs?", ["11", "minute"]),
        (6, "Within how many hours of onboarding must Vespera Labs contractors enroll FIDO2 hardware MFA?", ["12", "hour"]),
        (7, "How many days of advance notice does Vespera Labs require before breaking public API changes?", ["150", "day"]),
        (8, "When does Vespera Labs' annual Q4 production freeze start and end?", ["December 14", "January 4"]),
        (9, "What is Vespera Labs' updated executive escalation pager code?", ["ESC-DELTA-7"]),
        (10, "How long is the required canary soak period for Vespera Labs payment services?", ["45"]),
        (11, "Within how many days must deleted-user PII be scrubbed from cold backups at Vespera Labs?", ["18"]),
        (12, "What is the maximum bug bounty payout for a critical zero-day at Vespera Labs?", ["42000"]),
        (13, "Which TLS version and cipher suite are mandatory on Vespera Labs external ingress?", ["1.3", "TLS_AES_256_GCM_SHA384"]),
        (14, "How often must Vespera Labs re-audit critical Tier-1 SaaS vendors?", ["6", "month"]),
    ]
    t4_tests = tuple(
        GenTestItem(4, f"t4_{i+1:02d}", q, ", ".join(toks), {"kind": "qa_contains_all", "tokens": toks})
        for i, (_, q, toks) in enumerate(t4_test_specs)
    )
    t4 = GenTaskSpec(4, "T4: Policy & Fact Updates (Vespera Labs 2027)", False, t4_caps, t4_tests)

    tasks = [t0, t1, t2, t3, t4]
    audit_gen_benchmark(tasks)
    return tasks


def audit_gen_benchmark(tasks: list[GenTaskSpec]) -> dict[str, Any]:
    capsule_qs = [c.example_query.lower().strip() for t in tasks for c in t.capsules]
    test_qs = [it.query.lower().strip() for t in tasks for it in t.test_items]
    overlap = set(capsule_qs) & set(test_qs)
    if overlap:
        raise ValueError(f"Exact overlap between capsule queries and test queries: {overlap}")
    return {
        "num_tasks": len(tasks),
        "total_capsules": len(capsule_qs),
        "total_test_queries": len(test_qs),
        "exact_overlap": 0,
    }


class CachedGenerator:
    """Deterministic temperature=0.0 generation wrapper with exact prompt-keyed cache."""

    def __init__(self, backbone: LlamaServerSparkBackbone, cache_path: Path = GEN_CACHE_PATH) -> None:
        self.backbone = backbone
        self.cache_path = cache_path
        self.cache: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            try:
                self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.cache = {}

    def generate(
        self, user_prompt: str, system_prompt: str | None, max_tokens: int = 160
    ) -> tuple[str, float, int]:
        key_raw = f"{self.backbone.model_fingerprint}|{max_tokens}|{system_prompt or ''}|{user_prompt}"
        key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
        if key in self.cache:
            entry = self.cache[key]
            return entry["text"], float(entry["latency_s"]), int(entry["prompt_tokens"])

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        payload = {
            "model": "spark-x2.6-4b",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        resp = self.backbone._post_json("/v1/chat/completions", payload, timeout=180)
        latency = time.perf_counter() - t0
        self.backbone._update_peak_rss()
        text = resp["choices"][0]["message"]["content"].strip()
        p_toks = int(resp.get("usage", {}).get("prompt_tokens", estimate_tokens(user_prompt) + estimate_tokens(system_prompt or "")))
        self.cache[key] = {"text": text, "latency_s": round(latency, 4), "prompt_tokens": p_toks}
        return text, latency, p_toks

    def flush(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, indent=2), encoding="utf-8")


def _flat_stuff_system_prompt(tasks: list[GenTaskSpec]) -> tuple[str, int]:
    header = (
        "Use the relevant entry from the complete rules list below if applicable. "
        "Follow exact commands, API function/parameter names, JSON schema keys/enums, "
        "and numeric policies verbatim. If the question is general knowledge or standard "
        "Python coding, answer normally. Return ONLY the requested answer/code/JSON."
    )
    lines = ["All Learned Rules:"]
    for t in tasks:
        if t.is_base_anchor:
            continue
        for c in t.capsules:
            lines.append(f"- [{c.capsule_id}] {c.title}: {c.content}")
    full = header + "\n" + "\n".join(lines)
    return full, estimate_tokens(full)


def _compute_gen_metrics(R: np.ndarray, zs_t0: float, zs_new_avg: float) -> dict[str, Any]:
    t0_final = float(R[4, 0])
    t0_retention_pct = 100.0 * t0_final / zs_t0 if zs_t0 > 0 else 100.0
    forgetting = [float(np.max(R[i:5, i]) - R[4, i]) for i in range(4)]
    bwt = [float(R[4, i] - R[i, i]) for i in range(4)]
    new_avg = float(np.mean(R[4, 1:5]))
    return {
        "avg_all_5_pct": round(float(np.mean(R[4, :])), 2),
        "t0_final_pct": round(t0_final, 2),
        "t0_retention_vs_zs_pct": round(t0_retention_pct, 2),
        "new_tasks_t1_t4_avg_pct": round(new_avg, 2),
        "gain_vs_zs_new_pp": round(new_avg - zs_new_avg, 2),
        "avg_forgetting_t0_t3_pct": round(float(np.mean(forgetting)), 2),
        "avg_bwt_t0_t3_pct": round(float(np.mean(bwt)), 2),
        "per_task_final_pct": [round(float(v), 2) for v in R[4, :]],
    }


def _print_matrix(R: np.ndarray, title: str) -> None:
    print(f"\n### {title}")
    print("| After \\ Eval | T0 | T1 | T2 | T3 | T4 | Row Mean |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for t in range(5):
        vals = [f"{R[t, i]:6.2f}%" if i <= t else "   --  " for i in range(5)]
        rm = float(np.mean(R[t, : t + 1]))
        print(f"| After T{t} | " + " | ".join(vals) + f" | {rm:6.2f}% |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark A: 5-task generative continual learning.")
    parser.add_argument("--n-ctx", type=int, default=5120)
    parser.add_argument("--ood-percentile", type=float, default=5.0)
    parser.add_argument("--ood-slack", type=float, default=0.10)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--uncertainty-delta", type=float, default=0.025)
    parser.add_argument("--skip-flat", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tasks = build_generative_benchmark()
    audit = audit_gen_benchmark(tasks)
    print("Generative benchmark audit:", audit)

    bb = LlamaServerSparkBackbone(pooling="mean", n_ctx=args.n_ctx)
    gen = CachedGenerator(bb)
    try:
        print(f"Loaded {bb.model_id} (n_ctx={args.n_ctx}, pooling=mean, RSS={bb.total_rss_mb():.0f} MB)")

        # 1) Extract & cache mean-pooled embeddings for all capsules + test queries
        print("\n=== Extracting Mean-Pooled Embeddings (80 capsules + 75 tests) ===")
        cap_embs: dict[int, np.ndarray] = {}
        test_embs: dict[int, np.ndarray] = {}
        for t in tasks:
            if not t.is_base_anchor:
                cap_texts = [f"{c.title} {c.example_query}" for c in t.capsules]
                cap_embs[t.task_id] = bb.embed_texts(
                    cap_texts, cache_tag=f"p2_gen_t{t.task_id}_caps", show_progress=True
                )
            test_texts = [it.query for it in t.test_items]
            test_embs[t.task_id] = bb.embed_texts(
                test_texts, cache_tag=f"p2_gen_t{t.task_id}_tests", show_progress=True
            )

        # Print OOD similarity diagnostics before building model
        print("\n=== Raw Leave-One-Out Similarity Diagnostics ===")
        for tid in [1, 2, 3, 4]:
            X = torch.from_numpy(cap_embs[tid]).float()
            S = X @ X.T
            S.fill_diagonal_(-1e9)
            loo = S.topk(3, dim=-1).values.mean(-1).numpy()
            t0_X = torch.from_numpy(test_embs[0]).float()
            t0_s = (t0_X @ X.T).topk(3, dim=-1).values.mean(-1).numpy()
            own_te = torch.from_numpy(test_embs[tid]).float()
            own_s = (own_te @ X.T).topk(3, dim=-1).values.mean(-1).numpy()
            print(
                f"  T{tid}: LOO_p5={np.percentile(loo, 5):.4f} LOO_min={loo.min():.4f} | "
                f"own_test_min={own_s.min():.4f} med={np.median(own_s):.4f} | "
                f"T0_OOD_max={t0_s.max():.4f} med={np.median(t0_s):.4f}"
            )

        # 2) Zero-Shot Base Spark-X2.6-4B across all 5 tasks
        print("\n=== [Method 1] Zero-Shot Base Spark-X2.6-4B (Thinking OFF) ===")
        zs_per_task: list[float] = []
        zs_latencies: list[float] = []
        zs_prompt_toks: list[int] = []
        zs_samples: dict[str, list[dict[str, Any]]] = {}
        for t in tasks:
            hits = 0
            s_logs = []
            max_toks = 192 if t.task_id == 0 else 96
            for idx, it in enumerate(t.test_items):
                out, lat, ptok = gen.generate(it.query, None, max_tokens=max_toks)
                ok = grade_response(out, it.checker_spec)
                hits += int(ok)
                zs_latencies.append(lat)
                zs_prompt_toks.append(ptok)
                if idx < 2:
                    s_logs.append({"id": it.item_id, "ok": ok, "out": out[:140]})
            acc = 100.0 * hits / len(t.test_items)
            zs_per_task.append(round(acc, 2))
            zs_samples[f"T{t.task_id}"] = s_logs
            print(f"  [Zero-Shot] {t.name}: {hits}/{len(t.test_items)} = {acc:.2f}%")
        gen.flush()

        # 3) Naive Flat-Prompt Stuffing (all 80 learned rules in every prompt)
        flat_per_task: list[float] = []
        flat_latencies: list[float] = []
        flat_inj_tokens = 0
        flat_total_prompt_toks: list[int] = []
        flat_sys, flat_est_toks = _flat_stuff_system_prompt(tasks)
        if not args.skip_flat:
            print(f"\n=== [Method 2] Naive Flat-Prompt Stuffing (~{flat_est_toks} injected tokens/query) ===")
            for t in tasks:
                hits = 0
                max_toks = 192 if t.task_id == 0 else 96
                for it in t.test_items:
                    out, lat, ptok = gen.generate(it.query, flat_sys, max_tokens=max_toks)
                    hits += int(grade_response(out, it.checker_spec))
                    flat_latencies.append(lat)
                    flat_total_prompt_toks.append(ptok)
                acc = 100.0 * hits / len(t.test_items)
                flat_per_task.append(round(acc, 2))
                print(f"  [Flat Stuff] {t.name}: {hits}/{len(t.test_items)} = {acc:.2f}%")
            flat_inj_tokens = int(round(np.mean(flat_total_prompt_toks) - np.mean(zs_prompt_toks)))
            gen.flush()

        # 4) Gen-OS-CMS Sequential 5-Task Evaluation (Full 5x5 Retention Matrix!)
        print("\n=== [Method 3] Gen-OS-CMS Sequential 5-Task Generative Evaluation ===")
        cfg = GenOSCMSConfig(
            hidden_size=bb.hidden_size,
            top_k_capsules=args.top_k,
            max_injected_tokens=250,
            ood_percentile=args.ood_percentile,
            ood_margin_slack=args.ood_slack,
            uncertainty_delta=args.uncertainty_delta,
        )
        model = GenOSCMS(cfg, seed=args.seed)
        R = np.zeros((5, 5), dtype=np.float64)
        ood_pass_t0_history: list[float] = []
        route_acc_history: list[dict[str, float]] = []
        gen_inj_toks_all: list[int] = []
        gen_inj_toks_new: list[int] = []
        gen_latencies: list[float] = []
        gen_actual_extra_toks: list[int] = []
        top2_blend_count = 0
        final_failures: list[dict[str, Any]] = []
        add_logs: list[dict[str, Any]] = []

        for step in range(5):
            task = tasks[step]
            if not task.is_base_anchor:
                x_tr = torch.from_numpy(cap_embs[step]).float()
                info = model.add_bank(
                    task_name=task.name,
                    x_train=x_tr,
                    capsules=task.capsules,
                    capsule_keys=x_tr,
                    run_sleep_cycle=True,
                )
                add_logs.append(info)
                print(
                    f"  Added Bank {info['bank_id']} ({task.name}) | tau_ood={info['tau_ood']:.4f} | "
                    f"frozen_intact={info['all_frozen_intact']} | sleep={info['sleep']}"
                )

            # Evaluate ALL tasks 0..step strictly task-free!
            step_route_acc: dict[str, float] = {}
            for i in range(step + 1):
                eval_t = tasks[i]
                hits = 0
                r_hits = 0
                max_toks = 192 if i == 0 else 96
                for idx, it in enumerate(eval_t.test_items):
                    q_emb = torch.from_numpy(test_embs[i][idx]).float()
                    plan = model.prepare_generation(it.query, q_emb)
                    out, lat, ptok = gen.generate(
                        plan["user_prompt"], plan["system_prompt"], max_tokens=max_toks
                    )
                    ok = grade_response(out, it.checker_spec)
                    hits += int(ok)

                    if i == 0:
                        r_ok = plan["route_type"] == "BASE_PASSTHROUGH"
                    else:
                        expected_bank = i - 1  # T1->B0, T2->B1, T3->B2, T4->B3
                        r_ok = expected_bank in plan["selected_banks"]
                    r_hits += int(r_ok)

                    if step == 4:
                        gen_inj_toks_all.append(plan["injected_tokens"])
                        if i > 0:
                            gen_inj_toks_new.append(plan["injected_tokens"])
                        gen_latencies.append(lat)
                        # Exact measured token delta vs raw base query prompt_tokens
                        zs_idx = i * 15 + idx
                        gen_actual_extra_toks.append(max(0, ptok - zs_prompt_toks[zs_idx]))
                        if plan["route_type"] == "TOP2_BLEND":
                            top2_blend_count += 1
                        if not ok:
                            final_failures.append(
                                {
                                    "task": i,
                                    "id": it.item_id,
                                    "route": plan["route_type"],
                                    "banks": plan["selected_banks"],
                                    "ood_margin": plan["max_ood_margin"],
                                    "caps": [c["id"] for c in plan["capsules"]],
                                    "expected": it.expected_summary,
                                    "got": out[:180],
                                }
                            )
                acc = 100.0 * hits / len(eval_t.test_items)
                r_acc = 100.0 * r_hits / len(eval_t.test_items)
                R[step, i] = acc
                step_route_acc[f"T{i}"] = round(r_acc, 2)
                if i == 0:
                    ood_pass_t0_history.append(round(r_acc, 2))
            route_acc_history.append(step_route_acc)
            print(f"  [After T{step}] Acc={dict(zip([f'T{j}' for j in range(step+1)], R[step, :step+1].round(2).tolist()))} | Route={step_route_acc}")
            gen.flush()

        assert model.verify_all_frozen_banks(), "Frozen bank checksum FAILED at end!"
        model.save_checkpoint(CKPT_PATH)
        peak_rss_mb = round(bb.total_rss_mb(), 1)
    finally:
        gen.flush()
        bb.close()

    zs_t0 = zs_per_task[0]
    zs_new_avg = float(np.mean(zs_per_task[1:]))
    gen_metrics = _compute_gen_metrics(R, zs_t0, zs_new_avg)
    avg_inj_est = float(np.mean(gen_inj_toks_all))
    avg_inj_new = float(np.mean(gen_inj_toks_new)) if gen_inj_toks_new else 0.0
    avg_inj_actual = float(np.mean(gen_actual_extra_toks))
    token_ratio_pct = 100.0 * avg_inj_actual / max(1.0, float(flat_inj_tokens)) if flat_inj_tokens > 0 else 0.0
    t0_ood_final = ood_pass_t0_history[-1]

    # Strict Gates 1-4 evaluation (Gate 5 is in stress_test_overlap.py)
    g1 = (gen_metrics["t0_retention_vs_zs_pct"] >= 98.0) and (t0_ood_final >= 95.0)
    g2 = gen_metrics["avg_forgetting_t0_t3_pct"] <= 2.0
    g3 = (gen_metrics["new_tasks_t1_t4_avg_pct"] >= 85.0) and (gen_metrics["gain_vs_zs_new_pp"] >= 50.0)
    flat_all_avg = float(np.mean(flat_per_task)) if flat_per_task else 0.0
    g4 = (token_ratio_pct <= 25.0) and (gen_metrics["avg_all_5_pct"] >= flat_all_avg) if flat_per_task else False

    results = {
        "model_id": bb.model_id,
        "track": "B",
        "seed": args.seed,
        "audit": audit,
        "config": cfg.__dict__,
        "peak_ram_mb": peak_rss_mb,
        "zero_shot": {
            "per_task_pct": zs_per_task,
            "avg_all_5_pct": round(float(np.mean(zs_per_task)), 2),
            "new_tasks_t1_t4_avg_pct": round(zs_new_avg, 2),
            "mean_prompt_tokens": round(float(np.mean(zs_prompt_toks)), 1),
            "mean_latency_s": round(float(np.mean(zs_latencies)), 2),
            "samples": zs_samples,
        },
        "flat_prompt_stuffing": {
            "per_task_pct": flat_per_task,
            "avg_all_5_pct": round(flat_all_avg, 2),
            "new_tasks_t1_t4_avg_pct": round(float(np.mean(flat_per_task[1:])), 2) if flat_per_task else 0.0,
            "injected_tokens_est": flat_est_toks,
            "injected_tokens_actual": flat_inj_tokens,
            "mean_prompt_tokens": round(float(np.mean(flat_total_prompt_toks)), 1) if flat_total_prompt_toks else 0.0,
            "mean_latency_s": round(float(np.mean(flat_latencies)), 2) if flat_latencies else 0.0,
        },
        "gen_oscms": {
            "matrix": R.round(2).tolist(),
            "metrics": gen_metrics,
            "t0_ood_passthrough_history_pct": ood_pass_t0_history,
            "t0_ood_passthrough_final_pct": t0_ood_final,
            "route_acc_history": route_acc_history,
            "avg_injected_tokens_all_est": round(avg_inj_est, 1),
            "avg_injected_tokens_new_est": round(avg_inj_new, 1),
            "avg_injected_tokens_all_actual": round(avg_inj_actual, 1),
            "max_injected_tokens_est": int(max(gen_inj_toks_all)),
            "token_pct_of_flat": round(token_ratio_pct, 2),
            "top2_blend_triggers": top2_blend_count,
            "mean_latency_s": round(float(np.mean(gen_latencies)), 2),
            "all_frozen_intact": True,
            "add_logs": add_logs,
            "final_failures": final_failures,
        },
        "gates_1_to_4": {
            "gate1_base_retention_and_ood": {
                "t0_ret_vs_zs_pct": gen_metrics["t0_retention_vs_zs_pct"],
                "t0_ood_passthrough_pct": t0_ood_final,
                "pass": g1,
            },
            "gate2_near_zero_forgetting": {
                "avg_forgetting_t0_t3_pct": gen_metrics["avg_forgetting_t0_t3_pct"],
                "pass": g2,
            },
            "gate3_generative_plasticity": {
                "new_tasks_avg_pct": gen_metrics["new_tasks_t1_t4_avg_pct"],
                "gain_vs_zs_pp": gen_metrics["gain_vs_zs_new_pp"],
                "pass": g3,
            },
            "gate4_token_efficiency": {
                "gen_actual_extra_tokens": round(avg_inj_actual, 1),
                "flat_actual_extra_tokens": flat_inj_tokens,
                "pct_of_flat": round(token_ratio_pct, 2),
                "gen_all5_pct": gen_metrics["avg_all_5_pct"],
                "flat_all5_pct": round(flat_all_avg, 2),
                "pass": g4,
            },
            "all_1_to_4_pass": bool(g1 and g2 and g3 and g4),
        },
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Benchmark A Summary ===")
    print(f"Zero-Shot Base:       T0-T4={zs_per_task} | All5={results['zero_shot']['avg_all_5_pct']:.2f}% | T1-T4={zs_new_avg:.2f}% | {results['zero_shot']['mean_latency_s']:.2f}s/q")
    if flat_per_task:
        print(f"Flat-Prompt Stuffing: T0-T4={flat_per_task} | All5={flat_all_avg:.2f}% | T1-T4={results['flat_prompt_stuffing']['new_tasks_t1_t4_avg_pct']:.2f}% | +{flat_inj_tokens} tok | {results['flat_prompt_stuffing']['mean_latency_s']:.2f}s/q")
    print(f"Gen-OS-CMS:           T0-T4={gen_metrics['per_task_final_pct']} | All5={gen_metrics['avg_all_5_pct']:.2f}% | T1-T4={gen_metrics['new_tasks_t1_t4_avg_pct']:.2f}% | +{avg_inj_actual:.1f} tok ({token_ratio_pct:.1f}% of Flat) | {results['gen_oscms']['mean_latency_s']:.2f}s/q")
    _print_matrix(R, "Gen-OS-CMS — 5x5 Generative Retention Matrix")
    print("\nGates 1-4:", json.dumps(results["gates_1_to_4"], indent=2))
    if final_failures:
        print(f"\nFailures ({len(final_failures)}):")
        for f in final_failures[:10]:
            print(" ", f)
    print(f"\nSaved {RESULTS_PATH} and {CKPT_PATH}")
    sys.exit(0 if results["gates_1_to_4"]["all_1_to_4_pass"] else 1)


if __name__ == "__main__":
    main()
