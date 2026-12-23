"""Hardware check and model downloader for Spark-X2.6-4B.

Selects Track A (XHToken/Spark-X2.6-4B BF16 safetensors) when free RAM >= 10 GB
or CUDA GPU VRAM >= 6 GB, otherwise automatically falls back to Track B
(bartowski/Spark-X2.6-4B-GGUF Q4_K_M imatrix, ~2.62 GB).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

import psutil


ROOT_DIR = Path(__file__).resolve().parent
TRACK_A_REPO = "XHToken/Spark-X2.6-4B"
TRACK_A_DIR = ROOT_DIR / "models" / "spark-x2.6-4b"

TRACK_B_REPO = "bartowski/Spark-X2.6-4B-GGUF"
TRACK_B_PATTERN = "*Q4_K_M*.gguf"
TRACK_B_DIR = ROOT_DIR / "models" / "spark-x2.6-4b-gguf"


def inspect_hardware() -> dict[str, Any]:
    """Collect CPU, system RAM, disk free space, and CUDA GPU VRAM metrics."""
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(ROOT_DIR)
    info: dict[str, Any] = {
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gb": round(vm.total / (1024**3), 2),
        "available_ram_gb": round(vm.available / (1024**3), 2),
        "used_ram_percent": vm.percent,
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": 0.0,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda_available"] = True
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
    except Exception as exc:
        info["torch_error"] = str(exc)

    try:
        import transformers

        info["transformers_version"] = transformers.__version__
    except Exception as exc:
        info["transformers_error"] = str(exc)

    return info


def select_track(hw: dict[str, Any], requested: str = "auto") -> str:
    """Choose Track A or Track B based on hardware constraints."""
    if requested.upper() in ("A", "B"):
        return requested.upper()
    if hw.get("available_ram_gb", 0.0) >= 10.0 or (
        hw.get("cuda_available", False) and hw.get("gpu_vram_gb", 0.0) >= 6.0
    ):
        return "A"
    return "B"


def verify_gguf_header(gguf_path: Path) -> dict[str, Any]:
    """Verify GGUF magic header and version."""
    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic in {gguf_path}: {magic!r}")
        version = struct.unpack("<I", f.read(4))[0]
        tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
    return {
        "file": str(gguf_path),
        "size_gb": round(gguf_path.stat().st_size / (1024**3), 3),
        "gguf_version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
    }


def download_track_a() -> dict[str, Any]:
    """Download official BF16 safetensors XHToken/Spark-X2.6-4B."""
    from huggingface_hub import snapshot_download

    TRACK_A_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Track A] Downloading {TRACK_A_REPO} -> {TRACK_A_DIR} ...")
    snapshot_download(
        repo_id=TRACK_A_REPO,
        local_dir=str(TRACK_A_DIR),
        ignore_patterns=["images/*", "*.DS_Store"],
    )
    index_file = TRACK_A_DIR / "model.safetensors.index.json"
    if not index_file.exists():
        raise FileNotFoundError(f"Missing {index_file} after download.")
    shards = sorted(TRACK_A_DIR.glob("*.safetensors"))
    total_gb = sum(p.stat().st_size for p in shards) / (1024**3)
    return {
        "track": "A",
        "repo": TRACK_A_REPO,
        "local_dir": str(TRACK_A_DIR),
        "num_shards": len(shards),
        "weights_size_gb": round(total_gb, 3),
    }


def download_track_b() -> dict[str, Any]:
    """Download bartowski/Spark-X2.6-4B-GGUF Q4_K_M imatrix checkpoint."""
    from huggingface_hub import snapshot_download

    TRACK_B_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Track B] Downloading {TRACK_B_REPO} ({TRACK_B_PATTERN}) -> {TRACK_B_DIR} ...")
    snapshot_download(
        repo_id=TRACK_B_REPO,
        allow_patterns=[TRACK_B_PATTERN],
        local_dir=str(TRACK_B_DIR),
    )
    # Match specifically the root Q4_K_M gguf (not layouts/)
    ggufs = [p for p in TRACK_B_DIR.glob("*.gguf") if "Q4_K_M" in p.name]
    if not ggufs:
        raise FileNotFoundError(f"No Q4_K_M .gguf found in {TRACK_B_DIR}")
    gguf_path = ggufs[0]
    info = verify_gguf_header(gguf_path)
    return {
        "track": "B",
        "repo": TRACK_B_REPO,
        "local_dir": str(TRACK_B_DIR),
        "gguf_path": str(gguf_path),
        "verification": info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Spark-X2.6-4B (Track A or B).")
    parser.add_argument("--track", choices=["auto", "A", "B", "a", "b"], default="auto")
    parser.add_argument("--check-only", action="store_true", help="Inspect hardware without downloading.")
    args = parser.parse_args()

    # Enforce transformers==4.57.1 warning check
    hw = inspect_hardware()
    tf_ver = hw.get("transformers_version")
    if tf_ver and tf_ver != "4.57.1":
        print(
            f"[WARNING] transformers=={tf_ver} detected; Spark-X2.6-4B requires transformers==4.57.1!",
            file=sys.stderr,
        )

    track = select_track(hw, args.track)
    print("=== Hardware Summary ===")
    print(json.dumps(hw, indent=2))
    print(f"Selected Track: {track} ({'BF16 Safetensors' if track == 'A' else 'GGUF Q4_K_M Low-RAM Fallback'})")

    if args.check_only:
        return

    # Save hardware + track selection record
    meta_dir = ROOT_DIR / "artifacts"
    meta_dir.mkdir(parents=True, exist_ok=True)
    result = download_track_a() if track == "A" else download_track_b()
    record = {"hardware": hw, "download": result}
    meta_path = meta_dir / "model_info.json"
    meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    print("=== Download Complete ===")
    print(json.dumps(result, indent=2))
    print(f"Saved metadata to {meta_path}")


if __name__ == "__main__":
    main()
