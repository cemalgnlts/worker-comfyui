"""
Network Volume diagnostics for worker-comfyui.

This module provides tools to debug network volume model path issues.
Enable diagnostics by setting NETWORK_VOLUME_DEBUG=true environment variable.
"""

import os
import re

EXTRA_MODEL_PATHS_FILE = "/comfyui/extra_model_paths.yaml"
NETWORK_VOLUME = "/runpod-volume"

# Same as supported_pt_extensions in ComfyUI's folder_paths.py
MODEL_EXTENSIONS = {
    ".bin",
    ".ckpt",
    ".pkl",
    ".pt",
    ".pt2",
    ".pth",
    ".safetensors",
    ".sft",
}


def is_network_volume_debug_enabled():
    """Check if network volume debug mode is enabled via environment variable."""
    return os.environ.get("NETWORK_VOLUME_DEBUG", "false").lower() == "true"


def run_network_volume_diagnostics():
    """
    Run comprehensive network volume diagnostics and print helpful output.
    Only runs when NETWORK_VOLUME_DEBUG=true environment variable is set.
    """
    print("=" * 70)
    print("NETWORK VOLUME DIAGNOSTICS (NETWORK_VOLUME_DEBUG=true)")
    print("=" * 70)

    print("\n[1] Checking extra_model_paths.yaml configuration...")
    mapping = ""
    if os.path.isfile(EXTRA_MODEL_PATHS_FILE):
        print(f"    ✓ FOUND: {EXTRA_MODEL_PATHS_FILE}")
        with open(EXTRA_MODEL_PATHS_FILE, "r") as f:
            mapping = f.read()
        print("\n    Configuration content:")
        for line in mapping.split("\n"):
            print(f"      {line}")
    else:
        print(f"    ✗ NOT FOUND: {EXTRA_MODEL_PATHS_FILE}")
        print(
            "    This file is required for ComfyUI to find models on the network volume."
        )

    print(f"\n[2] Checking network volume mount at {NETWORK_VOLUME}...")
    if os.path.isdir(NETWORK_VOLUME):
        print(f"    ✓ MOUNTED: {NETWORK_VOLUME}")
    else:
        print(f"    ✗ NOT MOUNTED: {NETWORK_VOLUME}")
        print(
            "    Make sure you have attached a network volume to your serverless endpoint."
        )
        print("=" * 70)
        return

    print("\n[3] Checking directory structure...")
    models_dir = os.path.join(NETWORK_VOLUME, "models")
    if os.path.isdir(models_dir):
        print(f"    ✓ FOUND: {models_dir}")
    else:
        print(f"    ✗ NOT FOUND: {models_dir}")
        print("    Create it, with the folders listed in [1] that you need.")
        print("=" * 70)
        return

    print("\n[4] Scanning model directories...")
    found_any_models = False

    for folder in sorted(os.listdir(models_dir)):
        folder_path = os.path.join(models_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        if not re.search(rf"(?m)\bmodels/{re.escape(folder)}/?\s*$", mapping):
            print(f"\n    {folder}/: ⚠️ not listed in [1], ComfyUI does not read it")
            continue

        print(f"\n    {folder}/:")
        is_empty = True
        for root, _, names in os.walk(folder_path, followlinks=True):
            for name in sorted(names):
                is_empty = False
                path = os.path.join(root, name)
                label = os.path.relpath(path, folder_path)
                if os.path.splitext(name)[1].lower() not in MODEL_EXTENSIONS:
                    print(f"      - {label} (⚠️ not a model file extension)")
                    continue
                try:
                    size = format_size(os.path.getsize(path))
                except OSError as e:
                    print(f"      - {label} (⚠️ {e.strerror})")
                    continue
                found_any_models = True
                print(f"      - {label} ({size})")
        if is_empty:
            print("      (empty)")

    print("\n[5] Summary")
    if found_any_models:
        print("    ✓ Models found on network volume!")
        print("    ComfyUI should be able to load these models.")
    else:
        print("    ⚠️  No valid model files found on network volume!")
        print(f"    ComfyUI loads: {', '.join(sorted(MODEL_EXTENSIONS))}")
    print("=" * 70)


def format_size(size_bytes):
    """Format bytes into human-readable size."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"
