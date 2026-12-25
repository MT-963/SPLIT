"""Verify downloaded checkpoint files against the registry (or record first-download hashes).

Usage: python scripts/verify_checkpoints.py --backbone wavlm_base --file pytorch_model.bin --path /models/.../pytorch_model.bin
"""
import argparse, json
import _path  # noqa: F401
from _path import ROOT
from splitlib.registry import load_backbones
from splitlib.checkpoints import verify_file

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", required=True)
ap.add_argument("--file", required=True)
ap.add_argument("--path", required=True)
ap.add_argument("--registry-dir", default=str(ROOT / "registries"))
a = ap.parse_args()
bb = load_backbones(f"{a.registry_dir}/backbones.yaml")
print(json.dumps(verify_file(bb[a.backbone], a.file, a.path, f"{a.registry_dir}/checkpoint_lock.json"), indent=2))
