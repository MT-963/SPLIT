"""Resolve and validate a config stack; write the resolved JSON next to the run.

Usage: python scripts/resolve_config.py configs/base.yaml configs/hardware/multi_gpu_ddp.yaml \
         configs/experiment/s2_pilot_f3_reduced.yaml --set seed.model_init=3 --out run/config.json
"""
import argparse, json
import _path  # noqa: F401
from _path import ROOT
from splitlib.config import load_config, validate_config, dump_resolved

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--set", action="append", default=[])
ap.add_argument("--out", default=None)
a = ap.parse_args()
cfg = load_config(a.files, a.set)
derived = validate_config(cfg, ROOT / "registries")
cfg["_derived"] = derived
if a.out:
    dump_resolved(cfg, a.out)
print(json.dumps(derived, indent=2))
