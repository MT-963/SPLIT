"""Validate all registries and print the fold operator sets. Exit code 1 on any error."""
import argparse, json
import _path  # noqa: F401
from _path import ROOT
from splitlib.registry import load_backbones, load_operators, load_datasets, fold_operators, shortlist

ap = argparse.ArgumentParser()
ap.add_argument("--registry-dir", default=str(ROOT / "registries"))
a = ap.parse_args()

bb = load_backbones(f"{a.registry_dir}/backbones.yaml")
ops = load_operators(f"{a.registry_dir}/operators.yaml")
ds = load_datasets(f"{a.registry_dir}/datasets.yaml")
print("Backbone shortlist:")
for k in shortlist(bb):
    b = bb[k]
    print(f"  {k:28s} {b['verdict']:13s} {b['pretraining_data']}")
print("Track X only:", [k for k, b in bb.items() if b["verdict"] != "compliant"])
print("Datasets:", {k: d["licence_status"] for k, d in ds.items()})
for f in ops["folds"]:
    print(f"fold {f}:", json.dumps(fold_operators(ops, f)))
print("OK")
