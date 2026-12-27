"""Extract root mapping and the E-paired / E-single subsets from the official Track 1 eval protocol.

Metadata only: no audio and no model scores are read. E-paired ids are written to
data_splits/locked/ and may only be opened after FREEZE.json exists (splitlib.lock).

Usage:
  python scripts/extract_protocol.py --protocol PATH/ASVspoof5.eval.track_1.tsv [--c00-rule C00|dash]
"""
import argparse, csv, hashlib, json
from pathlib import Path
import _path  # noqa: F401
from _path import ROOT
from splitlib.protocol import read_protocol, extract_paired, sha256_file, condition_of

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", required=True)
ap.add_argument("--out", default=str(ROOT / "data_splits"))
ap.add_argument("--c00-rule", choices=["C00", "dash"], default=None,
                help="how uncoded C00 members are written; auto-detected if omitted")
a = ap.parse_args()

out = Path(a.out); (out / "locked").mkdir(parents=True, exist_ok=True)
rows = read_protocol(a.protocol)
res = extract_paired(rows, a.c00_rule)
rule = res["summary"]["c00_rule"]

with open(out / "eval_root_map.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["FLAC_FILE_NAME", "ROOT", "CONDITION", "CODEC_Q", "KEY", "SPEAKER_ID"])
    for r in rows:
        w.writerow([r.FLAC_FILE_NAME, r.root, condition_of(r, rule), r.CODEC_Q, r.KEY, r.SPEAKER_ID])

(out / "locked" / "E_paired_roots.txt").write_text("\n".join(res["paired"]) + "\n")
(out / "E_single_roots.txt").write_text("\n".join(res["single"]) + "\n")
(out / "eval_excluded_roots.json").write_text(json.dumps(res["excluded"], indent=2))

log = {"protocol_file": Path(a.protocol).name, "protocol_sha256": sha256_file(a.protocol),
       "summary": res["summary"],
       "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [out / "eval_root_map.csv", out / "locked" / "E_paired_roots.txt",
                             out / "E_single_roots.txt", out / "eval_excluded_roots.json"]}}
(out / "extract_protocol_log.json").write_text(json.dumps(log, indent=2))
print(json.dumps(res["summary"], indent=2))
frac = res["summary"]["paired_fraction_of_roots"]
if not 0.10 <= frac <= 0.30:
    print(f"WARNING: paired fraction {frac:.3f} is far from the documented ~0.20; stop and inspect.")
