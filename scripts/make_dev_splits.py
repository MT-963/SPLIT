"""Speaker-disjoint Dev-Select / Dev-Cal / Dev-Probe split of the official Track 1 dev protocol.

Usage: python scripts/make_dev_splits.py --protocol PATH/ASVspoof5.dev.track_1.tsv
Outputs data_splits/dev_{select,cal,probe}_speakers.txt and dev_{...}_utterances.txt plus a report.
Refuses to overwrite existing split files (splits are fixed once).
"""
import argparse, hashlib, json
from pathlib import Path
import _path  # noqa: F401
from _path import ROOT
from splitlib.protocol import read_protocol, sha256_file
from splitlib.splits import split_speakers, check_splits, DEFAULT_FRACTIONS

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", required=True)
ap.add_argument("--out", default=str(ROOT / "data_splits"))
ap.add_argument("--seed", type=int, default=20261217)
ap.add_argument("--fractions", default=json.dumps(DEFAULT_FRACTIONS))
a = ap.parse_args()

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
if any(out.glob("dev_*_speakers.txt")):
    raise SystemExit("dev split files already exist; splits are fixed once. Remove them deliberately to redo.")
rows = read_protocol(a.protocol)
coded = [r.FLAC_FILE_NAME for r in rows if r.CODEC not in ("-", "C00")]
if coded:
    raise SystemExit(f"{len(coded)} dev files carry a codec condition; the design assumes none. Inspect.")
spk = split_speakers(rows, json.loads(a.fractions), a.seed)
report = check_splits(rows, spk)
spk2 = {s: k for k, v in spk.items() for s in v}
for k, v in spk.items():
    (out / f"{k}_speakers.txt").write_text("\n".join(v) + "\n")
    utt = sorted(r.FLAC_FILE_NAME for r in rows if spk2[r.SPEAKER_ID] == k)
    (out / f"{k}_utterances.txt").write_text("\n".join(utt) + "\n")
log = {"protocol_sha256": sha256_file(a.protocol), "seed": a.seed,
       "fractions": json.loads(a.fractions), "report": report,
       "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("dev_*.txt"))}}
(out / "dev_splits_log.json").write_text(json.dumps(log, indent=2))
print(json.dumps(report, indent=2))
for k, r in report.items():
    if r["missing_attacks"]:
        print(f"WARNING: {k} lacks attacks {r['missing_attacks']}")
