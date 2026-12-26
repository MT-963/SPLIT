"""Corpus adapters: native protocol files -> canonical records + audio roots per split.

An adapter never infers labels from file names. Schema evidence:
* ASVspoof 5 Track 1: 10 columns, Zenodo 10.5281/zenodo.14498691 README (parsed by protocol.py).
* ASVspoof 2019 LA CM: 5 columns `SPEAKER FILE - ATTACK KEY`; same reading as clovaai/aasist data_utils.py.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import yaml

from .folds import REFERENCE
from .protocol import read_protocol, sha256_file
from .records import (BONAFIDE, DEV, DEV_PARTITIONS, EVAL, SPOOF, TRAIN, DataError, Record, audit, fingerprint,
                      read_manifest, write_manifest)
from .splits import check_splits, split_speakers


@dataclass
class Corpus:
    records: list[Record]
    roots: dict[str, Path]          # split -> directory that record.path is relative to

    def split(self, name: str) -> list[Record]:
        return [r for r in self.records if r.split == name]

    def audio_path(self, record: Record) -> Path:
        return self.roots[record.split] / record.path


# ------------------------------------------------------------------ native ASVspoof adapters
@dataclass
class NativeConfig:
    name: str
    protocols: dict = field(default_factory=dict)       # train / dev / eval -> protocol file
    audio_roots: dict = field(default_factory=dict)     # train / dev / eval -> directory with .flac files


def _native_inputs(cfg: NativeConfig, splits):
    for split in splits or (TRAIN, DEV, EVAL):
        proto, root = cfg.protocols.get(split), cfg.audio_roots.get(split)
        if not proto and not root and splits is None:
            continue
        if not proto or not root:
            raise DataError(f"data.corpus.protocols.{split} and data.corpus.audio_roots.{split} must both be set")
        if not Path(proto).is_file():
            raise DataError(f"{split} protocol not found: {proto}")
        yield split, Path(proto), Path(root)


def _label(value: str, where: str, allow_missing: bool) -> int | None:
    if value in ("bonafide", "spoof"):
        return {"bonafide": BONAFIDE, "spoof": SPOOF}[value]
    if value == "-" and allow_missing:
        return None
    raise DataError(f"{where}: unexpected KEY {value!r}")


def _official_families() -> dict[str, str]:
    from .config import REGISTRY_DIR
    with open(REGISTRY_DIR / "operators.yaml", encoding="utf-8") as fh:
        return {c: v["family"] for c, v in yaml.safe_load(fh)["official_conditions"].items()}


def load_asvspoof5(cfg: NativeConfig, splits=None) -> Corpus:
    records, roots, families = [], {}, _official_families()
    for split, proto, root in _native_inputs(cfg, splits):
        roots[split] = root
        for row in read_protocol(proto):
            where = f"{proto.name}:{row.FLAC_FILE_NAME}"
            label = _label(row.KEY, where, allow_missing=split == EVAL)
            coded = row.CODEC not in ("-", "C00")
            if coded and (split != EVAL or row.CODEC not in families or row.CODEC_SEED == "-"):
                raise DataError(f"{where}: unexpected codec condition {row.CODEC!r} / parent {row.CODEC_SEED!r}")
            family = families[row.CODEC] if coded else REFERENCE
            provenance = {BONAFIDE: "recorded", SPOOF: "synthetic", None: ""}[label]
            if label == BONAFIDE and family == "F3":
                provenance = "cors"
            records.append(Record(
                dataset="asvspoof5", split=split, utt=row.FLAC_FILE_NAME, path=f"{row.FLAC_FILE_NAME}.flac",
                label=label, speaker=row.SPEAKER_ID, gender=row.SPEAKER_GENDER,
                attack="" if row.ATTACK_LABEL in ("-", "bonafide") else row.ATTACK_LABEL,
                parent=row.CODEC_SEED if coded else "", view="processed" if coded else REFERENCE, family=family,
                transform=row.CODEC if coded else "", params=row.CODEC_Q if coded else "", provenance=provenance))
    return Corpus(records, roots)


def load_asvspoof2019_la(cfg: NativeConfig, splits=None) -> Corpus:
    records, roots = [], {}
    for split, proto, root in _native_inputs(cfg, splits):
        roots[split] = root
        with open(proto, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                parts = line.split()
                if not parts:
                    continue
                where = f"{proto.name}:{n}"
                if len(parts) == 4 and parts[3] in ("target", "nontarget", "spoof"):
                    raise DataError(f"{where}: this is an ASV trial list, not a CM utterance protocol")
                if len(parts) != 5:
                    raise DataError(f"{where}: expected 5 CM columns, got {len(parts)}")
                speaker, utt, _env, attack, key = parts
                label = _label(key, where, allow_missing=split == EVAL)
                if (label == BONAFIDE and attack != "-") or (label == SPOOF and attack == "-"):
                    raise DataError(f"{where}: KEY {key!r} contradicts attack id {attack!r}")
                records.append(Record(
                    dataset="asvspoof2019_la", split=split, utt=utt, path=f"{utt}.flac", label=label,
                    speaker=speaker, attack="" if attack == "-" else attack,
                    provenance={BONAFIDE: "recorded", SPOOF: "synthetic", None: ""}[label]))
    return Corpus(records, roots)


# ------------------------------------------------------------------ portable manifest
@dataclass
class ManifestConfig:
    name: str
    path: str
    audio_root: str


def load_manifest(cfg: ManifestConfig, splits=None) -> Corpus:
    records = read_manifest(cfg.path)
    wanted = None if splits is None else {s for x in splits for s in ((DEV, *DEV_PARTITIONS) if x == DEV else (x,))}
    records = [r for r in records if wanted is None or r.split in wanted]
    if not records:
        raise DataError(f"{cfg.path}: no rows for split(s) {splits}")
    return Corpus(records, {s: Path(cfg.audio_root) for s in {r.split for r in records}})


CORPORA = {"asvspoof5": (NativeConfig, load_asvspoof5),
           "asvspoof2019_la": (NativeConfig, load_asvspoof2019_la),
           "manifest": (ManifestConfig, load_manifest)}


def load_corpus(cfg, splits=None) -> Corpus:
    from .config import component_config
    c = component_config(CORPORA, cfg.data.corpus, "data.corpus")
    return CORPORA[c.name][1](c, splits)


# ------------------------------------------------------------------ dev partitions
def partition_dev(corpus: Corpus, split_cfg) -> tuple[Corpus, dict]:
    """Replace split `dev` by speaker-disjoint dev_select / dev_cal / dev_probe (S0 split_speakers).
    Corpora that already declare the three partitions are kept as they are."""
    dev = corpus.split(DEV)
    declared = [p for p in DEV_PARTITIONS if corpus.split(p)]
    if declared:
        if dev or len(declared) != 3:
            raise DataError(f"declare either `dev` or all of {DEV_PARTITIONS}; found {declared}")
        return corpus, {"source": "declared in the corpus manifest"}
    if not dev:
        raise DataError("no dev records to partition")
    if any(not r.speaker for r in dev):
        raise DataError("dev records without speaker ids cannot be split speaker-disjointly; declare "
                        "dev_select/dev_cal/dev_probe in a manifest")
    rows = [SimpleNamespace(SPEAKER_ID=r.speaker_key, SPEAKER_GENDER=r.gender or "unknown",
                            ATTACK_LABEL=r.attack or "bonafide", KEY=("bonafide", "spoof")[r.label]) for r in dev]
    assignment = split_speakers(rows, {"dev_select": split_cfg.select, "dev_cal": split_cfg.cal,
                                       "dev_probe": split_cfg.probe}, split_cfg.seed)
    report = check_splits(rows, assignment)
    for name, r in report.items():
        if len(r["key_counts"]) != 2:
            raise DataError(f"{name} has only {r['key_counts']}; every dev partition needs both classes")
    where = {s: name for name, speakers in assignment.items() for s in speakers}
    records = [replace(r, split=where[r.speaker_key]) if r.split == DEV else r for r in corpus.records]
    roots = {**{k: v for k, v in corpus.roots.items() if k != DEV}, **{p: corpus.roots[DEV] for p in DEV_PARTITIONS}}
    return Corpus(records, roots), {"source": "split_speakers", "seed": split_cfg.seed, "report": report}


def write_splits(cfg, out: str | Path) -> dict:
    """Write the partitions that training will use: one CSV per partition, speakers.csv and report.json.
    Reads protocols only, so it runs before the audio is downloaded. `splits_sha256` is the value every run
    records in run.json; equal values mean the same utterances in the same partitions."""
    out = Path(out)
    names = (TRAIN, *DEV_PARTITIONS)
    targets = [out / f"{n}.csv" for n in names] + [out / "speakers.csv", out / "report.json"]
    if existing := [p.name for p in targets if p.exists()]:
        raise DataError(f"{out} already contains {existing}; a split is written once")
    corpus, dev = partition_dev(load_corpus(cfg, (TRAIN, DEV)), cfg.data.dev_split)
    checked = audit(corpus.records, None, cfg.data.allowed_speaker_overlap)      # train and all dev partitions
    if not checked["ok"]:
        raise DataError("data audit failed:\n  " + "\n  ".join(checked["errors"]))
    out.mkdir(parents=True, exist_ok=True)
    parts, speakers = {}, []
    dev_attacks = {r.attack for n in DEV_PARTITIONS for r in corpus.split(n)} - {""}
    for name in names:
        records = corpus.split(name)
        write_manifest(records, out / f"{name}.csv")
        rows: dict[str, dict] = {}
        for r in records:
            row = rows.setdefault(r.speaker, {"partition": name, "speaker": r.speaker, "gender": r.gender,
                                              "bonafide": 0, "spoof": 0})
            row["spoof" if r.label else "bonafide"] += 1
        speakers += [rows[s] for s in sorted(rows)]
        attacks = Counter(r.attack for r in records if r.attack)
        parts[name] = {"speakers": len(rows), "speakers_by_gender": dict(sorted(Counter(
                           r["gender"] for r in rows.values()).items())),
                       "utterances": len(records), "bonafide": sum(r["bonafide"] for r in rows.values()),
                       "spoof": sum(r["spoof"] for r in rows.values()), "attacks": dict(sorted(attacks.items())),
                       "missing_dev_attacks": [] if name == TRAIN else sorted(dev_attacks - set(attacks))}
    with open(out / "speakers.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, ["partition", "speaker", "gender", "bonafide", "spoof"])
        w.writeheader()
        w.writerows(speakers)
    protocols = cfg.data.corpus.get("protocols") or {}
    report = {"corpus": cfg.data.corpus["name"], "dev_source": dev["source"],
              "dev_split": {"seed": cfg.data.dev_split.seed, "dev_select": cfg.data.dev_split.select,
                            "dev_cal": cfg.data.dev_split.cal, "dev_probe": cfg.data.dev_split.probe},
              "protocol_sha256": {s: sha256_file(protocols[s]) for s in (TRAIN, DEV) if s in protocols},
              "splits_sha256": fingerprint(corpus.records), "partitions": parts,
              "warnings": checked["warnings"], "not_performed": checked["not_performed"]}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
