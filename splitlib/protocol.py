"""ASVspoof 5 Track 1 protocol parsing, root mapping and E-paired extraction.

Columns (Zenodo README, Track 1 train/dev/eval):
SPEAKER_ID FLAC_FILE_NAME SPEAKER_GENDER CODEC CODEC_Q CODEC_SEED ATTACK_TAG ATTACK_LABEL KEY TMP
CODEC_SEED: for a coded file, the original utterance it was made from; '-' otherwise.

This module reads metadata only. It never loads audio or model scores.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path

COLUMNS = ["SPEAKER_ID", "FLAC_FILE_NAME", "SPEAKER_GENDER", "CODEC", "CODEC_Q",
           "CODEC_SEED", "ATTACK_TAG", "ATTACK_LABEL", "KEY", "TMP"]
ALL_CONDITIONS = [f"C{i:02d}" for i in range(12)]
CONSISTENT_FIELDS = ["SPEAKER_ID", "SPEAKER_GENDER", "KEY", "ATTACK_LABEL", "ATTACK_TAG"]


class ProtocolError(ValueError):
    pass


@dataclass
class Row:
    SPEAKER_ID: str
    FLAC_FILE_NAME: str
    SPEAKER_GENDER: str
    CODEC: str
    CODEC_Q: str
    CODEC_SEED: str
    ATTACK_TAG: str
    ATTACK_LABEL: str
    KEY: str
    TMP: str

    @property
    def root(self) -> str:
        return self.CODEC_SEED if self.CODEC_SEED != "-" else self.FLAC_FILE_NAME


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_protocol(path: str | Path) -> list[Row]:
    rows = []
    with open(path) as fh:
        for ln, line in enumerate(fh, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != len(COLUMNS):
                raise ProtocolError(f"{path}:{ln}: expected {len(COLUMNS)} columns, got {len(parts)}")
            rows.append(Row(*parts))
    names = Counter(r.FLAC_FILE_NAME for r in rows)
    dup = [n for n, c in names.items() if c > 1]
    if dup:
        raise ProtocolError(f"duplicate FLAC_FILE_NAME values, e.g. {dup[:5]}")
    return rows


def detect_c00_token(rows: list[Row]) -> tuple[str, dict]:
    """Decide how an uncoded C00 member is written. Returns (rule, evidence counts).

    rule 'C00'  -> rows with CODEC == 'C00' are the C00 members.
    rule 'dash' -> rows with CODEC == '-' are the C00 members.
    Raises if both or neither pattern can explain the data.
    """
    codec_counts = Counter(r.CODEC for r in rows)
    has_c00, has_dash = codec_counts.get("C00", 0) > 0, codec_counts.get("-", 0) > 0
    if has_c00 and not has_dash:
        rule = "C00"
    elif has_dash and not has_c00:
        rule = "dash"
    elif has_c00 and has_dash:
        raise ProtocolError(
            f"both 'C00' ({codec_counts['C00']}) and '-' ({codec_counts['-']}) present; "
            "inspect manually and pass the rule explicitly")
    else:
        raise ProtocolError("no C00 members found")
    return rule, dict(codec_counts)


def condition_of(row: Row, c00_rule: str) -> str:
    if c00_rule == "dash" and row.CODEC == "-":
        return "C00"
    return row.CODEC


def group_by_root(rows: list[Row]) -> dict[str, list[Row]]:
    groups: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        groups[r.root].append(r)
    return dict(groups)


def extract_paired(rows: list[Row], c00_rule: str | None = None) -> dict:
    """Split eval roots into E-paired (exactly one row per C00..C11) and E-single (one coded condition).

    In the released protocol (Zenodo 14498691) every root has its uncoded C00 file: 33,757 roots have all
    twelve conditions and 137,845 have C00 plus exactly one coded copy, so E-single is also reference-matched.
    Returns a dict with root lists, excluded roots with reasons, and a summary.
    """
    evidence = {}
    if c00_rule is None:
        c00_rule, evidence = detect_c00_token(rows)
    groups = group_by_root(rows)
    paired, single, excluded = [], [], {}

    for root, members in groups.items():
        conds = [condition_of(m, c00_rule) for m in members]
        cnt = Counter(conds)
        if len(members) == 1:
            single.append(root)
            continue
        if any(c > 1 for c in cnt.values()):
            excluded[root] = f"duplicate conditions {dict(cnt)}"
            continue
        coded = [c for c in conds if c != "C00"]
        if sorted(cnt) != ALL_CONDITIONS and len(coded) != 1:
            excluded[root] = f"partial condition set ({len(cnt)} of 12)"
            continue
        bad = [f for f in CONSISTENT_FIELDS if len({getattr(m, f) for m in members}) != 1]
        if bad:
            excluded[root] = f"inconsistent fields {bad}"
            continue
        root_is_member = any(m.FLAC_FILE_NAME == root for m in members)
        c00_member = [m for m in members if condition_of(m, c00_rule) == "C00"][0]
        if root_is_member and c00_member.FLAC_FILE_NAME != root:
            excluded[root] = "root file exists but is not the C00 member"
            continue
        (single if len(coded) == 1 else paired).append(root)

    n_roots = len(groups)
    summary = {
        "c00_rule": c00_rule,
        "codec_value_counts": evidence,
        "n_rows": len(rows),
        "n_roots": n_roots,
        "n_paired_roots": len(paired),
        "n_single_roots": len(single),
        "n_excluded_roots": len(excluded),
        "paired_fraction_of_roots": (len(paired) / n_roots) if n_roots else 0.0,
        "paired_key_counts": dict(Counter(groups[r][0].KEY for r in paired)),
        "single_key_counts": dict(Counter(groups[r][0].KEY for r in single)),
        "paired_attack_counts": dict(Counter(groups[r][0].ATTACK_LABEL for r in paired)),
        "single_condition_counts": dict(sorted(Counter(
            max(condition_of(m, c00_rule) for m in groups[r]) for r in single).items())),
        "n_single_roots_with_c00": sum(len(groups[r]) == 2 for r in single),
        "expected_paired_fraction": "about 0.20 (arXiv 2502.08857 Sec. 4.1)",
    }
    return {"paired": sorted(paired), "single": sorted(single),
            "excluded": dict(sorted(excluded.items())), "summary": summary,
            "groups": groups}


def rows_to_dicts(rows: list[Row]) -> list[dict]:
    return [asdict(r) | {"ROOT": r.root} for r in rows]
