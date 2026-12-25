"""Processing operators (families F1-F5): online transforms and precomputed pair manifests.

An operator that cannot run (missing ffmpeg encoder, missing pair, wrong rate, wrong hash) raises.
Nothing is ever replaced by identity, by noise or by another family.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE, check_audio, read_audio, resample_to, shift_and_fit
from .folds import Fold


class ProcessingError(RuntimeError):
    pass


# ------------------------------------------------------------------ G.711 mu-law (ITU-T G.711)
def mulaw_encode(x: np.ndarray) -> np.ndarray:
    """float [-1, 1) -> 8-bit G.711 mu-law codewords."""
    pcm = np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int32) >> 2     # 14-bit
    sign = pcm < 0
    mag = np.minimum(np.where(sign, -pcm, pcm), 8158) + 33
    exponent = np.floor(np.log2(mag)).astype(np.int32) - 5
    mantissa = (mag >> (exponent + 1)) & 0x0F
    return (~(np.where(sign, 0x80, 0) | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8)


def mulaw_decode(code: np.ndarray) -> np.ndarray:
    u = ~code.astype(np.int32) & 0xFF
    exponent, mantissa = (u >> 4) & 7, u & 0x0F
    mag = (((mantissa << 1) + 33) << exponent) - 33
    return (np.where(u & 0x80, -mag, mag) * 4 / 32768.0).astype(np.float32)


def _g711(x, params, seed):
    y = mulaw_decode(mulaw_encode(resample_to(x, SAMPLE_RATE, 8000)))
    return shift_and_fit(resample_to(y, 8000, SAMPLE_RATE), 0, x.size, 2, "g711_mulaw"), {}


# ------------------------------------------------------------------ ffmpeg codecs
@lru_cache(maxsize=None)
def ffmpeg_encoders() -> frozenset[str]:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise ProcessingError("ffmpeg is not on PATH; install it or use precomputed pairs for this family")
    out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True).stdout
    return frozenset(m.group(1) for m in re.finditer(r"^\s[A-Z.]{6}\s(\S+)", out, re.M))


def ffmpeg_version() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise ProcessingError("ffmpeg is not on PATH")
    return subprocess.run([exe, "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]


def _ffmpeg_codec(encoder: str, suffix: str):
    def run(x, params, seed):
        if encoder not in ffmpeg_encoders():
            raise ProcessingError(f"this ffmpeg build has no {encoder} encoder")
        exe = shutil.which("ffmpeg")
        raw = ["-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1"]
        with tempfile.TemporaryDirectory(prefix="split_codec_") as tmp:
            # A seekable file is needed: the encoder delay is written to the header after encoding, and
            # the demuxer then removes it, so the round trip is time-aligned.
            coded = str(Path(tmp) / f"coded{suffix}")
            base = [exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "1"]
            enc = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", *raw, "-i", "pipe:0", "-c:a",
                                  encoder, "-b:a", f"{params['bitrate_kbps']}k", coded],
                                 input=x.astype("<f4").tobytes(), capture_output=True)
            if enc.returncode:
                raise ProcessingError(f"{encoder} encoding failed: {enc.stderr.decode(errors='replace')[-400:]}")
            dec = subprocess.run([*base, "-i", coded, *raw, "pipe:1"], capture_output=True)
            if dec.returncode:
                raise ProcessingError(f"{encoder} decoding failed: {dec.stderr.decode(errors='replace')[-400:]}")
        y = np.frombuffer(dec.stdout, dtype="<f4").astype(np.float32)
        return shift_and_fit(y, 0, x.size, 1200, encoder), {}
    return run


# ------------------------------------------------------------------ additive noise
def _noise(x, params, seed):
    power = float(np.mean(x.astype(np.float64) ** 2))
    if power <= 0:
        raise ProcessingError("additive noise: the segment is digital silence, SNR is undefined")
    rng = np.random.Generator(np.random.PCG64(seed))
    noise = rng.standard_normal(x.size)
    if params["colour"] == "pink":                       # 1/f power spectrum
        spec = np.fft.rfft(noise)
        spec /= np.sqrt(np.maximum(np.arange(spec.size), 1))
        spec[0] = 0
        noise = np.fft.irfft(spec, x.size)
    elif params["colour"] != "white":
        raise ProcessingError(f"unknown noise colour {params['colour']!r}")
    noise *= np.sqrt(power / 10 ** (params["snr_db"] / 10) / np.mean(noise ** 2))
    y = (x + noise).astype(np.float32)
    measured = 10 * np.log10(power / np.mean((y.astype(np.float64) - x) ** 2))
    if abs(measured - params["snr_db"]) > 0.1:
        raise ProcessingError(f"measured SNR {measured:.2f} dB, requested {params['snr_db']} dB")
    return y, {"measured_snr_db": round(measured, 3)}


@dataclass(frozen=True)
class OnlineOperator:
    family: str
    param_names: tuple[str, ...]
    run: object
    needs_ffmpeg: str | None = None


ONLINE = {
    "mp3_lame": OnlineOperator("F1", ("bitrate_kbps",), _ffmpeg_codec("libmp3lame", ".mp3"), "libmp3lame"),
    "opus_libopus": OnlineOperator("F1", ("bitrate_kbps",), _ffmpeg_codec("libopus", ".ogg"), "libopus"),
    "g711_mulaw": OnlineOperator("F2", (), _g711),
    "generated_noise": OnlineOperator("F5", ("snr_db", "colour"), _noise),
}


def apply_online(op_id: str, x: np.ndarray, params: dict, seed: int) -> tuple[np.ndarray, dict]:
    y, info = ONLINE[op_id].run(x, params, seed)
    check_audio(y, op_id)
    if y.size != x.size:
        raise ProcessingError(f"{op_id}: output length {y.size} != input length {x.size}")
    return y, info


# ------------------------------------------------------------------ precomputed pairs
PAIR_COLUMNS = ["parent_key", "operator", "family", "params", "path", "preserves_source", "delay_samples",
                "align_peak", "parent_sha256", "sha256", "tool"]


@dataclass(frozen=True)
class PairRow:
    parent_key: str
    operator: str
    family: str
    params: str              # canonical JSON, e.g. {"bandwidth_kbps": 6.0}
    path: str                # relative to the pair manifest's directory
    preserves_source: bool   # speaker and content preserved -> allowed in the paired objective
    delay_samples: int
    align_peak: float
    parent_sha256: str
    sha256: str
    tool: str


class PairIndex:
    def __init__(self, manifest: str | Path, operator: str, family: str):
        self.path = Path(manifest)
        if not self.path.is_file():
            raise ProcessingError(f"{operator}: pair manifest not found: {self.path}")
        self.rows: dict[str, list[PairRow]] = {}
        self.excluded: set[str] = set()
        seen_files = set()
        with open(self.path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != PAIR_COLUMNS:
                raise ProcessingError(f"{self.path}: columns must be {PAIR_COLUMNS}")
            for n, r in enumerate(reader, 2):
                where = f"{self.path.name}:{n}"
                if r["operator"] != operator or r["family"] != family:
                    raise ProcessingError(f"{where}: row belongs to {r['operator']}/{r['family']}, expected "
                                          f"{operator}/{family}")
                if r["preserves_source"] not in ("true", "false"):
                    raise ProcessingError(f"{where}: preserves_source must be true or false")
                if len(r["sha256"]) != 64 or len(r["parent_sha256"]) != 64:
                    raise ProcessingError(f"{where}: sha256 and parent_sha256 are required")
                if r["path"] in seen_files:
                    raise ProcessingError(f"{where}: file {r['path']} is listed twice")
                seen_files.add(r["path"])
                row = PairRow(r["parent_key"], operator, family, json.dumps(json.loads(r["params"]), sort_keys=True),
                              r["path"], r["preserves_source"] == "true", int(r["delay_samples"]),
                              float(r["align_peak"]), r["parent_sha256"], r["sha256"], r["tool"])
                if row.preserves_source:
                    self.rows.setdefault(row.parent_key, []).append(row)
                else:
                    self.excluded.add(row.parent_key)
        for rows in self.rows.values():
            rows.sort(key=lambda r: (r.params, r.path))
        self.excluded -= set(self.rows)

    def load(self, row: PairRow, parent_length: int, tolerance: int) -> np.ndarray:
        path = self.path.parent / row.path
        y = read_audio(path, expected_sha256=row.sha256)
        return shift_and_fit(y, row.delay_samples, parent_length, tolerance, str(path))


# ------------------------------------------------------------------ operator set of one experiment
def validate_operators(cfg, fold: Fold) -> None:
    """Config-time checks: identifiers, families, parameters, registry roles and fold coverage."""
    from .config import REGISTRY_DIR, SYNTHETIC, ConfigError
    from .registry import load_operators
    reg = {i["id"]: i for i in load_operators(REGISTRY_DIR / "operators.yaml")["implementations"]}
    ids = [o.id for o in cfg.processing.operators]
    if len(set(ids)) != len(ids):
        raise ConfigError("processing.operators contains duplicate ids")
    for o in cfg.processing.operators:
        where = f"processing operator {o.id!r}"
        if o.source == "online":
            if o.id not in ONLINE:
                raise ConfigError(f"{where}: no online implementation; available: {sorted(ONLINE)}")
            if ONLINE[o.id].family != o.family:
                raise ConfigError(f"{where} belongs to {ONLINE[o.id].family}, not {o.family}")
            if o.pairs is not None:
                raise ConfigError(f"{where}: `pairs` is only for source=precomputed")
            if set(o.params) != set(ONLINE[o.id].param_names) or \
                    any(not isinstance(v, list) or not v for v in o.params.values()):
                raise ConfigError(f"{where}: params must give a non-empty list for each of "
                                  f"{list(ONLINE[o.id].param_names)}")
        else:
            if not o.pairs:
                raise ConfigError(f"{where}: source=precomputed needs `pairs` (pair manifest CSV)")
            if o.params:
                raise ConfigError(f"{where}: parameters of precomputed pairs come from the pair manifest")
        if cfg.track == SYNTHETIC:
            continue
        if o.id not in reg:
            raise ConfigError(f"{where} is not in registries/operators.yaml")
        if reg[o.id]["family"][:2] != o.family:
            raise ConfigError(f"{where}: registry family is {reg[o.id]['family']}, config says {o.family}")
        if o.family in fold.seen:
            if reg[o.id].get("held_out_L2"):
                raise ConfigError(f"{where} is reserved as an unseen implementation (held_out_L2) and must "
                                  "not be trained on")
            allowed = reg[o.id].get("train") or []
            main = reg[o.id].get("param")
            if o.source == "online" and main in o.params and not set(o.params[main]) <= set(allowed):
                raise ConfigError(f"{where}: {main}={o.params[main]} is outside the registered training values "
                                  f"{allowed}")


class OperatorSet:
    """Operators of an experiment grouped by family. `families` limits what may be opened: training
    passes the seen families only, so held-out pair manifests are never even read."""

    def __init__(self, operators, families: tuple[str, ...]):
        self.by_family = {f: sorted((o for o in operators if o.family == f), key=lambda o: o.id) for f in families}
        missing = [f for f, ops in self.by_family.items() if not ops]
        if missing:
            raise ProcessingError(f"no operator configured for {missing}. Add one, or declare a reduced "
                                  "exploratory fold with processing.omit")
        self.pairs: dict[str, PairIndex] = {}
        self.tolerance = {}
        for ops in self.by_family.values():
            for o in ops:
                if o.source == "precomputed":
                    self.pairs[o.id] = PairIndex(o.pairs, o.id, o.family)
                    self.tolerance[o.id] = o.length_tolerance
                elif ONLINE[o.id].needs_ffmpeg and ONLINE[o.id].needs_ffmpeg not in ffmpeg_encoders():
                    raise ProcessingError(f"{o.id}: this ffmpeg build has no {ONLINE[o.id].needs_ffmpeg}")

    def availability(self, parent_keys, family: str | None = None) -> dict:
        """Parents excluded by provenance (speaker/content not preserved) and parents with no pair at all."""
        excluded, missing = set(), {}
        for op, index in self.pairs.items():
            if family is not None and op not in {o.id for o in self.by_family[family]}:
                continue
            absent = [k for k in parent_keys if k not in index.rows]
            excluded |= {k for k in absent if k in index.excluded}
            lost = [k for k in absent if k not in index.excluded]
            if lost:
                missing[op] = lost
        return {"excluded": excluded, "missing": missing}

    def check_training_parameters(self) -> None:
        """Precomputed training views may only use parameter values registered for training."""
        from .config import REGISTRY_DIR
        from .registry import load_operators
        reg = {i["id"]: i for i in load_operators(REGISTRY_DIR / "operators.yaml")["implementations"]}
        for op, index in self.pairs.items():
            name = reg[op].get("param")
            if name in (None, "none"):
                continue
            used = {json.loads(r.params).get(name) for rows in index.rows.values() for r in rows}
            if not used <= set(reg[op].get("train") or []):
                raise ProcessingError(f"{op}: pairs use {name}={sorted(map(str, used))}, registered training values "
                                      f"are {reg[op].get('train')} (registries/operators.yaml)")

    def fingerprint(self) -> str:
        from dataclasses import asdict

        from .config import digest
        ops = {f: [{k: v for k, v in asdict(o).items() if k != "pairs"} for o in ops]
               for f, ops in self.by_family.items()}
        pairs = {op: {k: [r.sha256 for r in rows] for k, rows in idx.rows.items()} for op, idx in self.pairs.items()}
        return digest({"operators": ops, "pairs": pairs})

    def provenance(self) -> dict:
        info = {op: {"tools": sorted({r.tool for rows in idx.rows.values() for r in rows}),
                     "parents": len(idx.rows), "excluded_parents": len(idx.excluded)}
                for op, idx in self.pairs.items()}
        if any(ONLINE[o.id].needs_ffmpeg for ops in self.by_family.values() for o in ops if o.id in ONLINE):
            info["ffmpeg"] = ffmpeg_version()
        return info
