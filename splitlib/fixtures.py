"""Synthetic corpus for tests and the offline smoke run. NOT speech; never usable in a research track.

Bona fide = jittered harmonic tone; spoof = the same generator plus an amplitude-modulated component near
2.4 kHz, so the task is learnable and survives telephone bandwidth. The audio is written in the native
layouts of ASVspoof 5 and ASVspoof 2019 LA as well as a CSV manifest."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import SAMPLE_RATE
from .corpora import Corpus
from .pairs import make_pairs
from .records import DEV, EVAL, TRAIN, Record, write_manifest
from .schedule import stable_hash

TOOL = "SYNTHETIC FIXTURE - not a real codec or enhancer"


def tone(seed: int, pitch: float, spoof: bool, seconds: float) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    f0 = 100 + 12 * pitch + rng.uniform(-3, 3)
    phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.02 * np.sin(2 * np.pi * rng.uniform(3, 6) * t))) / SAMPLE_RATE
    x = sum(rng.uniform(0.3, 1) / k * np.sin(k * phase + rng.uniform(0, 6.28)) for k in range(1, 9))
    x = x * (0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(1, 3) * t)) + 0.02 * rng.standard_normal(t.size)
    if spoof:
        x = x + 0.5 * np.sin(2 * np.pi * rng.uniform(2300, 2500) * t) * (1 + np.sin(2 * np.pi * 50 * t))
    return (0.3 * x / np.abs(x).max()).astype(np.float32)


def fake_codec(x: np.ndarray, params: dict) -> np.ndarray:
    """Block-wise coarse quantisation of the spectrum: stand-in for F3."""
    n = 256
    blocks = np.pad(x, (0, -x.size % n)).reshape(-1, n)
    spec = np.fft.rfft(blocks, axis=1)
    step = params["step"]
    q = np.round(spec.real / step) * step + 1j * np.round(spec.imag / step) * step
    return np.fft.irfft(q, n, axis=1).reshape(-1)[:x.size].astype(np.float32)


def fake_enhancer(x: np.ndarray, params: dict) -> np.ndarray:
    """Spectral gating: stand-in for F4."""
    spec = np.fft.rfft(x)
    mag = np.abs(spec)
    return np.fft.irfft(np.where(mag < np.quantile(mag, params["gate"]), 0, spec), x.size).astype(np.float32)


def make_fixtures(root: str | Path, seconds: float = 1.2, train_speakers: int = 8, dev_speakers: int = 12,
                  utts: int = 6) -> dict:
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty")
    asv5, la, manifest = root / "asvspoof5", root / "asvspoof2019_la", []
    for d in (asv5, la):
        d.mkdir(parents=True)
    layout = {TRAIN: ("T", "flac_T", train_speakers), DEV: ("D", "flac_D", dev_speakers), EVAL: ("E", "flac_E", 4)}
    protocols, la_protocols, n = {}, {}, 0
    for split, (tag, folder, speakers) in layout.items():
        (asv5 / folder).mkdir()
        lines, la_lines = [], []
        for s in range(speakers):
            speaker, gender = f"{tag}_{s:04d}", "FM"[s % 2]
            for u in range(utts):
                n += 1
                utt, spoof = f"{tag}_{n:010d}", u % 2 == 1
                attack = f"A{1 + (s + u) % 4:02d}" if spoof else "bonafide"
                key = "spoof" if spoof else "bonafide"
                x = tone(stable_hash("fixture", utt), s % 8 + 0.3 * "TDE".index(tag), spoof, seconds)
                sf.write(asv5 / folder / f"{utt}.flac", x, SAMPLE_RATE, subtype="PCM_16")
                lines.append(f"{speaker} {utt} {gender} - - - {'AC1' if spoof else '-'} {attack} {key} -")
                la_lines.append(f"LA_{speaker} {utt} - {attack if spoof else '-'} {key}")
                manifest.append(Record("fixture", split, utt, f"{folder}/{utt}.flac", int(spoof), speaker, gender,
                                       attack if spoof else "", provenance="synthetic" if spoof else "recorded"))
                if split == EVAL and u < 2:                       # one coded copy, as in the ASVspoof 5 eval set
                    coded = f"E_9{n:09d}"
                    sf.write(asv5 / folder / f"{coded}.flac", fake_codec(x, {"step": 0.5}), SAMPLE_RATE, subtype="PCM_16")
                    lines.append(f"{speaker} {coded} {gender} C04 1 {utt} {'AC1' if spoof else '-'} {attack} {key} -")
        for table, base, rows in ((protocols, asv5, lines), (la_protocols, la, la_lines)):
            table[split] = str(base / f"SYNTHETIC.{split}.txt")
            Path(table[split]).write_text("\n".join(rows) + "\n", encoding="utf-8")
    write_manifest(manifest, root / "manifest.csv")
    audio = {split: str(asv5 / folder) for split, (_, folder, _) in layout.items()}
    corpora = {"asvspoof5": {"name": "asvspoof5", "protocols": protocols, "audio_roots": audio},
               "asvspoof2019_la": {"name": "asvspoof2019_la", "protocols": la_protocols, "audio_roots": audio},
               "manifest": {"name": "manifest", "path": str(root / "manifest.csv"), "audio_root": str(asv5)}}
    pairs = {}
    for name, dataset in (("asvspoof5", "asvspoof5"), ("asvspoof2019_la", "asvspoof2019_la"), ("manifest", "fixture")):
        corpus = Corpus([r if dataset == "fixture" else Record(**{**r.__dict__, "dataset": dataset}) for r in manifest],
                        {s: asv5 for s in layout})
        for op, family, fn, params in (("fixture_codec", "F3", fake_codec, [{"step": 0.5}, {"step": 1.0}]),
                                       ("fixture_enhancer", "F4", fake_enhancer, [{"gate": 0.5}])):
            make_pairs(corpus, [TRAIN, DEV], op, family, fn, TOOL, params,
                       root / "pairs" / name)
            pairs[(name, op)] = str(root / "pairs" / name / f"{op}.csv")
    return {"corpora": corpora, "pairs": {n: {op: p for (m, op), p in pairs.items() if m == n} for n in corpora}}


def fixture_config(fx: dict, corpus: str = "asvspoof5", preset: str = "E", held_out: str = "F3", out_dir: str = "runs",
                   frontend: dict | None = None, backend: dict | None = None, **train) -> dict:
    """Raw configuration (before validation) of a tiny CPU experiment on the fixtures."""
    pre = {"source": "precomputed"}
    return {
        "track": "SYNTHETIC",
        "run": {"name": "smoke", "out_dir": str(out_dir), "seed": 0, "device": "cpu"},
        "data": {"corpus": fx["corpora"][corpus], "duration_s": 1.0},
        "processing": {"held_out": held_out, "operators": [
            {"id": "mp3_lame", "family": "F1", "params": {"bitrate_kbps": [32, 64]}},
            {"id": "g711_mulaw", "family": "F2"},
            {"id": "fixture_codec", "family": "F3", "pairs": fx["pairs"][corpus]["fixture_codec"], **pre},
            {"id": "fixture_enhancer", "family": "F4", "pairs": fx["pairs"][corpus]["fixture_enhancer"], **pre},
            {"id": "generated_noise", "family": "F5", "params": {"snr_db": [10, 20], "colour": ["white", "pink"]}}]},
        "model": {"frontend": frontend or {"name": "logmel", "n_mels": 40}, "backend": backend or {"name": "aasist"}},
        "objective": {"preset": preset},
        "batch": {"parents": 8},
        "optim": {"lr_ssl": 1e-3, "lr_other": 1e-3},
        "train": {"max_updates": 4, "eval_every": 2, "log_every": 1, **train},
        "dcf": {"cost_reject_bonafide": 1.0, "cost_accept_spoof": 10.0, "prior_spoof": 0.05,
                "source": "ASVspoof 5 evaluation package"}}


# Tiny randomly initialised encoders with the real architectures (wiring only).
def tiny_ssl(backbone: str = "w2v2_base_ls960_hf", **options) -> dict:
    return {"name": "ssl", "backbone": backbone, **options, "random_init": {
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64,
        "conv_dim": [16] * 7, "num_conv_pos_embeddings": 16, "num_conv_pos_embedding_groups": 2}}
