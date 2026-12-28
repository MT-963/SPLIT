"""Build precomputed pair manifests: run a codec over whole utterances, or register files produced elsewhere."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .audio import SAMPLE_RATE, check_audio, estimate_delay, read_audio, resample_to
from .corpora import Corpus
from .processing import ONLINE, PAIR_COLUMNS, ProcessingError, apply_online, ffmpeg_version
from .records import base_split
from .schedule import stable_hash

MIN_ALIGN_PEAK = 0.3       # below this the correlation peak is not trusted and no delay is removed


# ------------------------------------------------------------------ neural codecs (F3) via transformers
NEURAL = {   # id -> (transformers class, repository, forward argument, parameter name)
    "encodec_24k": ("EncodecModel", "facebook/encodec_24khz", "bandwidth", "bandwidth_kbps"),
    "dac_16k": ("DacModel", "descript/dac_16khz", "n_quantizers", "n_codebooks"),
    "mimi": ("MimiModel", "kyutai/mimi", "num_quantizers", "n_codebooks"),
}


class NeuralCodec:
    """Encode + decode with a transformers codec model at its native rate."""

    def __init__(self, op_id: str, source: str | None = None, device: str = "cpu", model=None):
        import transformers
        cls, repo, self.argument, self.param = NEURAL[op_id]
        source = source or repo
        self.model = model if model is not None else getattr(transformers, cls).from_pretrained(source)
        self.model.to(device).eval()
        self.device, self.rate = device, self.model.config.sampling_rate
        self.tool = f"transformers {transformers.__version__} {cls} {source} commit=" \
                    f"{getattr(self.model.config, '_commit_hash', None) or 'local'}"

    @torch.no_grad()
    def __call__(self, x: np.ndarray, params: dict) -> np.ndarray:
        if set(params) != {self.param}:
            raise ProcessingError(f"this codec takes exactly one parameter: {self.param}")
        wave = torch.from_numpy(resample_to(x, SAMPLE_RATE, self.rate))[None, None].to(self.device)
        y = self.model(wave, **{self.argument: params[self.param]}).audio_values
        return resample_to(y.reshape(-1).float().cpu().numpy(), self.rate, SAMPLE_RATE)


# ------------------------------------------------------------------ enhancement (F4) via SpeechBrain
METRICGAN = ("speechbrain/metricgan-plus-voicebank", "a196ce26b3bdace6fa1d819017584bdbcce462a8")


class MetricGANPlus:
    """MetricGAN+ masking of the log-magnitude spectrum with the noisy phase. Needs `pip install speechbrain`."""

    def __init__(self, source: str | None = None, device: str = "cpu"):
        import speechbrain
        from speechbrain.inference.enhancement import SpectralMaskEnhancement
        from speechbrain.utils.fetching import LocalStrategy
        repo, revision = METRICGAN
        files = ["hyperparams.yaml", "enhance_model.ckpt"]
        if source is None:
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(repo, revision=revision, allow_patterns=files))
        else:
            folder = Path(source)
        self.model = SpectralMaskEnhancement.from_hparams(source=str(folder), savedir=str(folder),
                                                          local_strategy=LocalStrategy.NO_LINK,
                                                          run_opts={"device": device})
        self.tool = f"speechbrain {speechbrain.__version__} {repo} weights sha256={_sha(folder / files[1])}"

    @torch.no_grad()
    def __call__(self, x: np.ndarray, params: dict) -> np.ndarray:
        if params:
            raise ProcessingError("metricganplus takes no parameters")
        y = self.model.enhance_batch(torch.from_numpy(x)[None], lengths=torch.ones(1))
        return y[0].float().cpu().numpy()


def processor(op_id: str, source: str | None = None, device: str = "cpu"):
    """(callable(x, params) -> y, tool description, family) for a built-in codec, enhancer or online operator."""
    if op_id in NEURAL:
        codec = NeuralCodec(op_id, source, device)
        return codec, codec.tool, "F3"
    if op_id == "metricganplus":
        enhancer = MetricGANPlus(source, device)
        return enhancer, enhancer.tool, "F4"
    if op_id in ONLINE:
        op = ONLINE[op_id]
        tool = ffmpeg_version() if op.needs_ffmpeg else "splitlib.processing"
        return (lambda x, p: apply_online(op_id, x, p, stable_hash("pairs", op_id, x.size))[0]), tool, op.family
    raise ProcessingError(f"no built-in processor {op_id!r}; available: {sorted([*NEURAL, *ONLINE, 'metricganplus'])}. "
                          "Use register-pairs for files made with another tool")


# ------------------------------------------------------------------ manifest rows
def _references(corpus: Corpus, splits: list[str]):
    """Reference utterances of every named split; `dev` includes dev_select / dev_cal / dev_probe rows."""
    found = {s: [r for r in corpus.records if s in (r.split, base_split(r.split)) and r.view == "reference"]
             for s in splits}
    if empty := [s for s, records in found.items() if not records]:
        raise ProcessingError(f"no reference utterances in {empty}")
    return list(dict.fromkeys(r for records in found.values() for r in records))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row(parent_key, op_id, family, params, path, base, preserves, ref, proc, parent_path, tool, delay=None) -> dict:
    lag, peak = estimate_delay(ref, proc)
    if delay is None:
        delay = lag if abs(peak) >= MIN_ALIGN_PEAK else 0
    return {"parent_key": parent_key, "operator": op_id, "family": family, "params": json.dumps(params, sort_keys=True),
            "path": path.relative_to(base).as_posix(), "preserves_source": "true" if preserves else "false",
            "delay_samples": delay, "align_peak": round(peak, 4), "parent_sha256": _sha(parent_path),
            "sha256": _sha(path), "tool": tool}


def _summary(rows: list[dict], clipped: int = 0) -> dict:
    peaks = [abs(float(r["align_peak"])) for r in rows]
    delays = [int(r["delay_samples"]) for r in rows]
    return {"rows": len(rows), "median_align_peak": float(np.median(peaks)),
            "weakly_aligned": sum(p < MIN_ALIGN_PEAK for p in peaks), "delay_min_max": [min(delays), max(delays)],
            "files_clipped_to_full_scale": clipped}


def make_pairs(corpus: Corpus, splits: list[str], op_id: str, family: str, process, tool: str, params_list: list[dict],
               out_dir: str | Path, preserves_source: bool = True, shard: tuple[int, int] = (0, 1)) -> dict:
    """Process every reference utterance of `splits`. An interrupted build continues where it stopped.
    `shard=(k, n)` takes every n-th utterance from the k-th on; each shard needs its own `out_dir` (merge_pairs)."""
    out_dir = Path(out_dir)
    manifest = out_dir / f"{op_id}.csv"
    (out_dir / "audio" / op_id).mkdir(parents=True, exist_ok=True)
    rows = []
    if manifest.exists():
        with open(manifest, encoding="utf-8", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r["sha256"] and r["tool"]]
        if any(r["tool"] != tool for r in rows):
            raise ProcessingError(f"{manifest} was built with a different tool version; use a new directory")
    done = {(r["parent_key"], r["params"]) for r in rows}
    clipped = 0
    with open(manifest, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, PAIR_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        for record in _references(corpus, splits)[shard[0]::shard[1]]:
            x = None
            for params in params_list:
                text = json.dumps(params, sort_keys=True)
                if (record.key, text) in done:
                    continue
                x = read_audio(corpus.audio_path(record)) if x is None else x
                y = np.asarray(process(x, params), dtype=np.float32)
                check_audio(y, f"{op_id}: {record.key}")
                clipped += bool(np.abs(y).max() > 1)
                path = out_dir / "audio" / op_id / f"{record.utt}-{stable_hash(record.key, text):016x}.flac"
                sf.write(path, np.clip(y, -1, 1), SAMPLE_RATE, subtype="PCM_16")
                y = read_audio(path)
                rows.append(_row(record.key, op_id, family, params, path, out_dir, preserves_source, x, y,
                                 corpus.audio_path(record), tool))
                writer.writerow(rows[-1])
                fh.flush()
    return {"manifest": str(manifest), **_summary(rows, clipped)}


def merge_pairs(manifests: list[str | Path], out: str | Path) -> int:
    """One manifest over several shards. Audio stays where it is, below the folder of `out`."""
    out, rows = Path(out), []
    for manifest in map(Path, manifests):
        with open(manifest, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                path = manifest.parent / r["path"]
                if not path.is_file():
                    raise ProcessingError(f"{manifest}: {r['path']} is missing")
                rows.append({**r, "path": path.relative_to(out.parent).as_posix()})
    if len({(r["parent_key"], r["params"]) for r in rows}) != len(rows):
        raise ProcessingError(f"{out}: the shards overlap")
    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, PAIR_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def register_pairs(corpus: Corpus, splits: list[str], op_id: str, family: str, processed_dir: str | Path, tool: str,
                   params: dict, preserves_source: bool, delay: int | None = None) -> dict:
    """Index processed files made elsewhere. File `<utt>.flac|.wav` in `processed_dir` belongs to `<utt>`."""
    base = Path(processed_dir)
    manifest = base / f"{op_id}.csv"
    if manifest.exists():
        raise ProcessingError(f"{manifest} exists; it is not overwritten")
    rows = []
    for r in _references(corpus, splits):
        found = [p for ext in ("flac", "wav") if (p := base / f"{r.utt}.{ext}").is_file()]
        if len(found) != 1:
            raise ProcessingError(f"{r.key}: expected one processed file {r.utt}.flac or .wav in {base}, "
                                  f"found {len(found)}")
        x, y = read_audio(corpus.audio_path(r)), read_audio(found[0])
        rows.append(_row(r.key, op_id, family, params, found[0], base, preserves_source, x, y,
                         corpus.audio_path(r), tool, delay))
    with open(manifest, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, PAIR_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return {"manifest": str(manifest), **_summary(rows)}
