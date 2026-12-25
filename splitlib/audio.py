"""Audio reading and segment handling. Everything is mono float32 at 16 kHz."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16000


class AudioError(ValueError):
    pass


def read_audio(path: str | Path, expected_sha256: str | None = None, resample: bool = False) -> np.ndarray:
    """Read mono audio. Corpora must already be 16 kHz mono; `resample=True` (single-file inference)
    converts explicitly. With `expected_sha256` the exact file bytes are verified first."""
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"audio file not found: {path}")
    data = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise AudioError(f"{path}: content does not match the hash in the pair manifest (stale cache?)")
    x, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if x.shape[1] != 1 or rate != SAMPLE_RATE:
        if not resample:
            raise AudioError(f"{path}: expected 16 kHz mono, got {rate} Hz with {x.shape[1]} channel(s)")
        x = x.mean(1, keepdims=True)
        x = resample_to(x[:, 0], rate, SAMPLE_RATE)[:, None]
    x = x[:, 0]
    check_audio(x, str(path))
    return x


def resample_to(x: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    """Polyphase resampling with a linear-phase filter (no delay)."""
    if rate_in == rate_out:
        return x
    g = int(np.gcd(rate_in, rate_out))
    return resample_poly(x, rate_out // g, rate_in // g).astype(np.float32)


def check_audio(x: np.ndarray, where: str) -> None:
    if x.ndim != 1 or x.size == 0:
        raise AudioError(f"{where}: empty or non-mono audio")
    if not np.isfinite(x).all():
        raise AudioError(f"{where}: non-finite samples")


def segment_bounds(n: int, target: int, position: int = 0) -> tuple[int, int]:
    """[start, stop) of the parent's segment. `position` is a stable integer; 0 = the first segment."""
    if n <= target:
        return 0, n
    start = position % (n - target + 1)
    return start, start + target


def pad_segment(x: np.ndarray, target: int, policy: str) -> tuple[np.ndarray, int]:
    """Bring a segment to `target` samples; returns (audio, number of valid samples)."""
    if x.size > target:
        raise AudioError("segment longer than the target length")
    if x.size == target:
        return x, target
    if policy == "repeat":
        return np.tile(x, target // x.size + 1)[:target], target
    return np.pad(x, (0, target - x.size)), x.size


def shift_and_fit(y: np.ndarray, delay: int, length: int, tolerance: int, where: str) -> np.ndarray:
    """Remove a known processing delay and match the parent's length within `tolerance` samples."""
    y = y[delay:] if delay >= 0 else np.pad(y, (-delay, 0))
    if abs(y.size - length) > tolerance:
        raise AudioError(f"{where}: processed length {y.size} differs from parent length {length} by more "
                         f"than {tolerance} samples")
    return y[:length] if y.size >= length else np.pad(y, (0, length - y.size))


def estimate_delay(ref: np.ndarray, proc: np.ndarray, max_lag: int = 1600) -> tuple[int, float]:
    """Lag of `proc` behind `ref` at the normalised cross-correlation peak, and the peak value."""
    n = int(2 ** np.ceil(np.log2(ref.size + proc.size)))
    cc = np.fft.irfft(np.fft.rfft(proc, n) * np.conj(np.fft.rfft(ref, n)), n)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    values = cc[lags] / (np.linalg.norm(ref) * np.linalg.norm(proc) + 1e-12)
    best = int(np.argmax(np.abs(values)))
    return int(lags[best]), float(values[best])
