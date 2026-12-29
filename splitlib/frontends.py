"""Speech frontends: waveforms [N, L] + lengths [N] -> frame features [N, T, D] + valid frame lengths.

* `logmel`: real log-Mel filterbank, no parameters, cheap offline experiments.
* `ssl`: wav2vec 2.0 / WavLM / HuBERT / data2vec-audio encoders through Hugging Face transformers.
"""
from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Union

import numpy as np
import torch
from torch import nn


class FrontendError(RuntimeError):
    pass


@dataclass
class FrameFeatures:
    x: torch.Tensor          # [N, T, D]
    lengths: torch.Tensor    # [N], valid frames
    tap: torch.Tensor | None = None     # [N, T, D] a second hidden state, if one was asked for

    def mask(self) -> torch.Tensor:
        """[N, T] bool, True = valid."""
        return torch.arange(self.x.shape[1], device=self.x.device)[None, :] < self.lengths[:, None]


# ------------------------------------------------------------------ log-Mel
@dataclass
class LogMelConfig:
    name: str
    n_mels: int = 80
    n_fft: int = 512
    win: int = 400
    hop: int = 160


def mel_filterbank(n_mels: int, n_fft: int, sample_rate: int = 16000) -> np.ndarray:
    """Triangular HTK-mel filters, [n_mels, n_fft // 2 + 1]."""
    mel_max = 2595 * np.log10(1 + (sample_rate / 2) / 700)
    hz = 700 * (10 ** (np.linspace(0, mel_max, n_mels + 2) / 2595) - 1)
    bins = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    left, centre, right = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    fb = np.maximum(0, np.minimum((bins - left) / (centre - left), (right - bins) / (right - centre)))
    if (fb.sum(1) == 0).any():
        raise FrontendError(f"n_mels={n_mels} is too large for n_fft={n_fft}: empty mel filters")
    return fb.astype(np.float32)


class LogMelFrontend(nn.Module):
    is_ssl = False

    def __init__(self, cfg: LogMelConfig, architecture: dict | None = None):
        super().__init__()
        self.cfg, self.output_dim = cfg, cfg.n_mels
        self.register_buffer("fb", torch.from_numpy(mel_filterbank(cfg.n_mels, cfg.n_fft)), persistent=False)
        self.register_buffer("window", torch.hann_window(cfg.win), persistent=False)

    def architecture(self) -> dict | None:
        return None

    def provenance(self) -> dict:
        return {"frontend": "logmel", "pretrained": False}

    def forward(self, wave: torch.Tensor, lengths: torch.Tensor) -> FrameFeatures:
        c = self.cfg
        with torch.autocast(device_type=wave.device.type, enabled=False):
            # center=False: frame t covers only samples [t*hop, t*hop + n_fft), so padding cannot leak in
            spec = torch.stft(wave.float(), c.n_fft, c.hop, c.win, self.window, center=False,
                              return_complex=True).abs().square()
            x = torch.log(torch.einsum("mf,nft->ntm", self.fb, spec) + 1e-6)
        frames = torch.div(lengths - c.n_fft, c.hop, rounding_mode="floor") + 1
        if int(frames.min()) < 1:
            raise FrontendError(f"clip shorter than one analysis window ({c.n_fft} samples)")
        return FrameFeatures(x, frames)


# ------------------------------------------------------------------ SSL encoders
@dataclass
class SSLConfig:
    name: str
    backbone: str                                   # id in registries/backbones.yaml
    checkpoint: Optional[str] = None                # local directory; null = registry repo @ revision
    mode: Literal["full", "frozen", "last_k"] = "full"
    last_k: Optional[int] = None
    layer: Union[int, Literal["last", "mixture"]] = "last"
    input_normalize: Optional[bool] = None          # null = value recorded in the registry
    gradient_checkpointing: bool = False
    random_init: Optional[dict] = None              # wiring tests only: HF config overrides


def _hf_classes(model_type: str):
    try:
        import transformers as tf
    except ImportError as e:
        raise FrontendError("the ssl frontend needs `pip install -r requirements.txt` (transformers)") from e
    table = {"wav2vec2": (tf.Wav2Vec2Config, tf.Wav2Vec2Model), "wavlm": (tf.WavLMConfig, tf.WavLMModel),
             "hubert": (tf.HubertConfig, tf.HubertModel),
             "data2vec-audio": (tf.Data2VecAudioConfig, tf.Data2VecAudioModel)}
    if model_type not in table:
        raise FrontendError(f"unsupported SSL model_type {model_type!r}; supported: {sorted(table)}")
    return table[model_type]


# Stochastic layer skipping and SpecAugment are off: they would change which weights get gradients.
_FIXED = {"layerdrop": 0.0, "apply_spec_augment": False, "mask_time_prob": 0.0, "mask_feature_prob": 0.0}


class SSLFrontend(nn.Module):
    """hidden_states indexing: 0 = input to transformer block 1; k = output of block k (1..L).
    `layer: last` means k = L. `layer: mixture` is a softmax-weighted sum over all L + 1 states."""
    is_ssl = True

    def __init__(self, cfg: SSLConfig, architecture: dict | None = None):
        super().__init__()
        from .config import REGISTRY_DIR
        from .registry import load_backbones
        registry = load_backbones(REGISTRY_DIR / "backbones.yaml")
        if cfg.backbone not in registry:
            raise FrontendError(f"backbone {cfg.backbone!r} is not in registries/backbones.yaml")
        self.cfg, self.entry = cfg, registry[cfg.backbone]
        if not self.entry.get("model_type"):
            raise FrontendError(f"backbone {cfg.backbone!r} has no `model_type`; its loader is not enabled")
        self.normalize = cfg.input_normalize if cfg.input_normalize is not None \
            else self.entry.get("input_normalize")
        if self.normalize is None:
            raise FrontendError(f"{cfg.backbone}: input normalisation is not recorded in the registry; set "
                                "model.frontend.input_normalize from the converted checkpoint's "
                                "preprocessor_config.json")
        config_cls, model_cls = _hf_classes(self.entry["model_type"])
        if architecture is not None:                       # rebuilding for a saved SPLIT checkpoint
            self.encoder = model_cls(config_cls.from_dict(architecture))
            self._provenance = {"weights": "restored from the SPLIT checkpoint"}
        elif cfg.random_init is not None:
            self.encoder = model_cls(config_cls(**{**cfg.random_init, **_FIXED}))
            self._provenance = {"weights": "RANDOM INITIALISATION - wiring only, not pretrained"}
        else:
            self.encoder = self._load_pretrained(model_cls, REGISTRY_DIR)

        c = self.encoder.config
        self.output_dim, self.n_layers = c.hidden_size, c.num_hidden_layers
        # Group-normalised feature extractors mix padding into valid frames, whatever the mask says.
        # data2vec-audio (no such config field) leaks it through its stacked positional convolutions.
        self.supports_padding = getattr(c, "feat_extract_norm", None) == "layer"
        self.layer = self.n_layers if cfg.layer == "last" else cfg.layer
        if self.layer != "mixture" and not 0 <= self.layer <= self.n_layers:
            raise FrontendError(f"layer={cfg.layer} outside 0..{self.n_layers}")
        self.mix = nn.Parameter(torch.zeros(self.n_layers + 1)) if self.layer == "mixture" else None
        self._set_trainable()
        if cfg.gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()

    # ---- loading
    def _load_pretrained(self, model_cls, registry_dir: Path):
        from .checkpoints import verify_file
        e, cfg = self.entry, self.cfg
        weight_name = e["files"][0]["name"]
        if cfg.checkpoint:
            folder = Path(cfg.checkpoint)
            if not (folder / "config.json").is_file():
                raise FrontendError(f"model.frontend.checkpoint={folder} has no config.json")
            found = [n for n in ("pytorch_model.bin", "model.safetensors") if (folder / n).is_file()]
            if not found:
                raise FrontendError(f"{folder} has neither pytorch_model.bin nor model.safetensors")
            weight_name = next((n for n in found if n in [f["name"] for f in e["files"]]), None)
            if weight_name is None:
                raise FrontendError(f"{folder}: weight files {found} are not listed for {e['id']} in the "
                                    "backbone registry")
            source, revision, weight_path = str(folder), None, folder / weight_name
        elif e["source"] == "huggingface":
            from transformers.utils import cached_file
            source, revision = e["repo"], e["revision"]
            weight_path = Path(cached_file(source, weight_name, revision=revision))
        else:
            raise FrontendError(f"{e['id']} is a fairseq release: convert it to the transformers format and "
                                "set model.frontend.checkpoint to the converted directory (see README)")
        verified = verify_file(e, weight_name, weight_path, registry_dir / "checkpoint_lock.json")
        encoder, info = model_cls.from_pretrained(
            source, revision=revision, output_loading_info=True, dtype=torch.float32,
            use_safetensors=weight_name.endswith(".safetensors"), **_FIXED)
        missing = [k for k in info["missing_keys"] if "masked_spec_embed" not in k]
        if missing or info["mismatched_keys"]:
            raise FrontendError(f"{e['id']}: checkpoint does not cover the encoder; missing={missing[:5]} "
                                f"mismatched={list(info['mismatched_keys'])[:5]}")
        pre = weight_path.parent / "preprocessor_config.json"
        if not cfg.checkpoint and not pre.is_file():
            pre = Path(cached_file(source, "preprocessor_config.json", revision=revision))
        if pre.is_file():
            declared = json.loads(pre.read_text(encoding="utf-8")).get("do_normalize")
            if declared is not None and declared != self.normalize:
                raise FrontendError(f"{e['id']}: checkpoint declares do_normalize={declared}, "
                                    f"configuration uses {self.normalize}")
        self._provenance = {"weights": source, "revision": revision, "file": verified,
                            "unused_checkpoint_keys": len(info["unexpected_keys"])}
        return encoder

    def architecture(self) -> dict:
        return self.encoder.config.to_dict()

    def provenance(self) -> dict:
        return {"frontend": "ssl", "backbone": self.entry["id"], "pretrained": self.cfg.random_init is None,
                "pretraining_data": self.entry["pretraining_data"], "compliance": self.entry["verdict"],
                "input_normalize": self.normalize, "layer": self.layer, "mode": self.cfg.mode,
                **self._provenance}

    # ---- trainable parts
    def _set_trainable(self) -> None:
        cfg, layers = self.cfg, self.encoder.encoder.layers
        used = self.n_layers if self.layer == "mixture" else self.layer
        if cfg.mode == "last_k":
            if not cfg.last_k or not 1 <= cfg.last_k <= used:
                raise FrontendError(f"mode=last_k needs 1 <= last_k <= {used}")
            first = used - cfg.last_k
        elif cfg.last_k is not None:
            raise FrontendError("last_k is only valid with mode=last_k")
        self.encoder.requires_grad_(cfg.mode == "full")
        self.trainable_blocks: list[nn.Module] = []
        if cfg.mode == "last_k":
            self.trainable_blocks = list(layers[first:used])
            for block in self.trainable_blocks:
                block.requires_grad_(True)
            if used == self.n_layers and getattr(self.encoder.config, "do_stable_layer_norm", False):
                self.encoder.encoder.layer_norm.requires_grad_(True)
        # Parameters that cannot reach the output must not sit in the optimiser.
        for block in layers[used:]:
            block.requires_grad_(False)
        if used < self.n_layers and getattr(self.encoder.config, "do_stable_layer_norm", False):
            self.encoder.encoder.layer_norm.requires_grad_(False)
        if hasattr(self.encoder, "masked_spec_embed"):
            self.encoder.masked_spec_embed.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.cfg.mode != "full":              # frozen parts stay in eval mode under a training parent
            self.encoder.eval()
            for block in self.trainable_blocks:
                block.train(mode)
        return self

    # ---- forward
    def frame_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return self.encoder._get_feat_extract_output_lengths(lengths).long()

    def forward(self, wave: torch.Tensor, lengths: torch.Tensor, tap: int | None = None) -> FrameFeatures:
        full = bool((lengths == wave.shape[1]).all())
        if not full and not self.supports_padding:
            raise FrontendError(f"{self.cfg.backbone}: zero padding would change valid frames in this "
                                "architecture; use data.short_clip=repeat")
        sample_mask = torch.arange(wave.shape[1], device=wave.device)[None, :] < lengths[:, None]
        if self.normalize:
            m = sample_mask.to(wave.dtype)
            mean = (wave * m).sum(1, keepdim=True) / lengths[:, None]
            var = ((wave - mean).square() * m).sum(1, keepdim=True) / lengths[:, None]
            wave = (wave - mean) / torch.sqrt(var + 1e-7) * m
        frozen = self.cfg.mode == "frozen"
        with torch.no_grad() if frozen else nullcontext():
            out = self.encoder(wave, attention_mask=None if full else sample_mask.long(),
                               output_hidden_states=True)
        states = out.hidden_states
        if self.mix is not None:
            w = torch.softmax(self.mix, 0)
            x = sum(w[i] * s for i, s in enumerate(states))
        else:
            x = states[self.layer]
        frames = self.frame_lengths(lengths)
        if int(frames.min()) < 1 or x.shape[1] != int(self.frame_lengths(torch.tensor([wave.shape[1]]))[0]):
            raise FrontendError(f"unexpected frame count {x.shape[1]} for {wave.shape[1]} samples")
        return FrameFeatures(x, frames, None if tap is None else states[tap])


FRONTENDS = {"logmel": (LogMelConfig, LogMelFrontend), "ssl": (SSLConfig, SSLFrontend)}
