"""Hierarchical YAML config loading and validation (hardware-independent).

Order: base.yaml -> hardware/<x>.yaml -> experiment/<y>.yaml -> CLI overrides "a.b=value".
"""
from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path
from typing import Any

import yaml

from .registry import load_backbones, check_backbone_allowed


class ConfigError(ValueError):
    pass


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_override(cfg: dict, item: str) -> None:
    key, _, raw = item.partition("=")
    if not _:
        raise ConfigError(f"override must look like a.b=value, got {item!r}")
    value = yaml.safe_load(raw)
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def load_config(files: list[str | Path], overrides: list[str] | None = None) -> dict:
    cfg: dict[str, Any] = {}
    for f in files:
        with open(f) as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh) or {})
    for o in overrides or []:
        apply_override(cfg, o)
    return cfg


def validate_config(cfg: dict, registry_dir: str | Path) -> dict:
    """Validate a resolved config. Returns a dict of derived values. Raises ConfigError."""
    hw, batch, model, data = cfg["hardware"], cfg["batch"], cfg["model"], cfg["data"]

    world = int(hw.get("world_size", 1))
    n_global = int(batch["per_group_n"])
    if world < 1:
        raise ConfigError("hardware.world_size must be >= 1")
    if n_global % world != 0:
        raise ConfigError(
            f"batch.per_group_n={n_global} is GLOBAL and must be divisible by world_size={world}"
        )
    n_local = n_global // world
    if n_global < int(batch["n_min_group"]):
        raise ConfigError("batch.per_group_n must be >= batch.n_min_group")

    if int(batch.get("grad_accum", 1)) > 1:
        warnings.warn(
            "grad_accum > 1 accumulates gradients only. L_inv, L_var and L_orth are computed per "
            f"micro-step on the global statistical batch of per_group_n={n_global}; accumulation "
            "does not enlarge it.",
            stacklevel=2,
        )

    if model["regime"] not in {"finetune", "frozen", "partial"}:
        raise ConfigError(f"unknown model.regime {model['regime']!r}")
    if cfg["cache"].get("ssl_features") and model["regime"] != "frozen":
        raise ConfigError("cache.ssl_features is only valid with model.regime=frozen")
    if str(model.get("backend_norm", "")).lower() == "batchnorm":
        raise ConfigError("BatchNorm is not allowed in the heads/back-end norm (audit B.3.4)")

    if data["track"] not in {"O-C", "C1-C", "X"}:
        raise ConfigError(f"unknown data.track {data['track']!r}")
    backbones = load_backbones(Path(registry_dir) / "backbones.yaml")
    check_backbone_allowed(backbones, model["backbone"], data["track"])

    sel = cfg.get("selection", {})
    roles = [sel.get("model_selection_split"), sel.get("calibration_split"), sel.get("probe_split")]
    if len(set(roles)) != 3:
        raise ConfigError("Dev-Select, Dev-Cal and Dev-Probe must be three different splits")

    if data.get("allow_locked_eval") and not (Path(data["splits_dir"]) / "FREEZE.json").exists():
        raise ConfigError("data.allow_locked_eval=true requires data_splits/FREEZE.json")

    if not cfg["loss"].get("use_cov") and float(cfg["loss"].get("lambda_cov", 0)) != 0:
        raise ConfigError("lambda_cov must be 0 when use_cov is false (L_cov is ablation-only)")

    return {"world_size": world, "per_group_n_global": n_global, "per_group_n_local": n_local}


def dump_resolved(cfg: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(cfg, indent=2, sort_keys=True))
