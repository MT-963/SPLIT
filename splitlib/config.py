"""Typed YAML configuration: strict keys, strict types, CLI overrides, cross-field checks.

Merge order: every `-c file.yaml` in sequence, then every `--set a.b=value`.
Pluggable components (`data.corpus`, `model.frontend`, `model.backend`) carry a `name`; changing the
name in a later file or override discards the options of the previous component, so stale options
can never leak into a different component.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_DIR = REPO_ROOT / "registries"
COMPONENT_PATHS = {("data", "corpus"), ("model", "frontend"), ("model", "backend")}
SYNTHETIC = "SYNTHETIC"


class ConfigError(ValueError):
    pass


# ------------------------------------------------------------------ schema
@dataclass
class RunConfig:
    name: str = "split"
    out_dir: str = "runs"
    seed: int = 0
    device: Literal["auto", "cpu", "cuda"] = "auto"
    deterministic: bool = True


@dataclass
class DevSplitConfig:
    """Used when the corpus does not already declare dev_select / dev_cal / dev_probe splits."""
    seed: int = 20261217
    select: float = 0.4
    cal: float = 0.3
    probe: float = 0.3


@dataclass
class DataConfig:
    corpus: dict = field(default_factory=dict)      # {name: <adapter>, ...adapter options}
    duration_s: float = 4.0
    short_clip: Literal["repeat", "zero_pad"] = "repeat"
    dev_split: DevSplitConfig = field(default_factory=DevSplitConfig)
    allowed_speaker_overlap: bool = False


@dataclass
class OperatorConfig:
    id: str
    family: Literal["F1", "F2", "F3", "F4", "F5"]
    source: Literal["online", "precomputed"] = "online"
    params: dict = field(default_factory=dict)      # online: name -> list of allowed values
    pairs: Optional[str] = None                     # precomputed: pair manifest CSV
    length_tolerance: int = 800                     # samples a processed file may fall short


@dataclass
class ProcessingConfig:
    held_out: Literal["F1", "F2", "F3", "F4", "F5"] = "F3"
    omit: list[str] = field(default_factory=list)   # non-empty = reduced exploratory fold
    operators: list[OperatorConfig] = field(default_factory=list)


@dataclass
class HeadsConfig:
    dim_a: int = 128
    dim_p: int = 32
    depth: int = 1
    # The processing branch (presets D and E):
    proc_stop_gradient: bool = False      # True: it does not train the frontend and backend it reads from
    proc_layer: Optional[int] = None      # None: it reads h; k: mean and std over time of SSL hidden state k
    proc_depth: Optional[int] = None      # layers of its projection head; None = depth
    adv_hidden: Optional[int] = None      # hidden units of the source adversary (preset E-ADV only)


@dataclass
class ModelConfig:
    frontend: dict = field(default_factory=dict)
    backend: dict = field(default_factory=dict)
    heads: HeadsConfig = field(default_factory=HeadsConfig)


@dataclass
class ObjectiveConfig:
    preset: Literal["A", "B", "C", "D", "E", "INV", "E-ADV", "DACL"] = "E"
    lambda_inv: Optional[float] = None    # None = 1.0 when the preset uses the term
    lambda_var: Optional[float] = None
    lambda_proc: Optional[float] = None
    lambda_orth: Optional[float] = None
    lambda_cov: Optional[float] = None    # not part of any preset: None = off; allowed with C, D and E
    gamma: float = 1.0
    eps: float = 1e-4
    # Presets INV and DACL:
    inv_distance: Optional[Literal["mse", "cosine"]] = None    # None = mse
    inv_weight_bonafide: Optional[float] = None   # class-conditional consistency; the two weights sum to 1
    inv_weight_spoof: Optional[float] = None      # both None: plain mean over all pairs
    # Preset E-ADV only; alpha = grl_alpha_max * (2 / (1 + exp(-grl_steepness * p)) - 1), p = completed updates / max_updates
    lambda_adv: Optional[float] = None
    grl_alpha_max: Optional[float] = None
    grl_steepness: Optional[float] = None
    # Preset DACL only: B plus the terms whose weight is set (s original logit, s' processed logit, t = 2y - 1)
    lambda_skl: Optional[float] = None            # symmetric KL between the two Bernoulli posteriors
    lambda_feat: Optional[float] = None           # squared distance of the L2-normalised embeddings
    pair_weight_bonafide: Optional[float] = None  # class weights of skl and feat, not renormalised; None = 1
    pair_weight_spoof: Optional[float] = None
    lambda_dir: Optional[float] = None            # relu(t (sg(s) - s') - dir_delta)
    dir_delta: Optional[float] = None
    lambda_dac: Optional[float] = None            # relu(target - t (s' - dac_threshold))^2 where the original is correct
    dac_target: Optional[Literal["fixed", "adaptive", "shuffled"]] = None    # dac_margin; own margin; another parent's
    dac_margin: Optional[float] = None            # the fixed target, or the cap of the original margins
    dac_threshold: Optional[float] = None


@dataclass
class BatchConfig:
    parents: int = 64            # P source utterances -> N = 2P views, groups of P/2
    accumulate: int = 1          # gradient accumulation only; never enlarges the group statistics


@dataclass
class OptimConfig:
    lr_ssl: float = 1e-5
    lr_other: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: Optional[float] = 5.0
    schedule: Literal["constant", "cosine"] = "constant"    # cosine: down to 0 at train.max_updates
    warmup: int = 0                                         # updates of linear warm-up


@dataclass
class TrainConfig:
    max_updates: Optional[int] = None
    eval_every: Optional[int] = None
    select_on: list[str] = field(default_factory=lambda: ["reference"])   # best.pt: lowest mean EER over these; seen families only
    select_parents: int = 2000    # dev_select parents per class for each family in select_on; reference always uses all
    select_scores: Optional[Literal["autocast"]] = None    # None: exact last layer; autocast: as in runs before d773043
    ema: Optional[float] = None   # decay of a running average of the weights; it is what is selected, calibrated, evaluated
    log_every: int = 10
    amp: Literal["off", "bf16", "fp16"] = "off"
    num_workers: int = 0
    eval_batch: int = 32


@dataclass
class DCFConfig:
    """Costs and prior for the bona fide / spoof decision. No default: must be explicit."""
    cost_reject_bonafide: Optional[float] = None
    cost_accept_spoof: Optional[float] = None
    prior_spoof: Optional[float] = None
    source: Optional[str] = None


@dataclass
class Config:
    track: Literal["O-C", "C1-C", "X", "SYNTHETIC"] = "C1-C"
    run: RunConfig = field(default_factory=RunConfig)
    data: DataConfig = field(default_factory=DataConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    batch: BatchConfig = field(default_factory=BatchConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    dcf: DCFConfig = field(default_factory=DCFConfig)


# ------------------------------------------------------------------ strict building
def _convert(tp, value, path: str):
    origin = typing.get_origin(tp)
    if tp is Any:
        return value
    if origin in (typing.Union, types.UnionType):
        options = typing.get_args(tp)
        if value is None:
            if type(None) in options:
                return None
            raise ConfigError(f"{path}: null is not allowed")
        errors = []
        for t in (t for t in options if t is not type(None)):
            try:
                return _convert(t, value, path)
            except ConfigError as e:
                errors.append(str(e))
        raise ConfigError(errors[0])
    if origin is Literal:
        if value not in typing.get_args(tp):
            raise ConfigError(f"{path}: {value!r} is not one of {list(typing.get_args(tp))}")
        return value
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{path}: expected a list, got {value!r}")
        return [_convert(typing.get_args(tp)[0], v, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is dict or tp is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping, got {value!r}")
        return copy.deepcopy(value)
    if dataclasses.is_dataclass(tp):
        return build(tp, value, path)
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected true/false, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected an integer, got {value!r}")
        return value
    if tp is float:                       # YAML 1.1 reads "1e-5" as a string
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ConfigError(f"{path}: expected a number, got {value!r}")
        try:
            return float(value)
        except ValueError:
            raise ConfigError(f"{path}: expected a number, got {value!r}") from None
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{path}: unsupported type {tp}")


def build(cls, values: dict | None, path: str = ""):
    """Instantiate dataclass `cls` from a mapping, rejecting unknown and missing keys."""
    values = {} if values is None else values
    if not isinstance(values, dict):
        raise ConfigError(f"{path or cls.__name__}: expected a mapping, got {values!r}")
    hints = typing.get_type_hints(cls)
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ConfigError(f"unknown key(s) {[f'{path}.{k}'.lstrip('.') for k in unknown]}; "
                          f"allowed: {sorted(known)}")
    kwargs = {}
    for k, f in known.items():
        sub = f"{path}.{k}".lstrip(".")
        if k in values:
            kwargs[k] = _convert(hints[k], values[k], sub)
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"missing required key {sub!r}")
    return cls(**kwargs)


# ------------------------------------------------------------------ merging
def deep_merge(a: dict, b: dict, path: tuple = ()) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        p = path + (k,)
        old = out.get(k)
        if isinstance(v, dict) and isinstance(old, dict):
            swapped = p in COMPONENT_PATHS and "name" in v and v["name"] != old.get("name")
            out[k] = copy.deepcopy(v) if swapped else deep_merge(old, v, p)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_raw(files: list, overrides: list[str] | None = None) -> dict:
    raw: dict = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            content = yaml.safe_load(fh) or {}
        if not isinstance(content, dict):
            raise ConfigError(f"{f}: top level must be a mapping")
        raw = deep_merge(raw, content)
    for item in overrides or []:
        key, eq, text = item.partition("=")
        if not eq:
            raise ConfigError(f"override must look like a.b=value, got {item!r}")
        node: Any = yaml.safe_load(text)
        for part in reversed(key.split(".")):
            node = {part: node}
        raw = deep_merge(raw, node)
    return raw


def load_config(files: list, overrides: list[str] | None = None) -> Config:
    cfg = build(Config, load_raw(files, overrides))
    validate(cfg)
    return cfg


def to_dict(cfg) -> dict:
    return dataclasses.asdict(cfg)


# Fields added after runs had been recorded. At their default they change nothing and are left out of the identity, so the
# config_sha256 of an earlier run stays what its run.json says.
LATER_FIELDS = (("model", "heads", "adv_hidden"), ("objective", "inv_distance"), ("objective", "inv_weight_bonafide"),
                ("objective", "inv_weight_spoof"), ("objective", "lambda_adv"), ("objective", "grl_alpha_max"),
                ("objective", "grl_steepness"), ("train", "select_scores"),
                *(("objective", n) for n in ("lambda_skl", "lambda_feat", "pair_weight_bonafide", "pair_weight_spoof", "lambda_dir",
                                             "dir_delta", "lambda_dac", "dac_target", "dac_margin", "dac_threshold")))


def identity_dict(cfg) -> dict:
    out = to_dict(cfg)
    for *parents, name in LATER_FIELDS:
        node = out
        for p in parents:
            node = node[p]
        if node[name] is None:
            del node[name]
    return out


def digest(obj) -> str:
    """sha256 of canonical JSON."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ------------------------------------------------------------------ cross-field validation
def validate(cfg: Config) -> None:
    from .backends import BACKENDS
    from .corpora import CORPORA
    from .folds import Fold
    from .frontends import FRONTENDS
    from .objective import resolve_weights, uses_source_adversary
    from .processing import validate_operators
    from .registry import check_backbone_allowed, check_dataset_allowed, load_backbones, load_datasets

    corpus = component_config(CORPORA, cfg.data.corpus, "data.corpus")
    frontend = component_config(FRONTENDS, cfg.model.frontend, "model.frontend")
    component_config(BACKENDS, cfg.model.backend, "model.backend")

    if cfg.data.duration_s <= 0:
        raise ConfigError("data.duration_s must be positive")
    if BACKENDS[cfg.model.backend["name"]][1].requires_fixed_length and cfg.data.short_clip != "repeat":
        raise ConfigError(f"backend {cfg.model.backend['name']!r} supports only fully valid fixed-length "
                          "segments; use data.short_clip=repeat")
    d = cfg.data.dev_split
    if min(d.select, d.cal, d.probe) <= 0 or abs(d.select + d.cal + d.probe - 1) > 1e-9:
        raise ConfigError("data.dev_split fractions must be positive and sum to 1")

    fold = Fold(cfg.processing.held_out, tuple(cfg.processing.omit))
    validate_operators(cfg, fold)
    resolve_weights(cfg.objective)

    b = cfg.batch
    if b.parents < 4 or b.parents % 2:
        raise ConfigError("batch.parents must be even and >= 4 (each source x view group needs n >= 2)")
    if b.accumulate < 1:
        raise ConfigError("batch.accumulate must be >= 1")
    for name in ("lr_ssl", "lr_other"):
        if getattr(cfg.optim, name) <= 0:
            raise ConfigError(f"optim.{name} must be positive")
    if cfg.optim.grad_clip is not None and cfg.optim.grad_clip <= 0:
        raise ConfigError("optim.grad_clip must be positive or null")
    if min(cfg.model.heads.dim_a, cfg.model.heads.dim_p, cfg.model.heads.depth) < 1:
        raise ConfigError("model.heads dimensions and depth must be >= 1")
    heads = cfg.model.heads
    if uses_source_adversary(cfg.objective.preset):
        if not heads.adv_hidden or heads.adv_hidden < 1:
            raise ConfigError(f"preset {cfg.objective.preset} needs model.heads.adv_hidden >= 1")
        if not heads.proc_stop_gradient:
            raise ConfigError(f"preset {cfg.objective.preset} needs model.heads.proc_stop_gradient=true: the reversed "
                              "gradient must not reach the shared frontend and backend")
    elif heads.adv_hidden is not None:
        raise ConfigError(f"model.heads.adv_hidden is set but preset {cfg.objective.preset} has no source adversary")

    if cfg.track != SYNTHETIC:
        check_dataset_allowed(load_datasets(REGISTRY_DIR / "datasets.yaml"), corpus.name, cfg.track)
        if hasattr(frontend, "backbone"):
            if frontend.random_init is not None:
                raise ConfigError("model.frontend.random_init is a wiring test and needs track=SYNTHETIC")
            check_backbone_allowed(load_backbones(REGISTRY_DIR / "backbones.yaml"),
                                   frontend.backbone, cfg.track)


def validate_for_training(cfg: Config) -> None:
    from .folds import Fold
    t = cfg.train
    if not t.max_updates or t.max_updates < 1:
        raise ConfigError("train.max_updates must be set explicitly")
    if not t.eval_every or t.eval_every < 1:
        raise ConfigError("train.eval_every must be set explicitly")
    if t.ema is not None and not 0 < t.ema < 1:
        raise ConfigError("train.ema must lie between 0 and 1, or be null")
    if not 0 <= cfg.optim.warmup < t.max_updates:
        raise ConfigError("optim.warmup must be >= 0 and shorter than train.max_updates")
    fold = Fold(cfg.processing.held_out, tuple(cfg.processing.omit))
    bad = [c for c in t.select_on if c != "reference" and c not in fold.seen]
    if bad or "reference" not in t.select_on or len(set(t.select_on)) != len(t.select_on) or t.select_parents < 1:
        raise ConfigError(f"train.select_on={t.select_on} must hold 'reference' and distinct seen families of {fold.label}")
    if t.log_every < 1 or t.num_workers < 0 or t.eval_batch < 1:
        raise ConfigError("train.log_every and eval_batch must be >= 1, num_workers >= 0")
    validate_dcf(cfg.dcf)


def validate_dcf(d: DCFConfig) -> None:
    if None in (d.cost_reject_bonafide, d.cost_accept_spoof, d.prior_spoof) or not d.source:
        raise ConfigError("dcf.cost_reject_bonafide, cost_accept_spoof, prior_spoof and source must all "
                          "be set explicitly before a threshold can be calibrated")
    if d.cost_reject_bonafide <= 0 or d.cost_accept_spoof <= 0 or not 0 < d.prior_spoof < 1:
        raise ConfigError("dcf costs must be positive and 0 < prior_spoof < 1")


def component_config(table: dict, options: dict, path: str):
    """Build the typed config of a registered component from {name: ..., **options}."""
    name = options.get("name")
    if name not in table:
        raise ConfigError(f"{path}.name={name!r} is unknown; available: {sorted(table)}")
    return build(table[name][0], options, path)
