"""Strict configuration, registries, research guards."""
import copy

import pytest
import yaml
from conftest import ROOT

from splitlib.config import Config, ConfigError, build, load_config, load_raw, validate, validate_for_training
from splitlib.lock import LockedSubsetError, open_locked_subset, write_freeze
from splitlib.registry import (ComplianceError, RegistryError, check_backbone_allowed, check_one_home, fold_operators,
                               load_backbones, load_operators, shortlist)

REG, CFG = ROOT / "registries", ROOT / "configs"
PILOT = [CFG / "pilot_f3.yaml", CFG / "local.example.yaml"]


def test_pilot_configuration_matches_the_specification():
    c = load_config(PILOT)
    validate_for_training(c)
    assert (c.batch.parents, c.model.heads.dim_a, c.model.heads.dim_p, c.data.duration_s) == (64, 128, 32, 4.0)
    assert (c.optim.lr_ssl, c.optim.lr_other, c.optim.weight_decay) == (1e-5, 1e-4, 1e-4)
    assert c.model.frontend["mode"] == "full" and c.model.backend["name"] == "aasist"
    assert (c.dcf.cost_reject_bonafide, c.dcf.cost_accept_spoof, c.dcf.prior_spoof) == (1, 10, 0.05)


@pytest.mark.parametrize("extra", sorted(p.name for p in (CFG / "swaps").glob("*.yaml")))
def test_every_swap_file_resolves(extra):
    load_config([*PILOT, CFG / "swaps" / extra])


def test_swapping_a_component_drops_stale_options():
    raw = load_raw(PILOT, ["model.frontend.name=logmel", "model.backend.name=meanstd"])
    assert raw["model"]["frontend"] == {"name": "logmel"} and raw["model"]["backend"] == {"name": "meanstd"}
    raw = load_raw(PILOT, ["model.frontend.layer=5"])
    assert raw["model"]["frontend"]["backbone"] == "w2v2_base_ls960_hf"


@pytest.mark.parametrize("override,match", [
    ("train.max_step=3", "unknown key"), ("model.frontend.hop=3", "unknown key"), ("nonsense=1", "unknown key"),
    ("model.backend.name=transformer", "unknown"), ("batch.parents=63", "even"), ("batch.parents=2", ">= 4"),
    ("train.amp=int8", "not one of"), ("run.seed=1.5", "integer"), ("objective.preset=B2", "not one of"),
    ("data.short_clip=zero_pad", "fixed-length"), ("processing.omit=[F3]", "seen families"),
    ("model.frontend.random_init={}", "SYNTHETIC"), ("optim.lr_ssl=0", "positive")])
def test_invalid_configuration_is_rejected(override, match):
    with pytest.raises(ValueError, match=match):
        load_config(PILOT, [override])


def test_dcf_and_step_budget_have_no_defaults():
    for key in ("dcf.prior_spoof", "dcf.source", "train.max_updates"):
        with pytest.raises(ConfigError):
            validate_for_training(load_config(PILOT, [f"{key}=null"]))


def test_operator_guards():
    def with_op(**op):
        raw = load_raw(PILOT)
        raw["processing"]["operators"] = [o for o in raw["processing"]["operators"] if o["id"] != op["id"]] + [op]
        validate(build(Config, raw))
    for op, match in (({"id": "mp3_lame", "family": "F2", "params": {"bitrate_kbps": [32]}}, "belongs to F1"),
                      ({"id": "mp3_lame", "family": "F1", "params": {"bitrate_kbps": [24]}}, "outside the registered"),
                      ({"id": "mp3_lame", "family": "F1", "params": {}}, "non-empty list"),
                      ({"id": "amr", "family": "F2", "source": "precomputed", "pairs": "x"}, "held_out_L2"),
                      ({"id": "fixture_codec", "family": "F3", "source": "precomputed", "pairs": "x"}, "not in registries"),
                      ({"id": "vocoder", "family": "F3"}, "no online implementation")):
        with pytest.raises(ConfigError, match=match):
            with_op(**op)


def test_compliance_gate():
    with pytest.raises(ComplianceError):
        load_config(PILOT, ["model.frontend.backbone=wavlm_base_plus"])
    with pytest.raises(ComplianceError):
        load_config([*PILOT, CFG / "swaps/corpus_asvspoof2019_la.yaml"], ["track=C1-C"])
    bb = load_backbones(REG / "backbones.yaml")
    assert set(shortlist(bb)) == {"wavlm_base", "hubert_base_ls960", "w2v2_base_ls960_fairseq",
                                  "w2v2_large_ls960_fairseq", "data2vec_base_ls_fairseq"}
    for k in [*shortlist(bb), "w2v2_base_ls960_hf"]:
        check_backbone_allowed(bb, k, "O-C")
    for k, b in bb.items():
        if b["verdict"] != "compliant":
            with pytest.raises(ComplianceError):
                check_backbone_allowed(bb, k, "C1-C")


def test_registry_one_home_and_fold_leaks():
    reg = load_operators(REG / "operators.yaml")
    for f in reg["folds"]:
        ops = fold_operators(reg, f)
        assert not set(ops["train"]) & set(ops["L3"])
    bad = copy.deepcopy(yaml.safe_load((REG / "operators.yaml").read_text(encoding="utf-8")))
    bad["implementations"].append({"id": "opus_libopus", "family": "F2"})
    with pytest.raises(RegistryError):
        check_one_home(bad)


def test_locked_subset(tmp_path):
    (tmp_path / "locked").mkdir()
    (tmp_path / "locked" / "E_paired_roots.txt").write_text("E_1\n")
    with pytest.raises(LockedSubsetError):
        open_locked_subset(tmp_path)
    write_freeze(tmp_path, "d", {})
    assert open_locked_subset(tmp_path) == ["E_1"]
    with pytest.raises(FileExistsError):
        write_freeze(tmp_path, "d", {})
