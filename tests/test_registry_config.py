import copy
import pytest
import yaml
from conftest import ROOT
from splitlib.registry import (load_backbones, load_operators, check_backbone_allowed,
                               ComplianceError, RegistryError, check_one_home, fold_operators, shortlist)
from splitlib.config import load_config, validate_config, ConfigError
from splitlib.lock import open_locked_subset, LockedSubsetError

REG = ROOT / "registries"
CFG = ROOT / "configs"


def test_shortlist_is_compliant():
    bb = load_backbones(REG / "backbones.yaml")
    assert set(shortlist(bb)) == {"wavlm_base", "hubert_base_ls960", "w2v2_base_ls960_fairseq",
                                  "w2v2_large_ls960_fairseq", "data2vec_base_ls_fairseq"}
    for k in shortlist(bb):
        check_backbone_allowed(bb, k, "O-C")


@pytest.mark.parametrize("bid", ["wavlm_base_plus", "hubert_large_ll60k", "w2v2_large_lv60_fairseq",
                                 "data2vec_large_vox_fairseq", "data2vec2_large_vox_fairseq",
                                 "xlsr_300m", "wavlm_large"])
def test_libri_light_mls_blocked_in_compliant_tracks(bid):
    bb = load_backbones(REG / "backbones.yaml")
    with pytest.raises(ComplianceError):
        check_backbone_allowed(bb, bid, "C1-C")
    check_backbone_allowed(bb, bid, "X")


def test_one_home_violation_detected():
    reg = yaml.safe_load(open(REG / "operators.yaml"))
    bad = copy.deepcopy(reg)
    bad["implementations"].append({"id": "opus_libopus", "family": "F2"})
    with pytest.raises(RegistryError):
        check_one_home(bad)


def test_folds_have_no_train_L3_leak():
    reg = load_operators(REG / "operators.yaml")
    for f in reg["folds"]:
        ops = fold_operators(reg, f)
        assert not set(ops["train"]) & set(ops["L3"])
    pilot = fold_operators(reg, "F3_reduced_pilot")
    assert not any(i in pilot["train"] for i in ["encodec_24k", "dac_16k", "mimi", "snac", "speechtokenizer"])


def _stack(*extra, sets=()):
    return load_config([CFG / "base.yaml", *extra], list(sets))


def test_config_valid_multi_gpu():
    cfg = _stack(CFG / "hardware/multi_gpu_ddp.yaml", CFG / "experiment/s2_pilot_f3_reduced.yaml")
    d = validate_config(cfg, REG)
    assert d == {"world_size": 4, "per_group_n_global": 64, "per_group_n_local": 16}


def test_config_rejects_indivisible_global_group():
    cfg = _stack(CFG / "hardware/multi_gpu_ddp.yaml", sets=["batch.per_group_n=30"])
    with pytest.raises(ConfigError):
        validate_config(cfg, REG)


def test_config_rejects_noncompliant_backbone_in_C1C():
    cfg = _stack(sets=["model.backbone=wavlm_base_plus"])
    with pytest.raises(ComplianceError):
        validate_config(cfg, REG)
    cfg = _stack(sets=["model.backbone=wavlm_base_plus", "data.track=X"])
    validate_config(cfg, REG)


def test_config_rejects_cov_in_main_objective_and_batchnorm():
    with pytest.raises(ConfigError):
        validate_config(_stack(sets=["loss.lambda_cov=0.5"]), REG)
    with pytest.raises(ConfigError):
        validate_config(_stack(sets=["model.backend_norm=batchnorm"]), REG)


def test_grad_accum_warns():
    with pytest.warns(UserWarning):
        validate_config(_stack(sets=["batch.grad_accum=4"]), REG)


def test_e_paired_locked(tmp_path):
    (tmp_path / "locked").mkdir()
    (tmp_path / "locked" / "E_paired_roots.txt").write_text("E_1\n")
    with pytest.raises(LockedSubsetError):
        open_locked_subset(tmp_path)
    cfg = _stack(sets=[f"data.splits_dir={tmp_path}", "data.allow_locked_eval=true"])
    with pytest.raises(ConfigError):
        validate_config(cfg, REG)
