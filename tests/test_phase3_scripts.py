"""Phase 3 configurations against the archived controls, evaluator, bootstrap and tables."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase3                                                                          # noqa: E402
import phase3_evaluate as pe                                                           # noqa: E402
from splitlib.metrics import DCF, eer, rates                                           # noqa: E402

COST = DCF(1.0, 10.0, 0.05)


def test_only_declared_settings_differ_from_the_controls():
    from splitlib.config import Config, build, to_dict
    added = {"objective.inv_distance", "objective.inv_weight_bonafide", "objective.inv_weight_spoof", "objective.lambda_adv",
             "objective.grl_alpha_max", "objective.grl_steepness", "model.heads.adv_hidden"}
    for name, (control, run, changes) in phase3.VARIANTS.items():
        old = to_dict(build(Config, phase3.load(phase3.ARCHIVE / phase3.CONTROLS[control] / "config.json")))
        changed = set(phase3.difference(old, phase3.variant_config(name)))
        assert changed <= {"run.name", "train.select_scores", "objective.preset", "objective.lambda_var"} | added
        cfg = phase3.variant_config(name)
        assert cfg["run"]["seed"] == 0 and cfg["train"]["max_updates"] == 6000 and cfg["objective"]["lambda_inv"] == 0.1
        assert (cfg["objective"]["lambda_var"] is None) == (name != "SPLIT-GRL")
    real, fake = phase3.variant_config("INV-REAL"), phase3.variant_config("INV-FAKE")
    assert set(phase3.difference(real, fake)) == {"run.name", "objective.inv_weight_bonafide", "objective.inv_weight_spoof"}
    assert list(phase3.VARIANTS) == ["INV-MSE", "INV-COS", "INV-REAL", "INV-FAKE", "SPLIT-GRL"]


def test_controls_are_read_from_the_archive():
    c = {k: phase3.control_record(k) for k in phase3.CONTROLS}
    assert len({r["schedule_sha256"] for r in c.values()}) == len({r["plan_sha256"] for r in c.values()}) == 1
    assert [c[k]["selected_update"] for k in "BCE"] == [1000, 2000, 6000]
    assert [round(100 * c[k]["selected_eer_exact_scores"]["F5"], 2) for k in "BCE"] == [18.78, 16.84, 20.98]
    assert [round(100 * c[k]["last_eer"]["F5"], 2) for k in "BCE"] == [19.61, 15.95, 20.98]


@pytest.mark.skipif(not (phase3.HERE / "experiment_manifest.json").exists(), reason="not frozen yet")
def test_the_frozen_design_is_intact():
    """Configurations, protocol and archived files. splitlib was extended for phase 4, so phase 3 cannot be started from here."""
    phase3.check_frozen(source=False)
    with pytest.raises(RuntimeError, match="splitlib changed"):
        phase3.check_frozen()


def test_bootstrap_rates_equal_the_repository_metrics():
    """One draw per speaker is the plain metric; a repeated draw is the metric on repeated files."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = np.round(rng.normal(size=400) + 1.2 * y, 1)                       # many ties
    spk = rng.integers(0, 12, 400)
    curve, tau = pe.Curve(s, y, spk), 0.7
    weights = np.vstack([np.ones(12, int), rng.multinomial(12, np.ones(12) / 12, size=6)])
    got = curve(weights, tau, COST)
    for r, w in enumerate(weights):
        i = np.repeat(np.arange(400), w[spk])
        m = rates(s[i], y[i].tolist(), tau, COST)
        assert got["eer"][r] == pytest.approx(eer(s[i], y[i])) and got["frr_T1"][r] == pytest.approx(m["frr"])
        assert got["dcf_T1"][r] == pytest.approx(m["dcf_at_tau"])
    one_class = pe.Curve(s, np.where(spk == 0, y, 0), spk)(np.eye(12, dtype=int)[1:2], tau, COST)
    assert not one_class["valid"][0]


def test_decision_changes_and_shifts():
    ref, new, y = np.array([-1.0, -1, 1, 1]), np.array([1.0, -1, -1, 2]), np.array([0, 0, 1, 1])
    d = pe.decision_changes(new, ref, y, 0.0)
    assert d["bonafide"] == {"n": 2, "right_to_wrong": 1, "wrong_to_right": 0} == d["spoof"]
    assert pe.shifts(new, ref, y) == {"bonafide": {"mean": 1.0, "median": 1.0}, "spoof": {"mean": -0.5, "median": -0.5}}


def test_a_changed_design_is_refused(tmp_path):
    (tmp_path / "protocol.md").write_text("fixed")
    phase3.freeze(tmp_path)
    phase3.check_frozen(tmp_path)
    with pytest.raises(SystemExit, match="frozen once"):
        phase3.freeze(tmp_path)
    path = tmp_path / "configs" / "p3-inv-mse.yaml"
    path.write_text(path.read_text().replace("seed: 0", "seed: 1"))
    with pytest.raises(RuntimeError, match="p3-inv-mse.yaml changed"):
        phase3.check_frozen(tmp_path)


def test_tables_mark_what_is_missing(tmp_path):
    from phase3_tables import write_tables
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"results": {}, "bootstrap": [], "efficiency": {}}))
    write_tables(results, tmp_path)
    assert "| INV-COS | N/A | N/A | N/A |" in (tmp_path / "tables.md").read_text()
    assert (tmp_path / "comparison.csv").read_text().count("N/A") > 100
