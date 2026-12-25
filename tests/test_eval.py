"""Metrics, thresholds, statistics and diagnostics with known answers."""
import numpy as np
import pytest

from splitlib.diagnostics import diagnose, geometry, probe, spectrum, spread
from splitlib.matrix import generate
from splitlib.metrics import DCF, MetricError, condition_report, eer, error_curve, rates, select_threshold
from splitlib.stats import compare_runs, holm, paired_difference

COST = DCF(1.0, 10.0, 0.05)


def test_perfect_and_inverted_scores():
    y = [0, 0, 1, 1]
    assert eer([-2, -1, 1, 2], y) == 0.0
    assert eer([2, 1, -1, -2], y) == 1.0                     # polarity: spoof must score higher
    r = select_threshold([-2, -1, 1, 2], y, COST)
    assert (r["tau"], r["dcf"], r["frr"], r["sar"]) == (1.0, 0.0, 0.0, 0.0)


def test_ties_move_together_and_threshold_is_inclusive():
    thr, frr, sar = error_curve([0, 1, 1, 2], [0, 0, 1, 1])
    assert thr[:3].tolist() == [0, 1, 2] and thr[3] > 2
    assert frr.tolist() == [1, 0.5, 0, 0] and sar.tolist() == [0, 0, 0.5, 1]
    m = rates([0, 1, 1, 2], [0, 0, 1, 1], 1.0, COST)
    assert (m["bonafide_rejected"], m["spoof_accepted"]) == (1, 0)          # s == tau counts as spoof


def test_tie_rule_prefers_fewest_bonafide_rejections():
    # tau=0 -> FRR 1, SAR 0; tau=max+ -> FRR 0, SAR 1; equal cost when both weights are equal
    r = select_threshold([1, 1], [0, 1], DCF(1, 1, 0.5))
    assert r["tau"] > 1 and (r["frr"], r["sar"]) == (0, 1)


def test_dcf_normalisation_hand_value():
    # 0.95*FRR + 0.5*SAR, divided by min(0.95, 0.5)
    assert float(COST(0.1, 0.2)) == pytest.approx((0.095 + 0.1) / 0.5)


def test_eer_and_min_dcf_against_sorted_sweep():
    """Independent sort-and-cumulate implementation of the ASVspoof convention (higher = bona fide)."""
    rng = np.random.default_rng(0)
    for _ in range(5):
        y = rng.permutation(np.repeat([0, 1], [70, 130]))
        s = rng.normal(size=200) + y
        order = np.argsort(-s)
        lab = 1 - y[order]                                       # 1 = bona fide, ascending bona-fide-ness
        frr = np.append(0, np.cumsum(lab) / 70)
        far = np.append(1, (130 - np.cumsum(1 - lab)) / 130)
        i = np.argmin(np.abs(frr - far))
        assert eer(s, y) == pytest.approx((frr[i] + far[i]) / 2)
        assert select_threshold(s, y, COST)["dcf"] == pytest.approx(((0.95 * frr + 0.5 * far) / 0.5).min())


def test_single_class_and_unlabeled():
    m = rates([0.0, 2.0, 5.0], [0, 0, None], 1.0, COST)
    assert m["frr"] == 0.5 and m["eer"] is None and m["sar"] is None and m["n_unlabeled"] == 1 and m["missing_reason"]
    with pytest.raises(MetricError):
        eer([1.0, 2.0], [1, 1])
    with pytest.raises(MetricError):
        eer([1.0, float("nan")], [0, 1])


def rows(cond, scores, labels, provenance="recorded"):
    return [{"score": s, "label": l, "condition": cond, "parent_key": f"p{i}", "provenance": provenance}
            for i, (s, l) in enumerate(zip(scores, labels))]


def test_condition_report_uses_one_threshold_and_matched_parents():
    data = rows("reference", [0, 0, 0, 2, 3], [0, 0, 0, 0, 1]) + rows("F3", [0, 2, 2, 2], [0, 0, 0, 0])
    r = condition_report(data, 1.0, COST)
    assert r["conditions"]["reference"]["frr"] == 0.25
    f3 = r["conditions"]["F3"]
    assert f3["frr"] == 0.75 and f3["frr_change_pp"] == 50.0 and f3["n_matched_bonafide_parents"] == 4
    assert f3["eer"] is None and "cosg" not in r


def test_cosg_eer_needs_explicit_population():
    data = rows("reference", [0, 2], [0, 0]) + rows("cosg_set", [0.5, 3], [1, 1], "cosg")
    r = condition_report(data, 1.0, COST)["cosg"]
    assert r["acceptance_rate"] == 0.5 and r["eer"] is None and r["missing_reason"]
    r = condition_report(data, 1.0, COST, "reference")["cosg"]
    assert r["eer"] == pytest.approx(0.5) and r["n_comparison"] == 2
    with pytest.raises(MetricError):
        condition_report(data, 1.0, COST, "F1")


# ---------------------------------------------------------------- statistics
def test_paired_interval_and_holm():
    r = paired_difference([1, 2, 3, 4, 5], [0, 1, 1, 3, 4])
    d = np.array([-1, -1, -2, -1, -1])
    half = 2.7764451 * d.std(ddof=1) / np.sqrt(5)
    assert r["mean_difference"] == -1.2 and r["ci95"] == pytest.approx([-1.2 - half, -1.2 + half])
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def report(preset, seed, frr, fold="LOFO-F3", plan="x"):
    return {"preset": preset, "seed": seed, "fold": fold, "held_out": "F3", "plan_sha256": plan, "splits_sha256": "s",
            "batch_parents": 64, "max_updates": 1, "synthetic": True, "conditions": {"F3": {"frr": frr, "sar": 0.1}}}


def test_compare_requires_matched_runs():
    ok = [report("B", s, 0.2 + 0.01 * s) for s in range(5)] + [report("E", s, 0.1 + 0.02 * s) for s in range(5)]
    out = compare_runs(ok)
    assert out["folds"]["LOFO-F3"]["frr_held_out"]["mean_difference"] == pytest.approx(-0.08) and out["synthetic"]
    for bad in (ok[:-1], ok[:-1] + [report("E", 4, 0.1, plan="y")], ok + [ok[0]]):
        with pytest.raises(ValueError):
            compare_runs(bad)


def test_matrix_is_a_dry_run():
    m = generate(["a.yaml"], [0, 1, 2, 3, 4])
    assert m["dry_run"] and m["n_runs"] == 125 == len({r["command"] for r in m["runs"]})
    with pytest.raises(ValueError):
        generate(["a.yaml"], [0, 1])


# ---------------------------------------------------------------- diagnostics
def test_geometry_hand_values_and_collapse():
    z = np.array([[0, 0], [3, 4], [0, 1], [3, 5]], float)
    g = geometry(z, ["a", "b", "a", "b"], [0] * 4, ["reference"] * 2 + ["F1"] * 2)["bonafide"]
    assert g["S"] == 5 and g["conditions"]["F1"]["A"] == 1 and g["conditions"]["F1"]["R"] == 0.2
    assert spread(z, ["a", "b", "a", "b"]) == pytest.approx(np.mean([5, np.sqrt(34), np.sqrt(18), 5]))
    g = geometry(np.ones((4, 2)), ["a", "b", "a", "b"], [0] * 4, ["reference"] * 2 + ["F1"] * 2)["bonafide"]
    assert g["S"] == 0 and g["conditions"]["F1"]["R"] is None and "collapse" in g["conditions"]["F1"]["note"]
    assert g["effective_rank"] is None


def test_spectrum():
    rng = np.random.default_rng(0)
    iso, line = rng.normal(size=(20000, 4)), rng.normal(size=(100, 1)) * np.ones((1, 4))
    assert spectrum(iso)["effective_rank"] == pytest.approx(4, abs=0.01)
    assert spectrum(line)["effective_rank"] == pytest.approx(1, abs=1e-6) and spectrum(line)["pc1_share"] == pytest.approx(1)


def test_probes_detect_leakage_only_when_present():
    rng = np.random.default_rng(0)
    y, groups = np.tile([0, 1], 300), np.repeat(np.arange(300), 2).astype(str)
    leak = probe(rng.normal(size=(600, 5)) + 3 * y[:, None], y, groups, "linear")
    none = probe(rng.normal(size=(600, 5)), y, groups, "linear")
    assert leak["balanced_accuracy"] > 0.95 and abs(none["balanced_accuracy"] - 0.5) < 0.12
    assert leak["fit_test_groups_disjoint"]
    xor = rng.normal(size=(600, 2))
    t = ((xor[:, 0] > 0) ^ (xor[:, 1] > 0)).astype(int)
    assert probe(xor, t, np.arange(600).astype(str), "mlp")["balanced_accuracy"] > \
        probe(xor, t, np.arange(600).astype(str), "linear")["balanced_accuracy"] + 0.2


def test_held_out_family_never_enters_probe_fit():
    rng = np.random.default_rng(1)
    n = 200
    data = {"z_a": rng.normal(size=(3 * n, 4)), "z_p": rng.normal(size=(3 * n, 4)), "label": np.tile([0, 1], 3 * n // 2),
            "condition": np.repeat(["reference", "F1", "F3"], n), "parent_key": np.tile(np.arange(n).astype(str), 3),
            "speaker": np.tile(np.arange(n) // 4, 3).astype(str)}
    out = diagnose(data, "F3")
    assert out["processing_from_z_a"]["linear"]["classes"] == ["F1", "reference"] and out["probe_grouping"] == "speaker"
    assert "F3" in out["geometry_z_a"]["bonafide"]["conditions"]
