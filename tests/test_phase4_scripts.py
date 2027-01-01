"""Phase 4 configurations, analysis, bootstrap and report on made-up scores."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase4                                                                          # noqa: E402
import phase4_evaluate as pe                                                           # noqa: E402
from splitlib.metrics import DCF, eer, rates, select_threshold                         # noqa: E402

COST = DCF(1.0, 10.0, 0.05)


def test_only_declared_settings_differ_from_inv_cos():
    from splitlib.config import Config, build, to_dict
    old = to_dict(build(Config, phase4.load(phase4.SOURCE)))
    b = to_dict(build(Config, phase4.load(phase4.ROOT / "experiments/2026-12-28_f3_pilot_seed0/full/n5-p2-B-seed0/config.json")))
    for name, (_, changes) in phase4.VARIANTS.items():
        cfg = phase4.variant_config(name)
        assert set(phase4.difference(old, cfg)) <= {"run.name", *changes}
        assert all(k.split(".")[0] in ("run", "objective", "train") for k in phase4.difference(b, cfg))
        assert cfg["run"]["seed"] == 0 and cfg["train"]["max_updates"] == 6000 and cfg["model"]["heads"] == b["model"]["heads"]
    d3, d5 = phase4.variant_config("D3-ADAPTIVE-DAC"), phase4.variant_config("D5-SHUFFLED-DAC")
    assert set(phase4.difference(d3, d5)) == {"run.name", "objective.dac_target"}
    assert list(phase4.VARIANTS) == ["H1-PRED-KL", "H2-HAN-ADAPTED", "D1-DIRECTIONAL", "D2-FIXED-MARGIN", "D3-ADAPTIVE-DAC",
                                     "D4-COS-DAC", "D5-SHUFFLED-DAC"]
    assert all(set(v) <= set(phase4.MODELS) for v in phase4.COMPARISONS.values()) and set(phase4.COMPARISONS) == set(phase4.VARIANTS)


def test_freeze_refuses_changes(tmp_path):
    for n in ("protocol.md", "hypothesis_and_comparisons.md"):
        (tmp_path / n).write_text("x\n")
    m = phase4.freeze(tmp_path)
    assert len({e["config_sha256"] for e in m["experiments"]}) == 7 and len(phase4.load(tmp_path / "historical_control_inventory.json")) == 8
    phase4.check_frozen(tmp_path)
    with pytest.raises(SystemExit, match="frozen once"):
        phase4.freeze(tmp_path)
    (tmp_path / "configs/p4-d3-adaptive-dac.yaml").open("a").write("# changed\n")
    with pytest.raises(RuntimeError, match="p4-d3-adaptive-dac.yaml changed"):
        phase4.check_frozen(tmp_path)


@pytest.mark.skipif(not (phase4.HERE / "experiment_manifest.json").exists(), reason="not frozen yet")
def test_the_frozen_design_is_intact():
    phase4.check_frozen()


def test_stability_counts_and_ties():
    y = np.array([0, 0, 0, 1, 1, 1])
    before, after = np.array([-5.0, -3.0, 1.0, 4.0, 0.0, -2.0]), np.array([-4.0, 0.0, -1.0, 5.0, -1.0, 0.0])
    s = pe.stability(before, after, y, 0.0, norm=2.0)
    assert (s["bonafide"]["correct_correct"], s["bonafide"]["correct_incorrect"], s["bonafide"]["incorrect_correct"]) == (1, 1, 1)
    assert (s["spoof"]["correct_correct"], s["spoof"]["correct_incorrect"], s["spoof"]["incorrect_correct"]) == (1, 1, 1)     # s = tau is a spoof decision
    assert s["bonafide"]["nfr"] == 0.5 and s["bonafide"]["recovery"] == 1.0 and s["all"]["correct_to_incorrect_of_all"] == pytest.approx(2 / 6)
    assert s["bonafide"]["margin_degradation_mean"] == pytest.approx((1 + 3 - 2) / 3) and s["bonafide"]["harmful_shift_mean"] == pytest.approx(4 / 3)
    assert s["spoof"]["geometric_margin_original_mean"] == pytest.approx((4 + 0 - 2) / 3 / 2)
    assert pe.stability(before[:1], after[:1], y[:1], 0.0)["bonafide"]["recovery"] is None


def test_displacement_along_the_classifier():
    rng = np.random.default_rng(0)
    z, d, w = rng.normal(size=(40, 6)), rng.normal(size=(40, 6)), rng.normal(size=6)
    y, b = np.arange(40) % 2, 0.3
    r = pe.displacement(z, z + d, z @ w + b, (z + d) @ w + b, y, w, b)
    assert r["largest_error_of_score_identity"] < 1e-12
    u = w / np.linalg.norm(w)
    i = y == 1
    assert r["spoof"]["orthogonal"] == pytest.approx(np.linalg.norm(d[i] - np.outer(d[i] @ u, u), axis=1).mean())
    assert r["spoof"]["harmful_parallel"] == pytest.approx(np.maximum(-(d[i] @ u), 0).mean())
    assert r["bonafide"]["corr_parallel_with_margin_loss"] == pytest.approx(1.0)
    assert "note" in pe.displacement(z, z + d, z @ w * 0, z @ w * 0, y, 0 * w, 0.0)


def test_frr_at_matched_sar():
    y, s = np.array([0] * 4 + [1] * 10), np.array([-3.0, -2, -1, 2] + [-1.5] + list(range(1, 10)), dtype=float)
    r = pe.frr_at_sar(s, y)
    assert r["0.1"] == {"frr": 0.25, "sar": 0.1} and r["0.01"] == {"frr": 0.5, "sar": 0.0}


def scored(rng, y, shift, n=None):
    return np.round(rng.normal(size=len(y)) * 3 + 6 * y - 6 + shift, 1)


def test_bootstrap_endpoints_equal_the_plain_metrics():
    rng = np.random.default_rng(0)
    y, spk = rng.integers(0, 2, 500), rng.integers(0, 12, 500)
    ref, held, tau = scored(rng, y, 0), scored(rng, y, 1), -2.5
    weights = np.vstack([np.ones(12), rng.multinomial(12, np.ones(12) / 12, size=5)]).astype(float)
    got = pe.Endpoints(held, ref, y, spk, 12, tau, COST)(weights)
    for r, w in enumerate(weights):
        i = np.repeat(np.arange(500), w[spk].astype(int))
        m = rates(held[i], y[i].tolist(), tau, COST)
        st = pe.stability(ref[i], held[i], y[i], tau)
        want = {"F5 eer": eer(held[i], y[i]), "reference eer": eer(ref[i], y[i]), "F5 dcf_T1": m["dcf_at_tau"], "F5 frr_T1": m["frr"],
                "F5 sar_T1": m["sar"], "F5 transfer_gap": m["dcf_at_tau"] - select_threshold(held[i], y[i], COST)["dcf"],
                "F5 nfr_T1_bonafide": st["bonafide"]["nfr"], "F5 nfr_T1_spoof": st["spoof"]["nfr"]}
        assert set(want) == set(pe.Endpoints.NAMES)
        for k, v in want.items():
            assert got[k][r] == pytest.approx(v), k


def test_bootstrap_is_paired():
    rng = np.random.default_rng(1)
    y, spk = rng.integers(0, 2, 300), rng.integers(0, 10, 300).astype(str)
    a = {"F5": scored(rng, y, 1), "reference": scored(rng, y, 0), "tau1": -2.0}
    rows = pe.bootstrap([("x", "y")], {"x": a, "y": dict(a)}, y, spk, COST, 60)
    assert len(rows) == 8 and all(r["difference"] == r["ci95_low"] == r["ci95_high"] == 0 for r in rows)


def made_up_results(out: Path):
    """Evaluation files with the real structure for all fifteen models."""
    from splitlib.folds import FAMILIES, REFERENCE
    rng = np.random.default_rng(0)
    n = 240
    y = np.arange(n) % 2
    spk = np.array([f"s{i % 20}" for i in range(n)])
    noise = [{"colour": c, "snr_db": d} for i in range(n) for c, d in [(("white", "pink")[i // 2 % 2], (5.0, 10.0, 20.0)[i // 4 % 3])]]

    class V:
        label = {c: y for c in pe.PROBE}
        speaker = {c: spk for c in pe.PROBE}
        parent = {c: np.arange(n).astype(str) for c in pe.PROBE}
        params = {c: noise for c in pe.PROBE}
        reference_row = {c: np.arange(n) for c in pe.PROBE}

    class L:
        def __init__(self, label):
            self.label = label
    cal = {c: [L(int(v)) for v in y] for c in pe.CAL}
    arrays, w = {}, rng.normal(size=8)
    for m in phase4.MODELS:
        for policy in pe.POLICIES:
            if (m, policy) == ("C", "best"):
                continue                                           # a model whose files are missing must become N/A
            data = {}
            base = rng.normal(size=(n, 8))
            base += np.outer((6 * y - 6 + 2 * rng.normal(size=n) - base @ w) / (w @ w), w)
            for part, conds in (("cal", pe.CAL), ("probe", pe.PROBE)):
                for c in conds:
                    z = (base + (0 if c == REFERENCE else 0.5 if c != "F5" else 1.5) * rng.normal(size=base.shape)).astype(np.float32)
                    data[(part, c)] = {"z_a": z, "score": z.astype(np.float64) @ w + 0.1}
            key = f"{m}.{policy}"
            r = pe.analyse(data, cal, V, COST, (w, 0.1))
            diag = pe.p3.diagnostics(data, V, None, {}, "cpu")
            head = {"model": m, "policy": policy, "update": 6000, "seed": 0}
            pe.dump(out / "evaluation" / f"{key}.json", {**head, **r})
            pe.dump(out / "diagnostics" / f"{key}.json", {**head, "diagnostics": diag})
            arrays |= {f"{key}.{k}": x for k, x in pe.figure_arrays(data, V).items()}
    np.savez(out / "scores.npz", label=y, speaker=spk, **arrays)
    assert FAMILIES[-1] == "F5"
    # training logs: those of INV-COS, with the fields the new runs add
    source = [json.loads(x) for x in (phase4.PHASE3 / "training_logs/INV-COS/metrics.jsonl").read_text().splitlines()]
    for m in phase4.VARIANTS:
        d = out / "training_logs" / m
        d.mkdir(parents=True)
        lines = []
        for r in source[::3] + [x for x in source if x["type"] == "select"]:
            if r["type"] == "train":
                pairs = {c: {"n": 32, **({"capped": 1 - 1 / (1 + r["update"] / 300), "active": 1 / (1 + r["update"] / 300)} if m[:2] in ("D2", "D3", "D4", "D5") else {})}
                         for c in ("bonafide", "spoof")}
                r = {**r, "monitors": {"pairs": pairs}}
            lines.append(json.dumps(r))
        (d / "metrics.jsonl").write_text("\n".join(lines) + "\n")
    pe.dump(out / "efficiency.json", {m: {"trainable_parameters": 5, "clip_share_logged_updates": 0.1} for m in phase4.MODELS})


@pytest.mark.filterwarnings("ignore")
def test_statistics_and_report_from_stored_files(tmp_path):
    pytest.importorskip("matplotlib")
    design, out = tmp_path / "design", tmp_path / "out"
    phase4.write(design / "historical_control_inventory.json", phase4.inventory())
    made_up_results(out)
    pe.again(out, design, 50)
    text = (out / "tables.md").read_text()
    assert all(f"## Table {i}" in text for i in range(1, 9)) and "nan" not in text
    assert text.count("| C | N/A |") >= 1                              # the missing checkpoint is shown, not dropped
    rows = phase4.load(out / "comparison.json")
    assert [r["model"] for r in rows if r["policy"] == "last"] == list(phase4.MODELS)
    for r in rows:
        if r["update"]:
            assert r["F5_T1_dcf"] == pytest.approx(r["F5_min_dcf"] + r["F5_T1_transfer_gap"])
    assert len(list((out / "figures").glob("*.pdf"))) == 14
    boot = phase4.load(out / "bootstrap.json")
    assert {(r["model"], r["against"]) for r in boot} == {(a, b) for a, o in phase4.COMPARISONS.items() for b in o}
    first = (out / "bootstrap_results.csv").read_text()
    pe.again(out, design, 50)
    assert (out / "bootstrap_results.csv").read_text() == first         # repeatable
