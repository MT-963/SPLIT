import pytest
from synth import dev_protocol
from splitlib.protocol import read_protocol
from splitlib.splits import split_speakers, check_splits


def test_three_way_disjoint_and_deterministic(tmp_path):
    p = tmp_path / "dev.txt"; p.write_text(dev_protocol())
    rows = read_protocol(p)
    a = split_speakers(rows, seed=1); b = split_speakers(rows, seed=1)
    assert a == b
    rep = check_splits(rows, a)
    assert set(rep) == {"dev_select", "dev_cal", "dev_probe"}
    assert sum(r["n_speakers"] for r in rep.values()) == 60
    assert rep["dev_select"]["n_speakers"] == 24
    for r in rep.values():
        assert r["gender_counts_speakers"].get("F") == r["gender_counts_speakers"].get("M")


def test_overlap_detected(tmp_path):
    p = tmp_path / "dev.txt"; p.write_text(dev_protocol())
    rows = read_protocol(p)
    s = split_speakers(rows)
    s["dev_cal"].append(s["dev_select"][0])
    with pytest.raises(ValueError):
        check_splits(rows, s)
