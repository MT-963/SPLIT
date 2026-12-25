import pytest
from synth import eval_protocol
from splitlib.protocol import read_protocol, extract_paired, ProtocolError, detect_c00_token


@pytest.mark.parametrize("tok,rule", [("C00", "C00"), ("-", "dash")])
def test_extract_paired_fraction(tmp_path, tok, rule):
    p = tmp_path / "eval.txt"; p.write_text(eval_protocol(200, 0.2, tok))
    res = extract_paired(read_protocol(p))
    assert res["summary"]["c00_rule"] == rule
    assert res["summary"]["n_paired_roots"] == 40
    assert res["summary"]["n_single_roots"] == 160
    assert not res["excluded"]
    for r in res["paired"]:
        assert len(res["groups"][r]) == 12


def test_inconsistent_group_excluded(tmp_path):
    txt = eval_protocol(50, 0.2).splitlines()
    parts = txt[3].split(); parts[8] = "bonafide" if parts[8] == "spoof" else "spoof"
    txt[3] = " ".join(parts)
    p = tmp_path / "eval.txt"; p.write_text("\n".join(txt) + "\n")
    res = extract_paired(read_protocol(p))
    assert len(res["excluded"]) == 1 and "inconsistent" in next(iter(res["excluded"].values()))


def test_partial_group_excluded(tmp_path):
    txt = eval_protocol(50, 0.2).splitlines()
    del txt[5]
    p = tmp_path / "eval.txt"; p.write_text("\n".join(txt) + "\n")
    res = extract_paired(read_protocol(p))
    assert any("partial" in v for v in res["excluded"].values())


def test_ambiguous_c00_raises(tmp_path):
    txt = eval_protocol(50, 0.2, "C00").splitlines()
    parts = txt[-1].split(); parts[3] = "-"; parts[5] = "-"
    txt[-1] = " ".join(parts)
    p = tmp_path / "eval.txt"; p.write_text("\n".join(txt) + "\n")
    with pytest.raises(ProtocolError):
        detect_c00_token(read_protocol(p))


def test_bad_columns(tmp_path):
    p = tmp_path / "x.txt"; p.write_text("a b c\n")
    with pytest.raises(ProtocolError):
        read_protocol(p)
