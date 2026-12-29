"""Persistence of scripts/pod.py: packed folders and two-slot run copies on a volume without atomic rename."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pod():
    spec = importlib.util.spec_from_file_location("pod", ROOT / "scripts" / "pod.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pack_round_trip_and_damage(pod, tmp_path):
    source = tmp_path / "part0"
    (source / "audio").mkdir(parents=True)
    (source / "m.csv").write_text("x")
    (source / "audio" / "1.flac").write_bytes(bytes(5000))
    archive = tmp_path / "p.tar"
    assert not pod.packed(archive)
    pod.pack(source, archive)
    assert pod.packed(archive)
    pod.unpack(archive, tmp_path / "back")
    assert (tmp_path / "back" / "audio" / "1.flac").read_bytes() == bytes(5000)
    archive.write_bytes(archive.read_bytes()[:-1])
    assert not pod.packed(archive)


def test_interrupted_copy_keeps_the_previous_checkpoint(pod, tmp_path):
    run, store = tmp_path / "work" / "r", tmp_path / "store"
    saved = store / "runs" / "r"
    (run / "eval").mkdir(parents=True)
    for number in (1, 2, 3):
        (run / "last.pt").write_text(str(number) * number)
        (run / "eval" / "x.json").write_text("{}")
        pod.save_run(run, saved)
        slot, marker = pod.newest_slot(saved)
        assert marker["number"] == number and slot.name == "aba"[number - 1]
    (saved / "a" / "last.pt").write_text("3")                      # cut off while copying
    assert pod.newest_slot(saved)[1]["number"] == 2
    (saved / "a" / "COMPLETE.json").write_text('{"num')            # marker cut off
    runs = tmp_path / "new"
    runs.mkdir()
    pod.restore_runs(store, runs)
    assert (runs / "r" / "last.pt").read_text() == "22" and (runs / "r" / "eval" / "x.json").exists()
    (runs / "r" / "last.pt").write_text("local")                   # a local run is never overwritten
    pod.restore_runs(store, runs)
    assert (runs / "r" / "last.pt").read_text() == "local"


def test_speed_skips_checkpoint_evaluation(pod, tmp_path):
    def row(kind, update, seconds=None):
        return json.dumps({"type": kind, "update": update, **({"seconds": seconds} if seconds else {})})
    (tmp_path / "metrics.jsonl").write_text("\n".join(
        [row("train", 480, 960), row("train", 500, 1000), row("select", 500), row("train", 520, 1900)]) + "\n")
    assert pod.speed(tmp_path) == 2


def test_an_unknown_pod_id_is_reported(pod, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    monkeypatch.setattr(pod.time, "sleep", lambda s: pytest.fail("must not wait"))
    pod.stop_pod(tmp_path, 5)
    assert "stop the pod on its page" in capsys.readouterr().out


def test_runs_of_another_name_are_kept_apart(pod, tmp_path):
    from argparse import Namespace
    for folder in ("f3-pilot-E-LOFO-F3-s0-x", "f3-tap3-E-LOFO-F3-s0-y"):
        (tmp_path / "work" / "runs" / folder).mkdir(parents=True)
        (tmp_path / "work" / "runs" / folder / "run.json").write_text('{"preset": "E", "seed": 0}')
        (tmp_path / "work" / "runs" / folder / "last.pt").touch()
    for name, folder in (("f3-pilot", "f3-pilot-E-LOFO-F3-s0-x"), ("f3-tap3", "f3-tap3-E-LOFO-F3-s0-y")):
        p = pod.Pipeline(Namespace(store=tmp_path / "store", local=tmp_path / "work", name=name, set=["objective.gamma=0.1"],
                                   splits_report=ROOT / "data_splits/report.json"))
        assert p.find_run("E", 0).name == folder and p.find_run("B", 0) is None
        assert p.configs[-1] == f"run.name={name}" and "objective.gamma=0.1" in p.configs
    assert p.summary.name == "summary-f3-tap3.csv"
