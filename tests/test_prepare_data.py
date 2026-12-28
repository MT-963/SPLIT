"""Writing the partitions (`split`) and downloading the corpus (scripts/get_asvspoof5.py)."""
import csv
import hashlib
import importlib.util
import io
import json
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from splitlib.__main__ import main
from splitlib.corpora import write_splits
from splitlib.records import DataError, read_manifest
from splitlib.trainer import ExperimentData

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("train", "dev_select", "dev_cal", "dev_probe")


def test_written_partitions_are_the_ones_training_uses(make_cfg, tmp_path):
    cfg = make_cfg()
    report = write_splits(cfg, tmp_path / "s")
    data = ExperimentData(cfg)
    assert report["splits_sha256"] == data.splits_sha256
    files = {p: read_manifest(tmp_path / "s" / f"{p}.csv") for p in PARTS}
    assert files == {p: data.corpus.split(p) for p in PARTS}
    assert {r.key for r in data.train_records} <= {r.key for r in files["train"]}
    speakers = {p: {r.speaker for r in rs} for p, rs in files.items()}
    assert len(set.union(*speakers.values())) == sum(map(len, speakers.values())) == 20
    with open(tmp_path / "s" / "speakers.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for p in PARTS:
        n = report["partitions"][p]
        assert (n["speakers"], n["utterances"]) == (len(speakers[p]), len(files[p]))
        assert n["spoof"] == sum(r.label for r in files[p]) == sum(int(r["spoof"]) for r in rows if r["partition"] == p)
        assert n["bonafide"] + n["spoof"] == n["utterances"] and n["bonafide"] > 0
    assert json.loads((tmp_path / "s" / "report.json").read_text()) == report


def test_split_needs_protocols_only_and_never_overwrites(make_cfg, tmp_path):
    cfg = make_cfg()
    cfg.data.corpus["audio_roots"] = {"train": "not/there/T", "dev": "not/there/D"}
    first = write_splits(cfg, tmp_path / "s")
    with pytest.raises(DataError, match="written once"):
        write_splits(cfg, tmp_path / "s")
    cfg.data.dev_split.seed += 1
    assert write_splits(cfg, tmp_path / "other")["splits_sha256"] != first["splits_sha256"]


def test_split_refuses_a_speaker_in_train_and_dev(make_cfg, tmp_path):
    cfg = make_cfg()
    dev = tmp_path / "dev.tsv"
    dev.write_text(Path(cfg.data.corpus["protocols"]["dev"]).read_text().replace("D_0000 ", "T_0000 "))
    cfg.data.corpus["protocols"] = {**cfg.data.corpus["protocols"], "dev": str(dev)}
    with pytest.raises(DataError, match="speakers shared"):
        write_splits(cfg, tmp_path / "s")
    assert not (tmp_path / "s").exists()


def test_split_command(fx, tmp_path, capsys):
    import yaml

    from splitlib.fixtures import fixture_config
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(fixture_config(fx, out_dir=str(tmp_path / "runs"))))
    assert main(["split", "-c", str(tmp_path / "c.yaml"), "--out", str(tmp_path / "s")]) == 0
    assert json.loads(capsys.readouterr().out)["partitions"]["train"]["speakers"] == 8


# ---------------------------------------------------------------- download
@pytest.fixture
def server():
    """Serves `files`; honours Range unless `ranges` is False."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data, start = self.server.files[self.path.lstrip("/")], 0
            self.server.requests.append(self.headers.get("Range"))
            if self.server.ranges and self.headers.get("Range"):
                start = int(self.headers["Range"][6:-1])
            if start and start >= len(data):
                self.send_error(416)
                return
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            self.wfile.write(data[start:])

        def log_message(self, *args):
            pass
    s = HTTPServer(("127.0.0.1", 0), Handler)
    s.files, s.requests, s.ranges = {}, [], True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


@pytest.fixture
def get(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    spec = importlib.util.spec_from_file_location("get_asvspoof5", ROOT / "scripts" / "get_asvspoof5.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_table(get):
    archives = [n for *_, a in get.PARTS.values() for n in a]
    md5 = [m for *_, a in get.PARTS.values() for m in a.values()]
    assert len(archives) == len(set(archives)) == 19 and len(set(md5)) == 19
    assert all(len(m) == 32 and int(m, 16) for m in md5)


@pytest.mark.parametrize("ranges", [True, False])
@pytest.mark.parametrize("have", [0, 1000, 5000])
def test_download_resumes(get, server, tmp_path, ranges, have):
    data = bytes(i * 7 % 251 for i in range(5000))
    server.files["a.tar"], server.ranges = data, ranges
    if have:
        (tmp_path / "a.tar.part").write_bytes(data[:have])
    url = f"http://127.0.0.1:{server.server_port}/a.tar"
    get.download(url, tmp_path / "a.tar", hashlib.md5(data).hexdigest())
    assert (tmp_path / "a.tar").read_bytes() == data and not (tmp_path / "a.tar.part").exists()
    assert server.requests == [f"bytes={have}-" if have else None]
    with pytest.raises(SystemExit, match="MD5"):
        get.download(url, tmp_path / "b.tar", "0" * 32)
    assert not (tmp_path / "b.tar").exists() and not (tmp_path / "b.tar.part").exists()


def test_fetch_unpacks_counts_and_skips_finished_archives(get, server, tmp_path, monkeypatch):
    def tar(*names):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as t:
            for n in names:
                info = tarfile.TarInfo(n)
                info.size = 3
                t.addfile(info, io.BytesIO(b"abc"))
        return buffer.getvalue()
    server.files |= {"x_aa.tar": tar("x/1.flac", "x/2.flac"), "x_ab.tar": tar("x/3.flac")}
    md5 = {n: hashlib.md5(d).hexdigest() for n, d in server.files.items()}
    url = f"http://127.0.0.1:{server.server_port}/{{}}"
    monkeypatch.setitem(get.PARTS, "x", ("x", 3, 0.0, md5))
    assert get.fetch("x", tmp_path, keep=False, urls=[url]) == tmp_path / "x"
    assert sorted(p.name for p in (tmp_path / "x").iterdir()) == ["1.flac", "2.flac", "3.flac"]
    assert not list(tmp_path.glob("*.tar"))
    get.fetch("x", tmp_path, keep=False, urls=[url])
    assert len(server.requests) == 2
    cache, first, second = tmp_path / "cache", tmp_path / "1", tmp_path / "2"
    for out in (first, second):                                # the second machine downloads nothing
        out.mkdir()
        get.fetch("x", out, keep=False, urls=[url], cache=cache)
        assert len(list((out / "x").iterdir())) == 3 and len(server.requests) == 4
    (cache / "x_aa.tar").write_bytes(b"cut")                   # a damaged copy is replaced
    get.fetch("x", tmp_path / "3", keep=False, urls=[url], cache=cache)
    assert len(server.requests) == 5 and (cache / "x_aa.tar").read_bytes() == server.files["x_aa.tar"]
    (tmp_path / "x" / "2.flac").unlink()
    with pytest.raises(SystemExit, match="2 .flac files, expected 3"):
        get.fetch("x", tmp_path, keep=False, urls=[url])


def test_download_falls_back_to_the_second_source(get, server, tmp_path):
    good, bad = b"right" * 100, b"wrong" * 100
    server.files |= {"good/a.tar": good, "bad/a.tar": bad}
    base = f"http://127.0.0.1:{server.server_port}"
    md5 = hashlib.md5(good).hexdigest()
    get.download_any("a.tar", tmp_path / "a.tar", md5, [base + "/bad/{}", base + "/good/{}"], pause=0)
    assert (tmp_path / "a.tar").read_bytes() == good and len(server.requests) == 4
    with pytest.raises(SystemExit, match="MD5"):
        get.download_any("a.tar", tmp_path / "b.tar", md5, [base + "/bad/{}"], pause=0)


# ---------------------------------------------------------------- F4 enhancement
HYPERPARAMS = """
window_fn: !name:torch.hamming_window
compute_stft: !new:speechbrain.processing.features.STFT
    {sample_rate: 16000, n_fft: 512, win_length: 32, hop_length: 16, window_fn: !ref <window_fn>}
compute_istft: !new:speechbrain.processing.features.ISTFT
    {sample_rate: 16000, n_fft: 512, win_length: 32, hop_length: 16, window_fn: !ref <window_fn>}
spectral_magnitude: !name:speechbrain.processing.features.spectral_magnitude
    power: 0.5
resynth: !name:speechbrain.processing.signal_processing.resynthesize
    stft: !ref <compute_stft>
    istft: !ref <compute_istft>
enhance_model: !new:speechbrain.lobes.models.MetricGAN.EnhancementGenerator
    {input_size: 257, hidden_size: 200, num_layers: 2, dropout: 0}
modules:
    enhance_model: !ref <enhance_model>
pretrainer: !new:speechbrain.utils.parameter_transfer.Pretrainer
    loadables:
        enhance_model: !ref <enhance_model>
"""


def test_metricganplus_call_path_with_random_weights(tmp_path):
    """The published architecture without the published weights: length, determinism, provenance, errors."""
    pytest.importorskip("speechbrain")
    import numpy as np
    import torch
    from speechbrain.lobes.models.MetricGAN import EnhancementGenerator

    from splitlib.pairs import processor
    from splitlib.processing import ProcessingError
    (tmp_path / "hyperparams.yaml").write_text(HYPERPARAMS)
    torch.save(EnhancementGenerator(257, 200, 2, 0).state_dict(), tmp_path / "enhance_model.ckpt")
    run, tool, family = processor("metricganplus", str(tmp_path))
    x = np.random.default_rng(0).normal(0, 0.1, 20011).astype(np.float32)
    y = run(x, {})
    assert family == "F4" and "sha256=" in tool
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all() and not np.allclose(x, y)
    assert np.array_equal(y, run(x, {}))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["enhance_model.ckpt", "hyperparams.yaml"]
    with pytest.raises(ProcessingError, match="no parameters"):
        run(x, {"gate": 1})
