"""Adapters, audits, folds, operators, schedule and view building."""
import csv
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from splitlib import config
from splitlib.audio import (AudioError, estimate_delay, pad_segment, read_audio, resample_to, segment_bounds,
                            shift_and_fit)
from splitlib.corpora import load_corpus, partition_dev
from splitlib.folds import FAMILIES, Fold, FoldError
from splitlib.pairs import NeuralCodec, make_pairs, merge_pairs, register_pairs
from splitlib.processing import ONLINE, PairIndex, ProcessingError, apply_online, mulaw_decode, mulaw_encode
from splitlib.records import DataError, audit, fingerprint, read_manifest, write_manifest
from splitlib.trainer import ExperimentData, RunError
from splitlib.views import train_loader


# ---------------------------------------------------------------- adapters and audit
@pytest.mark.parametrize("corpus", ["asvspoof5", "asvspoof2019_la", "manifest"])
def test_three_adapters_agree(make_cfg, corpus):
    c = load_corpus(make_cfg(corpus=corpus), ("train", "dev"))
    assert {s: (len(c.split(s)), sum(r.label for r in c.split(s))) for s in ("train", "dev")} == \
        {"train": (48, 24), "dev": (72, 36)}
    assert audit(c.records, c.roots)["ok"]
    assert all(c.audio_path(r).is_file() for r in c.records)


def test_asvspoof5_eval_conditions_and_unlabeled(make_cfg, tmp_path):
    cfg = make_cfg()
    c = load_corpus(cfg, ("eval",))
    coded = [r for r in c.records if r.view == "processed"]
    assert len(coded) == 8 and {(r.family, r.transform) for r in coded} == {("F3", "C04")}
    assert {r.provenance for r in coded if r.label == 0} == {"cors"}
    assert {r.provenance for r in coded if r.label == 1} == {"synthetic"}      # processed spoof is not CoSG
    keys = {r.key for r in c.records}
    assert all(r.parent_key in keys for r in coded)
    path = tmp_path / "eval.txt"
    path.write_text(Path(cfg.data.corpus["protocols"]["eval"]).read_text().replace(" spoof -", " - -"))
    cfg.data.corpus["protocols"] = {**cfg.data.corpus["protocols"], "eval": str(path)}
    assert {r.label for r in load_corpus(cfg, ("eval",)).records} == {0, None}


def _la(cfg, tmp_path, text):
    p = tmp_path / "la.txt"
    p.write_text(text)
    cfg.data.corpus["protocols"] = {"train": str(p)}
    return load_corpus(cfg, ("train",))


@pytest.mark.parametrize("line,match", [
    ("LA_0015 LA_E_1103494 A07 target", "ASV trial list"), ("LA_1 LA_T_1 - A01 bonafide", "contradicts"),
    ("LA_1 LA_T_1 - A01 fake", "unexpected KEY"), ("LA_1 LA_T_1 - - -", "unexpected KEY"), ("a b c", "5 CM columns")])
def test_la_schema_errors(make_cfg, tmp_path, line, match):
    with pytest.raises(DataError, match=match):
        _la(make_cfg(corpus="asvspoof2019_la"), tmp_path, line + "\n")


def test_manifest_roundtrip_and_errors(make_cfg, tmp_path):
    records = load_corpus(make_cfg(corpus="manifest"), None).records
    for name in ("m.csv", "m.jsonl"):
        write_manifest(records, tmp_path / name)
        assert read_manifest(tmp_path / name) == records
    for bad, match in (("x,y\n1,2\n", "unknown column"),
                       ("dataset,split,utt,path,label\nd,train,u,/abs.wav,spoof\n", "relative"),
                       ("dataset,split,utt,path,label\nd,train,u,a.wav,fake\n", "not 'bonafide'")):
        (tmp_path / "bad.csv").write_text(bad)
        with pytest.raises(DataError, match=match):
            read_manifest(tmp_path / "bad.csv")


def test_audit_finds_leakage(make_cfg):
    c = load_corpus(make_cfg(corpus="manifest"), ("train", "dev"))
    t, d = c.split("train")[0], c.split("dev")[0]

    def errors(*extra):
        return " ".join(audit([*c.records, *extra], c.roots)["errors"])
    assert "duplicate" in errors(t)
    assert "speakers shared" in errors(replace(d, utt="new", path="x", speaker=t.speaker))
    assert "missing audio" in errors(replace(t, utt="new", path="nope.flac"))
    assert "shared between splits" in errors(replace(d, utt="new", path="x", parent=t.utt))
    assert "different source labels" in errors(replace(t, utt="new", path="x", parent=t.utt, label=1 - t.label))
    assert "unlabeled" in errors(replace(t, utt="new", path="x", label=None))
    assert any("speaker" in s for s in audit([replace(t, speaker="")])["not_performed"])


def test_dev_partitions_are_speaker_disjoint(make_cfg):
    cfg = make_cfg()
    c, info = partition_dev(load_corpus(cfg, ("train", "dev")), cfg.data.dev_split)
    speakers = {p: {r.speaker for r in c.split(p)} for p in ("dev_select", "dev_cal", "dev_probe")}
    assert [len(s) for s in speakers.values()] == [4, 4, 4] and len(set.union(*speakers.values())) == 12
    assert info["seed"] == 20261217
    again, _ = partition_dev(load_corpus(cfg, ("train", "dev")), cfg.data.dev_split)
    assert fingerprint(c.records) == fingerprint(again.records)


def test_dev_partitions_equal_the_s0_script(make_cfg):
    from splitlib.protocol import read_protocol
    from splitlib.splits import split_speakers
    cfg = make_cfg()
    s0 = split_speakers(read_protocol(cfg.data.corpus["protocols"]["dev"]))
    c, _ = partition_dev(load_corpus(cfg, ("train", "dev")), cfg.data.dev_split)
    assert {p: sorted({r.speaker for r in c.split(p)}) for p in s0} == s0


# ---------------------------------------------------------------- folds
@pytest.mark.parametrize("held", FAMILIES)
def test_five_folds(make_cfg, held):
    fold = Fold(held)
    assert list(fold.class_map.values()) == [0, 1, 2, 3, 4] and held not in fold.class_map
    with pytest.raises(FoldError, match="unknown"):
        fold.class_index(held)
    data = ExperimentData(make_cfg(held_out=held))
    families = {s.family for i in range(12) for s in data.schedule.batch(i)}
    assert families == set(FAMILIES) - {held}
    assert held not in data.operators.by_family


def test_held_out_pairs_are_never_opened_in_training(make_cfg):
    cfg = make_cfg()                                             # F3 held out; its manifest does not exist
    next(o for o in cfg.processing.operators if o.family == "F3").pairs = "/does/not/exist.csv"
    ExperimentData(cfg)
    next(o for o in cfg.processing.operators if o.family == "F4").pairs = "/does/not/exist.csv"
    with pytest.raises(ProcessingError, match="not found"):
        ExperimentData(cfg)


def test_missing_family_needs_explicit_reduction(make_cfg):
    cfg = make_cfg()
    cfg.processing.operators = [o for o in cfg.processing.operators if o.family != "F4"]
    with pytest.raises(ProcessingError, match="F4"):
        ExperimentData(cfg)
    cfg.processing.omit = ["F4"]
    data = ExperimentData(cfg)
    assert "REDUCED" in data.fold.label and len(data.fold.class_map) == 4


# ---------------------------------------------------------------- schedule
def test_schedule_is_deterministic_balanced_and_shared_by_presets(make_cfg):
    e, b, a = (ExperimentData(make_cfg(preset=p)) for p in "EBA")
    assert e.schedule_sha256 == b.schedule_sha256 == a.schedule_sha256
    specs = [e.schedule.batch(i) for i in range(12)]
    assert specs == [b.schedule.batch(i) for i in reversed(range(12))][::-1]       # order of access is irrelevant
    labels = {r.key: r.label for r in e.train_records}
    for s in specs:
        assert len({x.key for x in s}) == 8
        by = [sorted(x.family for x in s if labels[x.key] == c) for c in (0, 1)]
        assert by[0] == by[1] == ["F1", "F2", "F4", "F5"]
    one_pass = [x.key for s in specs[:6] for x in s]
    assert len(set(one_pass)) == 48 and specs[0] != specs[6]
    cfg = make_cfg()
    cfg.run.seed = 1
    assert ExperimentData(cfg).schedule_sha256 != e.schedule_sha256


def test_schedule_ignores_python_hash_seed(make_cfg, tmp_path):
    import dataclasses
    raw = tmp_path / "cfg.json"
    raw.write_text(json.dumps(dataclasses.asdict(make_cfg())))
    code = ("import json,sys; from splitlib.smoke import make_config; from splitlib.trainer import ExperimentData;"
            "print(ExperimentData(make_config(json.load(open(sys.argv[1])))).schedule_sha256)")
    out = {subprocess.run([sys.executable, "-c", code, str(raw)], capture_output=True, text=True, check=True,
                          cwd=Path(__file__).parents[1], env={**__import__("os").environ, "PYTHONHASHSEED": s}).stdout
           for s in ("1", "2")}
    assert len(out) == 1


def test_batches_identical_for_any_worker_count(make_cfg):
    d = ExperimentData(make_cfg())
    runs = [list(train_loader(d.builder, d.schedule, d.fold, True, 0, 3, w)) for w in (0, 2)]
    for x, y in zip(*runs):
        assert torch.equal(x.wave, y.wave) and x.keys == y.keys and torch.equal(x.family_index, y.family_index)
    b = runs[0][0]
    assert b.wave.shape == (16, 16000) and b.view.tolist() == [0] * 8 + [1] * 8
    assert torch.equal(b.parent_id[:8], b.parent_id[8:]) and torch.equal(b.label[:8], b.label[8:])
    assert (b.family_index[:8] == 0).all() and (b.family_index[8:] > 0).all()
    ref = next(iter(train_loader(d.builder, d.schedule, d.fold, False, 0, 1, 0)))          # preset A
    assert torch.equal(ref.wave, b.wave[:8]) and ref.keys == b.keys[:8]


# ---------------------------------------------------------------- audio and operators
def speech(n=24000):
    t = np.arange(n) / 16000
    return (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t)) / 2
            + 0.05 * np.random.default_rng(0).standard_normal(n)).astype(np.float32)


def test_segments():
    assert segment_bounds(100, 200, 77) == (0, 100) and segment_bounds(300, 200, 0) == (0, 200)
    starts = {segment_bounds(300, 200, p)[0] for p in range(500)}
    assert starts == set(range(101))
    x = np.arange(3, dtype=np.float32)
    y, n = pad_segment(x, 7, "repeat")
    assert y.tolist() == [0, 1, 2, 0, 1, 2, 0] and n == 7
    y, n = pad_segment(x, 5, "zero_pad")
    assert y.tolist() == [0, 1, 2, 0, 0] and n == 3


def test_delay_estimate_and_length_policy():
    x = speech()
    y = np.concatenate([np.zeros(137, np.float32), 0.5 * x])
    lag, peak = estimate_delay(x, y)
    assert lag == 137 and peak > 0.95
    assert np.allclose(shift_and_fit(y, 137, x.size, 0, "t"), 0.5 * x)
    with pytest.raises(AudioError, match="differs"):
        shift_and_fit(x[:1000], 0, x.size, 800, "t")


def test_mulaw_matches_ffmpeg():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    pcm = np.arange(-32768, 32768, dtype="<i2")

    def ff(data, src, dst):
        return subprocess.run(["ffmpeg", "-loglevel", "error", "-f", src, "-ar", "8000", "-ac", "1", "-i", "pipe:0", "-f",
                               dst, "pipe:1"], input=data, capture_output=True, check=True).stdout
    code = np.frombuffer(ff(pcm.tobytes(), "s16le", "mulaw"), np.uint8)
    ours = mulaw_decode(mulaw_encode(pcm / 32768.0)) * 32768
    assert np.array_equal(mulaw_decode(code) * 32768, np.frombuffer(ff(code.tobytes(), "mulaw", "s16le"), "<i2"))
    # encoder rounding conventions may differ by one level; the reconstruction error must be equivalent
    theirs = mulaw_decode(code) * 32768
    assert np.abs(ours - pcm).max() <= np.abs(theirs - pcm).max() + 8
    assert np.mean((ours - pcm) ** 2) <= 1.02 * np.mean((theirs - pcm) ** 2)


@pytest.mark.parametrize("op,params", [("mp3_lame", {"bitrate_kbps": 32}), ("mp3_lame", {"bitrate_kbps": 128}),
                                       ("opus_libopus", {"bitrate_kbps": 24}), ("g711_mulaw", {}),
                                       ("generated_noise", {"snr_db": 10, "colour": "pink"})])
def test_online_operators_are_aligned_deterministic_and_not_identity(op, params):
    if ONLINE[op].needs_ffmpeg and shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    x = speech()
    y, info = apply_online(op, x, params, 5)
    assert y.size == x.size and y.dtype == np.float32
    assert estimate_delay(x, y)[0] == 0
    assert 1e-4 < np.abs(y - x).max()
    assert np.array_equal(apply_online(op, x, params, 5)[0], y)
    if op == "generated_noise":
        assert info["measured_snr_db"] == pytest.approx(10, abs=0.05)
        assert not np.array_equal(apply_online(op, x, params, 6)[0], y)
    if op == "g711_mulaw":
        spec = np.abs(np.fft.rfft(y)) ** 2
        assert spec[int(4300 / 8000 * spec.size):].sum() < 1e-3 * spec.sum()


def test_failures_are_not_replaced(monkeypatch):
    import splitlib.processing as P
    monkeypatch.setattr(P, "ffmpeg_encoders", lambda: frozenset())
    with pytest.raises(ProcessingError, match="no libmp3lame"):
        apply_online("mp3_lame", speech(), {"bitrate_kbps": 32}, 0)
    with pytest.raises(ProcessingError, match="silence"):
        apply_online("generated_noise", np.zeros(100, np.float32), {"snr_db": 10, "colour": "white"}, 0)


def test_pair_segment_comes_from_the_same_parent_samples(make_cfg, tmp_path):
    """A delayed gain-only 'codec' must line up with the reference segment sample by sample."""
    cfg = make_cfg()
    corpus = load_corpus(cfg, ("train",))
    info = make_pairs(corpus, ["train"], "fixture_codec", "F3",
                      lambda x, p: np.concatenate([np.zeros(100, np.float32), 0.5 * x]), "delay test", [{"step": 0}], tmp_path)
    assert info["delay_min_max"] == [100, 100]
    from splitlib.processing import OperatorSet
    from splitlib.views import ViewBuilder
    op = next(o for o in cfg.processing.operators if o.id == "fixture_codec")
    op.pairs = info["manifest"]
    builder = ViewBuilder(corpus, OperatorSet([op], ("F3",)), 1.0, "repeat")
    item = builder.build(corpus.records[0].key, 12345, "F3", "fixture_codec", '{"step": 0}')
    assert item["info"]["start"] > 0
    assert np.allclose(item["processed"], 0.5 * item["reference"], atol=1e-4)


def test_stale_and_misassigned_pairs_are_rejected(make_cfg, tmp_path):
    cfg = make_cfg()
    corpus = load_corpus(cfg, ("train",))
    info = make_pairs(corpus, ["train"], "fixture_codec", "F3", lambda x, p: 0.5 * x, "t", [{}], tmp_path)
    index = PairIndex(info["manifest"], "fixture_codec", "F3")
    row = next(iter(index.rows.values()))[0]
    index.load(row, read_audio(corpus.audio_path(corpus.records[0])).size, 800)
    sf.write(tmp_path / row.path, np.zeros(19200), 16000, subtype="PCM_16")
    with pytest.raises(AudioError, match="hash"):
        index.load(row, 19200, 800)
    with pytest.raises(ProcessingError, match="expected fixture_codec/F4"):
        PairIndex(info["manifest"], "fixture_codec", "F4")


def test_not_source_preserving_parents_are_excluded_everywhere(make_cfg, tmp_path):
    cfg = make_cfg()
    corpus = load_corpus(cfg, ("train",))
    op = next(o for o in cfg.processing.operators if o.id == "fixture_enhancer")
    with open(op.pairs, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    base = Path(op.pairs).parent
    victim = corpus.records[0].key
    for r in rows:
        r["path"] = str(Path("audio") / "fixture_enhancer" / Path(r["path"]).name)
        if r["parent_key"] == victim:
            r["preserves_source"] = "false"
    shutil.copytree(base / "audio" / "fixture_enhancer", tmp_path / "audio" / "fixture_enhancer")
    with open(tmp_path / "p.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)
    op.pairs = str(tmp_path / "p.csv")
    data = ExperimentData(cfg)
    assert data.excluded == [victim] and victim not in {r.key for r in data.train_records}
    with open(tmp_path / "p.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(r for r in rows if r["parent_key"] != victim)
    with pytest.raises(RunError, match="missing for training parents"):
        ExperimentData(cfg)


def test_register_external_files(make_cfg, tmp_path):
    corpus = load_corpus(make_cfg(), ("train",))
    for r in corpus.records:
        sf.write(tmp_path / f"{r.utt}.wav", 0.7 * read_audio(corpus.audio_path(r)), 16000)
    info = register_pairs(corpus, ["train"], "metricganplus", "F4", tmp_path, "tool x", {}, True)
    assert info["rows"] == 48 and info["weakly_aligned"] == 0
    (tmp_path / "metricganplus.csv").unlink()
    (tmp_path / f"{corpus.records[0].utt}.wav").unlink()
    with pytest.raises(ProcessingError, match="found 0"):
        register_pairs(corpus, ["train"], "metricganplus", "F4", tmp_path, "tool x", {}, True)


def test_corpus_audio_must_be_16k_mono(tmp_path):
    sf.write(tmp_path / "a.wav", np.zeros(800) + 0.1, 8000)
    with pytest.raises(AudioError, match="16 kHz mono"):
        read_audio(tmp_path / "a.wav")
    assert read_audio(tmp_path / "a.wav", resample=True).size == 1600


def tiny_codecs():
    tf = pytest.importorskip("transformers")
    yield "encodec_24k", tf.EncodecModel(tf.EncodecConfig(num_filters=4, hidden_size=16, codebook_size=32, codebook_dim=16)), \
        {"bandwidth_kbps": 6.0}
    yield "dac_16k", tf.DacModel(tf.DacConfig(encoder_hidden_size=8, decoder_hidden_size=64, n_codebooks=4, codebook_size=32,
                                              codebook_dim=4, sampling_rate=16000)), {"n_codebooks": 2}
    yield "mimi", tf.MimiModel(tf.MimiConfig(num_filters=4, hidden_size=32, codebook_size=32, codebook_dim=16,
                                             vector_quantization_hidden_dimension=16, num_hidden_layers=1, num_attention_heads=2,
                                             num_key_value_heads=2, head_dim=16, intermediate_size=32, num_quantizers=4,
                                             upsample_groups=32,
                                             upsampling_ratios=[8, 6, 5, 4])), {"n_codebooks": 2}


def test_neural_codec_wiring_with_random_weights():
    """Real transformers architectures, random weights: checks the call path, not codec quality."""
    x = speech(16000)
    for op, model, params in tiny_codecs():
        y = NeuralCodec(op, model=model)(x, params)
        assert y.dtype == np.float32 and np.isfinite(y).all() and abs(y.size - x.size) <= 800, op
        with pytest.raises(ProcessingError):
            NeuralCodec(op, model=model)(x, {"wrong": 1})


def test_pairs_for_dev_cover_declared_partitions(make_cfg, tmp_path):
    """A manifest may declare dev_select/dev_cal/dev_probe itself; `dev` still means all of them."""
    cfg = make_cfg()
    corpus, _ = partition_dev(load_corpus(cfg, ("train", "dev")), cfg.data.dev_split)
    out = make_pairs(corpus, ["train", "dev"], "g711_mulaw", "F2", lambda x, p: x, "identity for a test", [{}], tmp_path)
    assert out["rows"] == 48 + 72
    with pytest.raises(ProcessingError, match="no reference utterances in .'eval'."):
        make_pairs(corpus, ["dev", "eval"], "mimi", "F3", lambda x, p: x, "identity for a test", [{}], tmp_path)


def test_merged_shards_equal_a_single_build(make_cfg, tmp_path):
    corpus = load_corpus(make_cfg(), ("train",))

    def build(out, shard):
        make_pairs(corpus, ["train"], "fixture_codec", "F3", lambda x, p: 0.5 * x, "t", [{}], out, shard=shard)
        return out / "fixture_codec.csv"
    build(tmp_path / "whole", (0, 1))
    parts = [build(tmp_path / f"part{k}", (k, 3)) for k in range(3)]
    assert merge_pairs(parts, tmp_path / "fixture_codec.csv") == 48
    whole = PairIndex(tmp_path / "whole" / "fixture_codec.csv", "fixture_codec", "F3").rows
    merged = PairIndex(tmp_path / "fixture_codec.csv", "fixture_codec", "F3").rows
    assert {k: [r.sha256 for r in v] for k, v in whole.items()} == {k: [r.sha256 for r in v] for k, v in merged.items()}
    assert all((tmp_path / r.path).is_file() for v in merged.values() for r in v)
    with pytest.raises(ProcessingError, match="overlap"):
        merge_pairs([parts[0], parts[0]], tmp_path / "twice.csv")


def test_make_pairs_command_for_dev_probe_only(fx, tmp_path, capsys):
    import yaml

    from splitlib.__main__ import main
    from splitlib.fixtures import fixture_config
    raw = fixture_config(fx, out_dir=str(tmp_path / "runs"))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(raw))
    command = ["make-pairs", "-c", str(tmp_path / "c.yaml"), "--operator", "g711_mulaw", "--out", str(tmp_path / "p")]
    assert main([*command, "--split", "dev_probe"]) == 0
    capsys.readouterr()
    rows = list(csv.DictReader(open(tmp_path / "p" / "g711_mulaw.csv", newline="")))
    cfg = config.load_config([tmp_path / "c.yaml"])
    corpus, _ = partition_dev(load_corpus(cfg, ("train", "dev")), cfg.data.dev_split)
    assert sorted(r["parent_key"] for r in rows) == sorted(r.key for r in corpus.split("dev_probe"))
    assert main([*command, "--split", "dev_probe", "--split", "dev"]) == 0        # continues, no duplicates
    assert json.loads(capsys.readouterr().out)["rows"] == 72


def test_resample_preserves_duration():
    assert resample_to(speech(16000), 16000, 24000).size == 24000
