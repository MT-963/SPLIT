"""The pretrained loader on tiny local checkpoints saved in the real transformers formats."""
import shutil

import pytest
import torch
from conftest import ROOT

import splitlib.config as config
from splitlib.checkpoints import ChecksumError
from splitlib.fixtures import tiny_ssl
from splitlib.frontends import FrontendError, SSLConfig, SSLFrontend


@pytest.fixture
def registry(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "registries", tmp_path / "registries")
    monkeypatch.setattr(config, "REGISTRY_DIR", tmp_path / "registries")
    return tmp_path / "registries"


@pytest.fixture
def saved(tmp_path):
    f = SSLFrontend(SSLConfig(**tiny_ssl())).eval()
    folder = tmp_path / "converted"
    f.encoder.save_pretrained(folder)
    (folder / "preprocessor_config.json").write_text('{"do_normalize": true}')
    return f, folder


def load(folder, backbone="w2v2_base_ls960_fairseq", **kw):
    return SSLFrontend(SSLConfig("ssl", backbone, checkpoint=str(folder), **{"input_normalize": True, **kw})).eval()


@pytest.mark.parametrize("fmt", ["safetensors", "bin"])
def test_converted_checkpoint_loads_exactly_and_is_locked(registry, saved, fmt):
    original, folder = saved
    if fmt == "bin":
        torch.save(original.encoder.state_dict(), folder / "pytorch_model.bin")
        (folder / "model.safetensors").unlink()
    x, n = torch.randn(1, 16000), torch.tensor([16000])
    f = load(folder)
    assert torch.allclose(f(x, n).x, original(x, n).x, atol=1e-6)
    assert f.provenance()["file"]["sha256"] and f.provenance()["pretrained"]
    assert f.encoder.config.layerdrop == 0
    assert (registry / "checkpoint_lock.json").exists()
    with torch.no_grad():
        original.encoder.encoder.layers[0].attention.k_proj.weight.add_(1)
    original.encoder.save_pretrained(folder) if fmt == "safetensors" else \
        torch.save(original.encoder.state_dict(), folder / "pytorch_model.bin")
    with pytest.raises(ChecksumError, match="locked"):
        load(folder)


def test_bad_checkpoints_are_refused(registry, saved, tmp_path):
    original, folder = saved
    with pytest.raises(FrontendError, match="do_normalize"):
        load(folder, input_normalize=False)
    with pytest.raises(FrontendError, match="not listed"):                       # HF entry pins pytorch_model.bin
        load(folder, backbone="w2v2_base_ls960_hf")
    shutil.copytree(folder, tmp_path / "hf")
    torch.save(original.encoder.state_dict(), tmp_path / "hf" / "pytorch_model.bin")
    with pytest.raises(ChecksumError, match="registry"):
        load(tmp_path / "hf", backbone="w2v2_base_ls960_hf")
    partial = {k: v for k, v in original.encoder.state_dict().items() if "layers.1" not in k}
    shutil.copytree(folder, tmp_path / "partial")
    (tmp_path / "partial" / "model.safetensors").unlink()
    torch.save(partial, tmp_path / "partial" / "pytorch_model.bin")
    with pytest.raises(FrontendError, match="missing"):
        load(tmp_path / "partial")
    with pytest.raises(FrontendError, match="fairseq release"):
        SSLFrontend(SSLConfig("ssl", "w2v2_base_ls960_fairseq", input_normalize=True))
