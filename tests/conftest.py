import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)


@pytest.fixture(scope="session")
def fx(tmp_path_factory):
    from splitlib.fixtures import make_fixtures
    return make_fixtures(tmp_path_factory.mktemp("fixtures") / "data")


@pytest.fixture
def make_cfg(fx, tmp_path):
    from splitlib.fixtures import fixture_config
    from splitlib.smoke import make_config

    def make(**kw):
        kw.setdefault("out_dir", tmp_path / "runs")
        return make_config(fixture_config(fx, **kw))
    return make
