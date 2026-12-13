import copy
from pathlib import Path

import pytest
import torch
import yaml

from src.augment import Augmenter, jitter, magnitude_warp, scaling
from src.data.base import HARData
from src.metrics import count_params
from src.models import build_model
from src.models.tinierhar import TinierHAR
from src.train import load_config, train_one_fold
from tests.test_data import make_rec

EXP_DIR = Path(__file__).resolve().parents[1] / "configs/experiments"


@pytest.mark.parametrize("flags", [dict(use_conv=False), dict(shortcut=False), dict(use_gru=False),
                                   dict(aggregation="mean"), dict(n_blocks=8, gru_hidden=32)])
def test_ablation_flags_output_shape(flags):
    out = TinierHAR(9, 6, **flags)(torch.randn(2, 1, 128, 9))
    assert out.shape == (2, 6)


def test_ablation_param_counts():
    full = count_params(TinierHAR(23, 12))
    assert count_params(TinierHAR(23, 12, aggregation="mean")) == full - 33          # tanpa Linear attention (32+1)
    assert count_params(TinierHAR(23, 12, shortcut=False)) < full                    # tanpa conv 1x1+BN shortcut
    assert count_params(TinierHAR(23, 12, n_blocks=8, gru_hidden=32)) > 2 * full     # E1: lebih besar


def test_augment_shapes_and_disabled_is_identity():
    x = torch.randn(5, 1, 100, 4)
    for fn in (lambda v: jitter(v, 0.1), lambda v: scaling(v, 0.1), lambda v: magnitude_warp(v, 0.2)):
        assert fn(x).shape == x.shape and not torch.equal(fn(x), x)
    assert torch.equal(Augmenter({})(x), x) and torch.equal(Augmenter(None)(x), x)
    aug = Augmenter({"p": 1.0, "jitter": 0.1, "scaling": 0.1, "magnitude_warp": 0.2})
    assert aug(x).shape == x.shape and not torch.equal(aug(x), x)


def test_augment_p_zero_keeps_data():
    x = torch.randn(8, 1, 50, 3)
    assert torch.equal(Augmenter({"p": 0.0, "jitter": 0.5})(x), x)


def test_all_experiment_configs_load_and_build():
    for f in sorted(EXP_DIR.glob("*.yaml")):
        cfg = load_config("mhealth", f)
        assert cfg["name"] == yaml.safe_load(open(f))["name"] != "baseline"
        build_model(23, 12, cfg["model"])  # semua kunci model dikenali (termasuk type: tinyhar/deepconvlstm)


@pytest.mark.parametrize("extra", [dict(train=dict(scheduler="cosine")), dict(train=dict(label_smoothing=0.1)),
                                   dict(augment=dict(p=1.0, jitter=0.05, scaling=0.1, magnitude_warp=0.2))])
def test_train_options_run(tmp_path, extra):
    d = HARData(make_rec(n_per_sub=800), folds=[[1], [2], [3]], window=100)
    cfg = load_config("mhealth")
    for k, v in extra.items():
        cfg[k] = {**cfg.get(k, {}), **v}
    cfg["train"]["epochs"] = 2
    r = train_one_fold(cfg, d, 0, 1, torch.device("cpu"), tmp_path / "m.pt")
    assert r["epochs_run"] == 2 and 0 <= r["test_f1"] <= 1
