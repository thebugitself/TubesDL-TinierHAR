import importlib.util
from pathlib import Path

import pytest
import torch

from src.metrics import count_macs, count_params
from src.models.tinierhar import TinierHAR

ROOT = Path(__file__).resolve().parents[1]
# (C, kelas, T, params Fig. 2 paper dibulatkan 0.1K)
CASES = {
    "mhealth": (23, 12, 200, 20.5e3),
    "uci": (9, 6, 200, 9.6e3),
    "pamap2": (18, 12, 132, 16.7e3),
    "dsads": (45, 19, 100, 37.7e3),
    "recgym": (7, 12, 80, 8.3e3),
}


@pytest.mark.parametrize("name", CASES)
def test_output_shape(name):
    C, K, T, _ = CASES[name]
    out = TinierHAR(C, K)(torch.randn(3, 1, T, C))
    assert out.shape == (3, K)


@pytest.mark.parametrize("name", CASES)
def test_params_match_formula_and_paper(name):
    C, K, _, paper = CASES[name]
    # Figure 1: 38 + 136 + 4*136 + GRU + 33 + 33*K
    expected = 38 + 136 + 4 * 136 + 2 * 3 * (8 * C * 16 + 16 * 16 + 2 * 16) + 33 + 33 * K
    n = count_params(TinierHAR(C, K))
    assert n == expected
    assert abs(n - paper) < 100  # selisih hanya pembulatan di Figure 2


@pytest.mark.parametrize("name", CASES)
def test_params_match_official(name):
    path = ROOT / "reference/models/TinierHAR.py"
    if not path.exists():
        pytest.skip("reference/ tidak ada")
    spec = importlib.util.spec_from_file_location("official", path)
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)
    C, K, T, _ = CASES[name]
    cfg = dict(nb_conv_blocks=4, nb_filters=4, nb_units_gru=16, drop_prob=0.3)
    assert off.TinierHAR_Model((1, 1, T, C), K, 1, cfg).number_of_parameters() == count_params(TinierHAR(C, K))


def test_attention_weights_sum_to_one():
    from src.models.tinierhar import AttentionAggregation
    agg = AttentionAggregation(8)
    x = torch.randn(2, 5, 8)
    w = torch.softmax(agg.score(x), dim=1)
    assert torch.allclose(w.sum(dim=1), torch.ones(2, 1))


def test_macs_mhealth():
    assert 2.2e6 < count_macs(TinierHAR(23, 12), 200, 23) < 2.6e6  # paper: 2.4M
