import json

import torch

from src.data.base import HARData
from src.train import load_config, train_one_fold
from tests.test_data import make_rec


def test_train_one_fold_runs_and_is_deterministic(tmp_path):
    d = HARData(make_rec(n_per_sub=800), folds=[[1], [2], [3]], window=100)
    cfg = load_config("mhealth")
    cfg["train"]["epochs"] = 3
    r1 = train_one_fold(cfg, d, 0, seed=1, device=torch.device("cpu"), ckpt_path=tmp_path / "a.pt")
    r2 = train_one_fold(cfg, d, 0, seed=1, device=torch.device("cpu"), ckpt_path=tmp_path / "b.pt")
    assert r1["epochs_run"] == 3 and (tmp_path / "a.pt").exists()
    assert 0 <= r1["test_f1"] <= 1
    assert r1["history"][0]["train_loss"] == r2["history"][0]["train_loss"]  # seed sama -> sama
    json.dumps(r1)  # hasil harus bisa diserialisasi ke JSON
