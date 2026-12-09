"""Unit tests for training pipeline (`src/train.py`) and PAMAP2 (`src/data/pamap2.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.pamap2 import (
    DEFAULT_ACTIVITY_IDS,
    build_loso_fold_loaders,
    create_sliding_windows,
    downsample_100_to_33,
    interpolate_nan,
    normalize_splits,
)
from src.train import (
    EarlyStopping,
    atomic_write_json,
    load_config,
    load_json,
    run_experiment,
    train_fold,
)


class DummyHARNet(nn.Module):
    """Minimal HAR classifier accepting (B, 1, T, C) inputs for training tests."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=(3, 1), padding=(1, 0))
        self.head = nn.Linear(8 * in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv(x))  # (B, 8, T, C)
        h = h.mean(dim=2)             # (B, 8, C)
        return self.head(h.flatten(1))


def _make_dummy_loaders(
    n_train: int = 32,
    n_val: int = 12,
    n_test: int = 12,
    t_len: int = 32,
    n_channels: int = 6,
    n_classes: int = 3,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    x_tr = rng.standard_normal((n_train, 1, t_len, n_channels)).astype(np.float32)
    y_tr = rng.integers(0, n_classes, size=n_train, dtype=np.int64)
    # Add class-correlated offset so model can learn
    for c in range(n_classes):
        x_tr[y_tr == c] += c * 1.5

    x_va = rng.standard_normal((n_val, 1, t_len, n_channels)).astype(np.float32)
    y_va = rng.integers(0, n_classes, size=n_val, dtype=np.int64)
    for c in range(n_classes):
        x_va[y_va == c] += c * 1.5

    x_te = rng.standard_normal((n_test, 1, t_len, n_channels)).astype(np.float32)
    y_te = rng.integers(0, n_classes, size=n_test, dtype=np.int64)
    for c in range(n_classes):
        x_te[y_te == c] += c * 1.5

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=8,
        shuffle=True,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_va), torch.from_numpy(y_va)), batch_size=8
    )
    te_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_te), torch.from_numpy(y_te)), batch_size=8
    )
    return tr_loader, va_loader, te_loader


class TestConfigAndUtils(unittest.TestCase):
    def test_load_config_merges_default_and_pamap2(self) -> None:
        cfg = load_config("configs/pamap2.yaml", "configs/default.yaml")
        self.assertEqual(cfg["dataset"]["name"], "pamap2")
        self.assertEqual(cfg["dataset"]["n_channels"], 18)
        self.assertEqual(cfg["dataset"]["n_classes"], 12)
        self.assertEqual(cfg["model"]["n_blocks"], 4)
        self.assertEqual(cfg["model"]["gru_hidden"], 16)
        self.assertEqual(cfg["training"]["optimizer"], "adamw")
        self.assertEqual(cfg["training"]["early_stopping"]["patience"], 15)

    def test_early_stopping(self) -> None:
        es = EarlyStopping(patience=2, min_delta=0.01)
        self.assertTrue(es.step(1.0))
        self.assertFalse(es.should_stop)
        self.assertFalse(es.step(1.0))
        self.assertFalse(es.should_stop)
        self.assertFalse(es.step(1.0))
        self.assertTrue(es.should_stop)

    def test_atomic_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "state.json"
            payload = {"seed": 1, "folds": {"101": {"macro_f1": 0.85}}}
            atomic_write_json(p, payload)
            self.assertEqual(load_json(p), payload)


class TestTrainingLoop(unittest.TestCase):
    def test_train_fold_saves_checkpoint_and_returns_metrics(self) -> None:
        tr, va, te = _make_dummy_loaders()
        model = DummyHARNet(in_channels=6, num_classes=3)
        cfg = {
            "training": {
                "epochs": 6,
                "learning_rate": 0.01,
                "weight_decay": 1e-4,
                "optimizer": "adamw",
                "label_smoothing": 0.05,
                "scheduler": {"type": "reduce_on_plateau", "factor": 0.1, "patience": 2},
                "early_stopping": {"patience": 4},
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best.pt"
            res = train_fold(
                model=model,
                train_loader=tr,
                val_loader=va,
                test_loader=te,
                cfg=cfg,
                device=torch.device("cpu"),
                checkpoint_path=ckpt,
            )
            self.assertTrue(ckpt.exists())
            self.assertIn("test_macro_f1", res)
            self.assertIn("test_accuracy", res)
            self.assertGreaterEqual(res["test_macro_f1"], 0.0)
            self.assertLessEqual(res["test_macro_f1"], 1.0)

    def test_run_experiment_resume(self) -> None:
        cfg = {
            "dataset": {"name": "synthetic"},
            "seed_list": [1, 2],
            "training": {
                "epochs": 3,
                "learning_rate": 0.01,
                "optimizer": "adamw",
                "scheduler": {"type": "cosine"},
                "early_stopping": {"patience": 2},
            },
            "output": {"resume": True},
        }

        def model_builder(_cfg, n_ch, n_cls):
            return DummyHARNet(in_channels=n_ch, num_classes=n_cls)

        def folds_builder(_cfg, seed):
            for fid in [1, 2]:
                tr, va, te = _make_dummy_loaders(seed=seed + fid)
                yield fid, tr, va, te, 6, 3

        with tempfile.TemporaryDirectory() as tmp:
            state1 = run_experiment(
                cfg,
                output_dir=tmp,
                model_builder=model_builder,
                folds_builder=folds_builder,
                device=torch.device("cpu"),
            )
            self.assertIn("summary", state1)
            self.assertTrue((Path(tmp) / "summary.json").exists())

            # Second run should resume cleanly without rerunning completed folds
            calls = {"count": 0}

            def counting_model_builder(_cfg, n_ch, n_cls):
                calls["count"] += 1
                return DummyHARNet(in_channels=n_ch, num_classes=n_cls)

            state2 = run_experiment(
                cfg,
                output_dir=tmp,
                model_builder=counting_model_builder,
                folds_builder=folds_builder,
                device=torch.device("cpu"),
            )
            self.assertEqual(calls["count"], 0)
            self.assertEqual(
                state1["summary"]["macro_f1_mean"], state2["summary"]["macro_f1_mean"]
            )


class TestPAMAP2Pipeline(unittest.TestCase):
    def test_interpolate_and_downsample(self) -> None:
        sig = np.array([[1.0, np.nan], [np.nan, 2.0], [3.0, 4.0], [4.0, 5.0]], dtype=np.float32)
        filled = interpolate_nan(sig)
        self.assertFalse(np.isnan(filled).any())
        self.assertAlmostEqual(float(filled[1, 0]), 2.0, places=4)

        labels = np.array([1, 1, 1, 2], dtype=np.int64)
        ds_sig, ds_lbl = downsample_100_to_33(filled, labels, step=3)
        self.assertEqual(ds_sig.shape[0], 2)
        self.assertEqual(ds_lbl.shape[0], 2)

    def test_sliding_windows_discards_null_and_maps_labels(self) -> None:
        # 300 samples, 18 channels: first 150 transient (0), next 150 activity 4 (walking)
        signals = np.ones((300, 18), dtype=np.float32)
        labels = np.array([0] * 150 + [4] * 150, dtype=np.int64)
        x, y = create_sliding_windows(signals, labels, window_size=132, step_size=66)
        self.assertGreater(len(y), 0)
        expected_idx = DEFAULT_ACTIVITY_IDS.index(4)
        self.assertTrue(np.all(y == expected_idx))
        self.assertEqual(x.shape[1:], (132, 18))

    def test_normalize_and_loso_loaders(self) -> None:
        rng = np.random.default_rng(42)
        subject_data = {}
        for sid in [101, 102, 103]:
            x = rng.normal(loc=10.0, scale=2.0, size=(20, 132, 18)).astype(np.float32)
            y = rng.integers(0, 12, size=(20,), dtype=np.int64)
            subject_data[sid] = (x, y)

        x_tr, x_va, x_te = normalize_splits(
            subject_data[101][0], subject_data[102][0], subject_data[103][0]
        )
        self.assertAlmostEqual(float(x_tr.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(x_tr.std()), 1.0, places=3)

        folds = list(
            build_loso_fold_loaders(
                subject_data, val_ratio=0.2, batch_size=8, num_workers=0, seed=1
            )
        )
        self.assertEqual(len(folds), 3)
        fid, tr_loader, _, _, n_ch, n_cls = folds[0]
        self.assertEqual(fid, 101)
        self.assertEqual(n_ch, 18)
        self.assertEqual(n_cls, 12)
        xb, yb = next(iter(tr_loader))
        self.assertEqual(tuple(xb.shape[1:]), (1, 132, 18))
        self.assertEqual(yb.dtype, torch.int64)


if __name__ == "__main__":
    unittest.main()
