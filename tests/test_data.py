import tempfile
from pathlib import Path

import numpy as np

from src.data import DATASETS, get_dataset_folds, load_dataset
from src.data.base import HARData, Recording, sliding_window_starts
from src.data.mhealth import _interpolate_linear_both, load as load_mhealth


def make_rec(n_per_sub=400, subjects=(1, 2, 3), C=3):
    rng = np.random.RandomState(0)
    xs, ys, subs = [], [], []
    for s in subjects:
        xs.append(rng.randn(n_per_sub, C).astype(np.float32) + s * 10)  # tiap subjek punya mean beda
        y = np.zeros(n_per_sub, dtype=int)
        y[100:300] = 1
        y[300:] = 2
        ys.append(y)
        subs.append(np.full(n_per_sub, s))
    subject = np.concatenate(subs)
    return Recording(np.concatenate(xs), np.concatenate(ys), subject, subject.copy(), ["null", "a", "b"], (0,))


def test_window_starts_stay_inside_blocks():
    block = np.r_[np.zeros(250, int), np.ones(100, int)]
    starts = sliding_window_starts(block, window=100, step=50)
    assert starts.tolist() == [0, 50, 100, 150, 250]  # 150+100=250 masih muat; blok 2 hanya 1 window
    assert all(block[s] == block[s + 99] for s in starts)


def test_null_windows_dropped_and_labels_remapped():
    d = HARData(make_rec(), folds=[[1], [2], [3]], window=100)
    assert d.n_classes == 2 and d.class_names == ["a", "b"]
    assert set(d.y.tolist()) == {0, 1}
    # per subjek 400 baris, step 50: window start 100,150,200,250,300 lolos (start 0 & 50 mayoritas/seri null -> dibuang)
    assert len(d.y) == 3 * 5


def test_fold_no_subject_leak_and_train_only_normalization():
    d = HARData(make_rec(), folds=[[1], [2], [3]], window=100)
    f = d.get_fold(0, seed=1)
    n = sum(len(v[1]) for v in f.values())
    assert n == len(d.y)
    assert len(f["test"][1]) == (d.window_subject == 1).sum()
    # normalisasi dari subjek train (2,3; mean ~25) -> subjek test (mean ~10) harus terlihat jauh di bawah 0
    assert f["test"][0].mean() < -1.0
    assert abs(f["train"][0].mean()) < 0.6
    # val 10% dari train, tidak overlap indeks dengan test
    assert abs(len(f["val"][1]) - 0.1 * (len(f["train"][1]) + len(f["val"][1]))) <= 1


def test_same_seed_same_split():
    d = HARData(make_rec(), folds=[[1], [2], [3]], window=100)
    a, b = d.get_fold(1, seed=3), d.get_fold(1, seed=3)
    assert np.array_equal(a["val"][0], b["val"][0])


def test_describe_fold_counts_and_labels():
    d = HARData(make_rec(), folds=[[1], [2], [3]], window=100)
    info = d.describe_fold(0)
    assert info["test_subjects"] == [1]
    assert info["n_train_val"] == 10
    assert info["n_test"] == 5
    assert sum(info["test_label_counts"]) == 5


def test_mhealth_load_and_dataset_registry():
    assert "mhealth" in DATASETS
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "mhealth" / "MHEALTHDATASET"
        root.mkdir(parents=True)
        rng = np.random.RandomState(42)
        for s in range(1, 11):
            x = rng.randn(500, 23).astype(np.float32) + s
            y = np.zeros((500, 1), dtype=np.int64)
            y[100:300, 0] = 1
            y[300:, 0] = 2
            rows = np.hstack([x, y])
            np.savetxt(root / f"mHealth_subject{s}.log", rows, fmt="%.6f")

        data = load_dataset("mhealth", tmp)
        assert data.window == 200
        assert data.n_channels == 23
        assert data.n_classes == 12
        assert len(data.folds) == 5
        assert len(data.y) == 10 * 3

        folds = list(
            get_dataset_folds(
                {"dataset": "mhealth", "data": {"root": tmp, "batch_size": 8, "num_workers": 0}},
                seed=1,
            )
        )
        assert len(folds) == 5
        fold_id, tr_loader, val_loader, te_loader, n_ch, n_cls = folds[0]
        assert fold_id == 0 and n_ch == 23 and n_cls == 12
        xb, yb = next(iter(tr_loader))
        assert xb.shape[1:] == (1, 200, 23)
        assert yb.ndim == 1


def test_mhealth_missing_file_and_interpolation():
    arr = np.array([[np.nan, 2.0], [1.0, np.nan], [3.0, 6.0], [np.nan, np.nan]], dtype=np.float64)
    interp = _interpolate_linear_both(arr)
    assert np.allclose(interp[:, 0], [1.0, 1.0, 3.0, 3.0])
    assert np.allclose(interp[:, 1], [2.0, 4.0, 6.0, 6.0])

    with tempfile.TemporaryDirectory() as tmp:
        try:
            load_mhealth(tmp)
            raise AssertionError("Seharusnya melempar FileNotFoundError")
        except FileNotFoundError:
            pass
