"""Tes parser dataset baru memakai file sintetis kecil (tanpa data asli)."""
import numpy as np

from src.data import DATASETS, load_dataset
from src.data.base import RandomWindowCV, Recording

ALL = {"mhealth", "uci", "pamap2", "dsads", "recgym", "dg", "uschad", "hapt", "wisdm", "skodar", "rw",
       "oppo", "motionsense", "sho"}


def test_semua_14_dataset_terdaftar_dan_konstanta_lengkap():
    assert set(DATASETS) == ALL
    for name, m in DATASETS.items():
        assert m.FREQ > 0 and m.WINDOW_SECONDS > 0 and len(m.FOLDS) > 0, name


def test_dg_synthetic(tmp_path):
    root = tmp_path / "dg" / "dataset"
    root.mkdir(parents=True)
    names = ["S01R01", "S01R02", "S02R01", "S02R02", "S03R01", "S03R02", "S03R03", "S04R01", "S05R01", "S05R02",
             "S06R01", "S06R02", "S07R01", "S07R02", "S08R01", "S09R01", "S10R01"]
    rng = np.random.RandomState(0)
    for n in names:
        d = np.zeros((600, 11))
        d[:, 1:10] = rng.randn(600, 9)
        d[:, 10] = np.repeat([0, 1, 2], 200)
        np.savetxt(root / f"{n}.txt", d)
    data = load_dataset("dg", tmp_path)
    assert data.n_channels == 9 and data.n_classes == 2 and len(data.folds) == 10
    assert set(np.unique(data.rec.subject)) == set(range(1, 11))


def test_wisdm_membuang_baris_rusak(tmp_path):
    d = tmp_path / "wisdm" / "WISDM_ar_v1.1"
    d.mkdir(parents=True)
    lines = []
    for sub in (1, 1, 2):
        for _ in range(100):
            lines.append(f"{sub},Walking,123456,0.1,0.2,0.3;")
    lines.insert(5, "1,Walking,123,0.1,,0.3;")        # nilai kosong -> dibuang
    lines.insert(6, "garbage line")                    # baris rusak -> dibuang
    lines.insert(7, "1,Walking,1,0.1,0.2,0.3;1,Sitting,2,0.4,0.5,0.6;")  # 2 record 1 baris
    (d / "WISDM_ar_v1.1_raw.txt").write_text("\n".join(lines))
    rec = DATASETS["wisdm"].load(tmp_path / "wisdm")
    assert rec.x.shape == (302, 3)
    assert rec.y.max() == 2 and len(np.unique(rec.subject)) == 2


def test_motionsense_synthetic(tmp_path):
    base = tmp_path / "motionsense" / "A_DeviceMotion_data"
    from src.data.motionsense import TRIALS
    cols = ["Unnamed: 0"] + [f"c{i}" for i in range(12)]
    import pandas as pd
    for act, trials in TRIALS.items():
        for t in trials:
            (base / f"{act}_{t}").mkdir(parents=True)
            for sub in range(1, 25):
                df = pd.DataFrame(np.random.randn(30, 13), columns=cols)
                df.to_csv(base / f"{act}_{t}" / f"sub_{sub}.csv", index=False)
    rec = DATASETS["motionsense"].load(tmp_path / "motionsense")
    assert rec.x.shape[1] == 12 and len(rec.label_names) == 6
    assert len(np.unique(rec.block)) == 24 * 15


def make_rec(n=2000, c=3):
    rng = np.random.RandomState(0)
    y = np.repeat(np.arange(4), n // 4)
    return Recording(rng.randn(n, c).astype(np.float32), y, np.ones(n, dtype=np.int64),
                     np.zeros(n, dtype=np.int64), label_names=list("abcd"))


def test_random_window_cv_bagian_test_saling_lepas_dan_lengkap():
    d = RandomWindowCV(make_rec(), folds=[0, 1, 2, 3, 4], window=50)
    tests = [d._split(i, 1, 0.1)[2] for i in range(5)]
    assert sorted(np.concatenate(tests).tolist()) == list(range(len(d.y)))   # tiap window 1x jadi test
    for i in range(5):
        tr, va, te = d._split(i, 1, 0.1)
        assert not (set(tr) & set(te)) and not (set(va) & set(te)) and not (set(tr) & set(va))
    p = d.get_fold(0, 1)
    assert p["train"][0].shape[1:] == (50, 3)
    assert d.describe_fold(0)["n_test"] == len(tests[0])
