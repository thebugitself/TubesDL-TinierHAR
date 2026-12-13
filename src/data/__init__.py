"""Registrasi dan pemuat dataset HAR terpadu."""
import importlib

from .base import HARData, RandomWindowCV, Recording

_DATASET_MODULES = ("mhealth", "uci", "pamap2", "dsads", "recgym", "dg", "uschad", "hapt", "wisdm", "skodar", "rw", "oppo", "motionsense", "sho")
DATASETS = {}

for _mod_name in _DATASET_MODULES:
    try:
        _mod = importlib.import_module(f".{_mod_name}", __name__)
    except ImportError:
        continue
    if hasattr(_mod, "NAME") and hasattr(_mod, "load"):
        DATASETS[_mod.NAME] = _mod
        globals()[_mod_name] = _mod


def load_dataset(name, data_root="data"):
    """Baca dataset mentah -> HARData (window, label, fold siap pakai)."""
    if name not in DATASETS:
        available = ", ".join(sorted(DATASETS)) or "(kosong)"
        raise KeyError(f"Dataset '{name}' tidak ditemukan. Tersedia: {available}")
    m = DATASETS[name]
    rec = m.load(f"{data_root}/{name}")
    cls = RandomWindowCV if getattr(m, "CV_MODE", "subject") == "random_windows" else HARData
    return cls(rec, m.FOLDS, window=int(m.WINDOW_SECONDS * m.FREQ))


def get_dataset_folds(cfg, seed=1):
    """Adapter DataLoader per fold untuk kompatibilitas trainer berbasis PyTorch DataLoader."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    ds_cfg = cfg.get("dataset", {})
    name = ds_cfg.get("name", ds_cfg) if isinstance(ds_cfg, dict) else ds_cfg
    name = str(name).lower()

    data_cfg = cfg.get("data", {})
    data_root = data_cfg.get("root", "data")
    val_frac = float(data_cfg.get("val_ratio", 0.1))
    batch_size = int(data_cfg.get("batch_size", 64))
    num_workers = int(data_cfg.get("num_workers", 0))

    har_data = load_dataset(name, data_root=data_root)
    pin_memory = torch.cuda.is_available()

    for fold_idx in range(len(har_data.folds)):
        parts = har_data.get_fold(fold_idx, seed=seed, val_frac=val_frac)
        loaders = []
        for split_name, shuffle in (("train", True), ("val", False), ("test", False)):
            X, y = parts[split_name]
            x_tensor = torch.from_numpy(X).unsqueeze(1)  # (N, 1, T, C)
            y_tensor = torch.from_numpy(y)
            ds = TensorDataset(x_tensor, y_tensor)
            loaders.append(
                DataLoader(
                    ds,
                    batch_size=batch_size,
                    shuffle=shuffle,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                )
            )
        yield fold_idx, loaders[0], loaders[1], loaders[2], har_data.n_channels, har_data.n_classes
