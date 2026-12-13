"""Logika data yang dipakai semua dataset: sliding window, normalisasi, split fold.

Setiap file src/data/<dataset>.py hanya bertugas membaca data mentah menjadi `Recording`
(array sinyal + label + id subjek + id blok). Sisanya dikerjakan di sini.

Mengikuti dataloader resmi (reference/dataloaders/dataloader_base.py), perbedaan dicatat
di docs/DISCREPANCIES.md.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Recording:
    """Data mentah satu dataset, semua subjek digabung baris demi baris (waktu)."""

    x: np.ndarray            # (N, C) float32, sinyal sensor
    y: np.ndarray            # (N,)   int, label per sampel (indeks ke label_names, termasuk kelas null)
    subject: np.ndarray      # (N,)   int, id subjek
    block: np.ndarray        # (N,)   int, id blok kontinu; window TIDAK boleh melewati batas blok
    label_names: list
    null_labels: tuple = ()  # indeks label yang window-nya dibuang (mis. "other"/0 di MHEALTH, PAMAP2)
    channel_names: list = field(default_factory=list)


def sliding_window_starts(block, window, step):
    """Indeks awal semua window di dalam tiap blok.

    Paper Sec. 4: window 4 detik, overlap 50% -> step = window // 2.
    Sama dengan resmi: window dibuat selama start + window <= akhir blok.
    """
    if len(block) == 0:
        return np.array([], dtype=np.int64)
    edges = np.flatnonzero(np.diff(block)) + 1
    bounds = np.concatenate([[0], edges, [len(block)]])
    starts = [np.arange(s, e - window + 1, step, dtype=np.int64) for s, e in zip(bounds[:-1], bounds[1:])]
    return np.concatenate(starts) if starts else np.array([], dtype=np.int64)


class HARData:
    """Window + label + fold untuk satu dataset.

    folds : list of list subjek test. Fold i = test subjek folds[i], train = semua subjek lain.
    """

    def __init__(self, rec, folds, window, step=None):
        self.rec = rec
        self.folds = folds
        self.window = window
        step = step or window // 2  # overlap 50%

        starts = sliding_window_starts(rec.block, window, step)

        # Label window = label sampel yang paling sering muncul (mode), seri -> label terkecil
        # (sama dengan pandas .mode().loc[0] di kode resmi)
        n_lab = len(rec.label_names)
        modes = np.array(
            [np.bincount(rec.y[s:s + window], minlength=n_lab).argmax() for s in starts],
            dtype=np.int64,
        )

        keep = ~np.isin(modes, rec.null_labels)  # buang window yang mayoritas kelas null
        self.starts, modes = starts[keep], modes[keep]
        self.window_subject = rec.subject[self.starts]

        # Label dipetakan ulang ke 0..K-1 (urutan asli dipertahankan)
        kept_labels = [i for i in range(n_lab) if i not in rec.null_labels]
        remap = {old: new for new, old in enumerate(kept_labels)}
        self.y = np.array([remap[int(m)] for m in modes], dtype=np.int64)
        self.class_names = [rec.label_names[i] for i in kept_labels]
        self.n_classes = len(kept_labels)
        self.n_channels = rec.x.shape[1]
        self.subjects = sorted(np.unique(rec.subject).tolist())

    def get_fold(self, i, seed, val_frac=0.1):
        """Mengembalikan dict train/val/test, masing-masing (X, y) dengan X: (n, T, C) float32.

        - Normalisasi: standardisasi (x - mean) / (std + eps); mean/std dihitung dari SEMUA baris
          subjek train (bukan dari subjek test) lalu dipakai juga untuk test (resmi: Normalizer).
        - Validasi: 10% window train diacak (sama dengan resmi: train_vali_quote = 0.9).
          Window yang overlap bisa ada di train & val -> val optimis, tercatat di DISCREPANCIES.
        """
        rec = self.rec
        test_subjects = self.folds[i]
        train_rows = ~np.isin(rec.subject, test_subjects)
        mean = rec.x[train_rows].mean(0, dtype=np.float64)
        std = rec.x[train_rows].std(0, ddof=1, dtype=np.float64)  # ddof=1 seperti pandas
        x_norm = ((rec.x - mean) / (std + np.finfo(float).eps)).astype(np.float32)

        is_test = np.isin(self.window_subject, test_subjects)
        test_idx = np.flatnonzero(is_test)
        train_idx = np.flatnonzero(~is_test)
        perm = np.random.RandomState(seed).permutation(len(train_idx))
        n_train = int((1 - val_frac) * len(train_idx))
        val_idx, train_idx = train_idx[perm[n_train:]], train_idx[perm[:n_train]]

        offsets = np.arange(self.window)
        out = {}
        for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
            if len(idx) == 0:
                X = np.empty((0, self.window, self.n_channels), dtype=np.float32)
            else:
                X = x_norm[self.starts[idx][:, None] + offsets]  # (n, T, C)
            out[name] = (X, self.y[idx])
        return out

    def describe_fold(self, i):
        """Ringkasan untuk verifikasi: jumlah window train(+val)/test dan distribusi label test."""
        is_test = np.isin(self.window_subject, self.folds[i])
        return {
            "test_subjects": self.folds[i],
            "n_train_val": int((~is_test).sum()),
            "n_test": int(is_test.sum()),
            "test_label_counts": np.bincount(self.y[is_test], minlength=self.n_classes).tolist(),
        }


class RandomWindowCV(HARData):
    """Mode "SOCV" kode resmi, dipakai SKODAR (hanya 1 subjek, tidak bisa dipisah per subjek).

    Semua window (yang saling overlap) diacak, dibagi `n_folds` bagian sama besar; bagian ke-i = test,
    sisanya 90% train / 10% val. Standardisasi memakai SEMUA baris (resmi: normalisasi sebelum split).
    Konsekuensi: window test overlap dengan window train, jadi skor lebih optimis (dicatat di DISCREPANCIES).
    `folds` = [0..n_folds-1] (nomor bagian), bukan daftar subjek.
    """

    def __init__(self, rec, folds, window, step=None):
        super().__init__(rec, folds, window, step)
        self.n_folds = len(folds)

    def _split(self, i, seed, val_frac):
        order = np.random.RandomState(seed).permutation(len(self.y))
        part = len(order) // self.n_folds
        start = i * part
        end = (i + 1) * part if i < self.n_folds - 1 else len(order)
        test_idx = order[start:end]
        rest = np.concatenate([order[:start], order[end:]])
        n_train = int((1 - val_frac) * len(rest))
        return rest[:n_train], rest[n_train:], test_idx

    def get_fold(self, i, seed, val_frac=0.1):
        rec = self.rec
        mean = rec.x.mean(0, dtype=np.float64)
        std = rec.x.std(0, ddof=1, dtype=np.float64)
        x_norm = ((rec.x - mean) / (std + np.finfo(float).eps)).astype(np.float32)
        offsets = np.arange(self.window)
        train_idx, val_idx, test_idx = self._split(i, seed, val_frac)
        out = {}
        for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
            out[name] = (x_norm[self.starts[idx][:, None] + offsets], self.y[idx])
        return out

    def describe_fold(self, i):
        _, _, test_idx = self._split(i, seed=1, val_frac=0.1)
        return {
            "test_subjects": self.folds[i],
            "n_train_val": int(len(self.y) - len(test_idx)),
            "n_test": int(len(test_idx)),
            "test_label_counts": np.bincount(self.y[test_idx], minlength=self.n_classes).tolist(),
        }
