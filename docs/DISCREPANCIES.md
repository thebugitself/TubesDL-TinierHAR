# Perbedaan Paper vs Kode Resmi vs Kode Kita

Aturan yang dipakai: jika paper ambigu atau berbeda dari kode resmi, **kita ikuti kode resmi** (default),
lalu dicatat di sini. Kolom "Dicek" menjelaskan bagaimana kita memastikannya (bukan asumsi).

Kode resmi = `reference/` (github.com/zhaxidele/TinierHAR). Dicek di dataset MHEALTH dan UCI-HAR dengan
`scripts/compare_official.py` (jumlah window train/val dan test + distribusi label test di tiap fold **identik**).

## A. Dataset & evaluasi

| # | Topik | Paper | Kode resmi | Kode kita | Dicek |
|---|---|---|---|---|---|
| A1 | Fold MHEALTH | "leave-one-subject-out" (Sec. 4) | 5 fold x 2 subjek: `[[1,2],[3,4],[5,6],[7,8],[9,10]]` | Ikut resmi (`src/data/mhealth.py: FOLDS`) | Kode resmi dibaca; window per fold identik |
| A2 | Fold UCI-HAR | subjek dikelompokkan (Sec. 4) | 10 fold x 3 subjek | Ikut resmi | identik |
| A3 | Window UCI-HAR | 4 s, overlap 2 s (Sec. 4, Table 1) | `window_seconds: 2.56` -> 128 sampel = segmen bawaan dataset (10299 window), tidak di-slide ulang | Ikut resmi (T=128) | MACs 637.4K (Fig. 2) hanya cocok dengan T=128; dengan T=200 jadi 995.8K |
| A4 | Fold PAMAP2, DSADS | LOSO | PAMAP2 9 fold x 1, DSADS 8 fold x 1 | Ikut resmi | kode dibaca (data belum dijalankan) |
| A5 | RECGYM kelas/kanal | Table 1: 7 kelas, 12 kanal | `data.yaml`: 12 kelas, 7 kanal (wrist: acc3+gyro3+kapasitif1) | Ikut resmi | hanya (7 kanal, 12 kelas) yang cocok dengan 8.3K params Fig. 2; Table 1 kemungkinan tertukar |
| A6 | Fold RECGYM | LOSO (10 subjek) | `LOCV_keys=[[1]..[9]]` -> subjek 10 **tidak pernah jadi test** | Ikut resmi | kode dibaca |
| A7 | Window null | tidak disebut | window yang label modusnya kelas null ("other"/0) dibuang (MHEALTH, PAMAP2) | sama | identik. Di MHEALTH 72% baris adalah null -> total hanya 3428 window |
| A8 | Label window | tidak disebut | modus label dalam window (seri -> label terkecil, perilaku pandas `.mode()`) | sama (`np.bincount().argmax()`) | identik |
| A9 | Window melewati pergantian aktivitas | tidak disebut | `drop_transition=False`: window dibuat per blok kontinu per subjek, boleh melintasi pergantian aktivitas | sama | identik |
| A10 | Normalisasi | tidak disebut | standardisasi `(x-mean)/(std+eps)`, mean/std dari **semua baris subjek train** (termasuk baris null), dipakai juga untuk test; std pandas (ddof=1) | sama (`HARData.get_fold`) | kode dibaca; mean/std train terbukti dipakai di test (`tests/test_data.py`) |
| A11 | Validasi | tidak disebut | 10% window train **diacak** (`train_vali_quote=0.9`) | sama, tapi diacak dengan `np.random.RandomState(seed)` bukan `random` global | Catatan: window overlap 50% sehingga window val bisa bertetangga dengan window train -> val loss optimis. Berdampak ke early stopping/pemilihan checkpoint, bukan ke test |
| A12 | DSADS `used_cols` | 45 kanal | `used_cols` berisi `...,41,42,42,44` -> kolom 42 **dobel**, kolom 43 **hilang** (bug) | default ikut resmi; opsi `load(root, official_cols=False)` untuk kolom benar | kode dibaca; params tidak berubah (45 kanal) |
| A13 | Downsample PAMAP2 | 33 Hz (Table 1) | ambil tiap sampel ke-3 dari gabungan semua subjek | tiap sampel ke-3 **per subjek** | beda hanya pada fase sampel pertama (<=2 sampel/subjek) |
| A14 | Cara agregasi F1 | "dirata-rata 5 seed" | macro F1 dihitung **per fold**, lalu dirata-rata antar fold | sama: rata-rata fold -> 1 angka/seed -> mean ± std antar seed (`src/analysis.py`) | kode resmi dibaca |

## B. Training

| # | Topik | Paper | Kode resmi | Kode kita |
|---|---|---|---|---|
| B1 | Epoch maksimum | 150 | `args.train_epochs = 80` di `train.py` | **150** (paper) - `configs/default.yaml`. Dengan early stopping patience 15, perbedaan ini jarang berpengaruh |
| B2 | Optimizer | AdamW, lr 1e-3 | `AdamW` (nama di dict "Adam"), weight decay default torch | AdamW, wd default torch (0.01) |
| B3 | LR schedule | ReduceLROnPlateau factor 0.1, patience 7 | kelas buatan sendiri `adjust_learning_rate_class` (memantau val loss; menghitung epoch pertama sebagai satu hitungan "tidak membaik") | `torch.optim.lr_scheduler.ReduceLROnPlateau` bawaan; selisih kecil di kapan LR turun |
| B4 | Early stopping | patience 15 | patience 15 pada **val loss**, checkpoint = val loss terendah | sama |
| B5 | Batch size | tidak disebut | 32 | 32 |
| B6 | Dropout | tidak disebut | 0.3 (sebelum GRU), di `configs/model.yaml` | 0.3 |
| B7 | Presisi | - | input `.double()` ke model `.float()` | float32 penuh |
| B8 | Seed | seed 1-5 | seed di-set di awal tiap fold (torch/numpy/random, cudnn deterministic) | sama + `use_deterministic_algorithms(warn_only)` |
| B9 | Test | - | model checkpoint val-loss terbaik dievaluasi sekali di test | sama |
| B10 | MACs | MACs (alat tidak disebut) | `ptflops.get_model_complexity_info` | `ptflops` -> MHEALTH 2.39M (paper 2.4M), RECGYM 319.0K (paper 319K) |

## C. Arsitektur (Figure 1 vs kode resmi vs kode kita)

| # | Topik | Keterangan |
|---|---|---|
| C1 | Notasi M, N | Paper Sec. 5.2: M=4, N=16. Di kode: M = `n_blocks` = 4 blok 8->8 **tanpa** pooling (di luar 2 blok pooling awal, total 6 blok); N = `gru_hidden` = 16 per arah |
| C2 | "stride-2 max pooling" | Kode: `MaxPool2d((2,1))` (setara). Panjang waktu ganjil dibulatkan ke bawah |
| C3 | Parameter | Params kita = kode resmi **persis** untuk 5 dataset (`tests/test_model.py`, `scripts/compare_params.py`): MHEALTH 20539, UCI 9589, PAMAP2 16699, DSADS 37666, RECGYM 8251. Paper (Fig. 2) membulatkan ke 0.1K |
| C4 | Kernel depthwise | `(5,1)`: hanya sepanjang waktu; bobot dibagi antar kanal sensor. Padding "same" |
| C5 | Parameter di Fig. 1 | Dihitung manual dan cocok: 38 (blok 1), 136 (blok 2), 4x136, GRU `2x3x(8C·16+16·16+2x16)`, atensi 33, classifier `33·K` |

## D. Kemungkinan penyebab selisih hasil terhadap paper

Diisi setelah hasil run penuh ada (lihat bagian akhir dokumen ini).
